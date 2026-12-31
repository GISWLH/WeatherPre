"""CAS-Canglong V6 (backward-compatible with V4/V5) native 0.25 deg S2S model.

Warm-start-safe additions on top of CanglongV2_5 (`epoch100` / `v5_stage2_rollout/ckpt_best.pt`):
  1. 3-Harmonic week-of-year seasonal embedding (V5)
  2. Analytic Top-of-Atmosphere solar insolation forcing S_0(lat, woy) + dS_0/dt (V6, zero-init)
  3. PlanetaryContextBridge on 91x180 deep features -> AvgPool2d(4) to 23x45 (1 deg global bottleneck)
     -> 2-layer global self-attention (coupling 360 deg Rossby waves, MJO k=1..3, ENSO teleconnections)
     -> circular-smoothed bilinear upsample back to 91x180 + zero-init gates alpha_in/alpha_out (V6, exact step-0 identity)
  4. Calibrated multi-source ensemble perturbations:
     - Seeded smooth initial-condition perturbation `ic_noise_gain` (V6, zero-init, ocean/land/rain-floor safe)
     - RMS-normalized multi-scale encoder + decoder latent noise with raised gain ceiling (V5/V6)
     - Flow-dependent state-conditioned `SpreadHead` on decoder latents (V6, zero-init)
  5. PrecipHead + fp32 softplus(beta=40) floor (0.0% negative rain) + UpperRefineHeadV2 (9x9 dilated Earth-padded)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint



def compute_weekly_toa_insolation_table(nlat=181):
    """Exact Spencer (1971) / Berger (1978) weekly-mean TOA solar insolation S_0(lat, woy) [W/m^2]
    and weekly change dS_0(lat, woy) = S_0(woy) - S_0((woy - 1) % 52).
    Returns tensor of shape (52, 2, nlat): channel 0 = S_0 / 400.0, channel 1 = dS_0 / 40.0.
    """
    S_c = 1361.0
    lat_deg = torch.linspace(90.0, -90.0, nlat, dtype=torch.float64)
    # Clamp slightly away from +-90 deg so tan(lat)*tan(dec) is smooth and exact at poles
    phi = torch.deg2rad(lat_deg.clamp(-89.98, 89.98))
    sin_phi = torch.sin(phi)
    cos_phi = torch.cos(phi)

    s0_weeks = torch.zeros((52, nlat), dtype=torch.float64)
    for w in range(52):
        q_acc = torch.zeros(nlat, dtype=torch.float64)
        for d_off in range(7):
            doy = 7 * w + d_off + 1
            gamma = 2.0 * math.pi * (doy - 1) / 365.0
            r_fac = (1.000110 + 0.034221 * math.cos(gamma) + 0.001280 * math.sin(gamma)
                     + 0.000719 * math.cos(2 * gamma) + 0.000077 * math.sin(2 * gamma))
            dec = (0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
                   - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
                   - 0.002697 * math.cos(3 * gamma) + 0.001480 * math.sin(3 * gamma))
            cos_h0 = (-torch.tan(phi) * math.tan(dec)).clamp(-1.0, 1.0)
            h0 = torch.acos(cos_h0)
            q_day = (S_c / math.pi) * r_fac * (h0 * sin_phi * math.sin(dec)
                                               + cos_phi * math.cos(dec) * torch.sin(h0))
            q_acc = q_acc + q_day.clamp_min(0.0)
        s0_weeks[w] = q_acc / 7.0

    ds0_weeks = s0_weeks - torch.roll(s0_weeks, shifts=1, dims=0)
    table = torch.stack([s0_weeks / 400.0, ds0_weeks / 40.0], dim=1).float()  # (52, 2, nlat)
    return table


class PrecipHead(nn.Module):
    def __init__(self, cin=64, hid=48):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, hid, kernel_size=(2, 3, 3), padding=(0, 1, 1))
        self.gn1 = nn.GroupNorm(8, hid)
        self.conv_mid = nn.Conv3d(hid, hid, kernel_size=(1, 3, 3), padding=(0, 2, 2), dilation=(1, 2, 2))
        self.gn2 = nn.GroupNorm(8, hid)
        self.conv2 = nn.Conv3d(hid, 2, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def _fwd(self, h):
        z = F.silu(self.gn1(self.conv1(h)))
        z = z + F.silu(self.gn2(self.conv_mid(z)))
        return self.conv2(z)

    def forward(self, h):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self._fwd, h, use_reentrant=False)
        return self._fwd(h)


class UpperRefineHead(nn.Module):
    """Zero-init overlapping 3x3 Earth-padded refinement on 0.25 deg upper-air (50 ch) to remove 4x4 patch seams."""
    def __init__(self, ch=50, hid=64):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, hid, kernel_size=3, padding=0)
        self.gn1 = nn.GroupNorm(8, hid)
        self.conv2 = nn.Conv2d(hid, ch, kernel_size=3, padding=0)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def _pad_earth(self, x):
        x = F.pad(x, (1, 1, 0, 0), mode='circular')
        return F.pad(x, (0, 0, 1, 1), mode='replicate')

    def _fwd(self, u):
        B, V, L, T, H, W = u.shape
        x = u.reshape(B, V * L, H, W)
        h = F.silu(self.gn1(self.conv1(self._pad_earth(x))))
        return u + self.conv2(self._pad_earth(h)).reshape(B, V, L, T, H, W)

    def forward(self, u):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self._fwd, u, use_reentrant=False)
        return self._fwd(u)


class UpperRefineHeadV2(nn.Module):
    """Zero-init 9x9-RF dilated Earth-padded refinement on 0.25 deg upper-air (50 ch) spanning two 4x4 patches."""
    def __init__(self, ch=50, hid=64):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, hid, kernel_size=3, padding=0)
        self.gn1 = nn.GroupNorm(8, hid)
        self.conv_mid = nn.Conv2d(hid, hid, kernel_size=3, padding=0, dilation=2)
        self.gn2 = nn.GroupNorm(8, hid)
        self.conv2 = nn.Conv2d(hid, ch, kernel_size=3, padding=0)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def _pad_earth(self, x, r=1):
        x = F.pad(x, (r, r, 0, 0), mode='circular')
        return F.pad(x, (0, 0, r, r), mode='replicate')

    def _fwd(self, u):
        B, V, L, T, H, W = u.shape
        x = u.reshape(B, V * L, H, W)
        h = F.silu(self.gn1(self.conv1(self._pad_earth(x, 1))))
        h = h + F.silu(self.gn2(self.conv_mid(self._pad_earth(h, 2))))
        return u + self.conv2(self._pad_earth(h, 1)).reshape(B, V, L, T, H, W)

    def forward(self, u):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self._fwd, u, use_reentrant=False)
        return self._fwd(u)


class GlobalAttnBlock(nn.Module):
    """Lightweight Pre-LN global self-attention block over 23x45 = 1,035 global columns."""
    def __init__(self, dim=384, num_heads=12, mlp_ratio=3.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Linear(hid, dim),
        )

    def forward(self, x):
        B, N, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x + self.proj(attn_out.transpose(1, 2).reshape(B, N, C))
        x = x + self.mlp(self.norm2(x))
        return x


class PlanetaryContextBridge(nn.Module):
    """Zero-initialized global planetary teleconnection bridge on 91x180 deep tokens:
    AvgPool2d(4, ceil_mode=True) -> 23x45 (1,035 global columns) -> 2-layer global self-attention
    coupling all 6 vertical levels & 360 deg Rossby/MJO(k=1..3)/ENSO modes -> circular 3x3 smooth
    -> bilinear upsample back to 91x180, gated by zero-init alpha_in & alpha_out.
    """
    def __init__(self, pl=6, c_deep=384, d_bridge=384, num_heads=12, depth=2, noise_ch=16):
        super().__init__()
        self.pl = pl
        self.c_deep = c_deep
        self.d_bridge = d_bridge
        self.noise_ch = noise_ch
        in_features = pl * c_deep

        self.in_norm = nn.LayerNorm(in_features)
        self.in_proj = nn.Linear(in_features, d_bridge)
        self.pos_proj = nn.Linear(11, d_bridge)
        self.blocks = nn.ModuleList([GlobalAttnBlock(d_bridge, num_heads=num_heads, mlp_ratio=3.0) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(d_bridge)
        self.out_proj = nn.Linear(d_bridge, in_features)
        nn.init.trunc_normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

        # Circular-lon + replicate-lat 3x3 depthwise smoothing before bilinear upsample (prevents 4x4 box seams)
        self.smooth_dw = nn.Conv2d(c_deep, c_deep, kernel_size=3, padding=0, groups=c_deep, bias=False)
        with torch.no_grad():
            k3 = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0
            self.smooth_dw.weight.copy_(k3.view(1, 1, 3, 3).repeat(c_deep, 1, 1, 1))

        # Optional planetary-scale stochastic wave perturbation inside the bridge
        self.bridge_noise_proj = nn.Linear(noise_ch, d_bridge, bias=False)
        nn.init.normal_(self.bridge_noise_proj.weight, std=1.0 / math.sqrt(noise_ch))
        self.bridge_noise_gain = nn.Parameter(torch.zeros(1, 1, d_bridge))

        # Zero-init gates: exact 0.0 contribution at step 0, immediate non-zero gradient on step 1!
        self.alpha_in = nn.Parameter(torch.zeros(1, pl * 91 * 180 if False else pl, 1, 1, c_deep))
        self.alpha_out = nn.Parameter(torch.zeros(1, pl, 1, 1, c_deep))

        # Precompute exact periodic spherical Fourier coordinates on (23, 45)
        lat = torch.linspace(90.0, -90.0, 23)
        lon = torch.arange(45, dtype=torch.float32) * (2.0 * math.pi / 45.0)
        lat_g, lon_g = torch.meshgrid(lat, lon, indexing='ij')
        lat_rad = torch.deg2rad(lat_g)
        pos_feats = [
            lat_g / 90.0,
            torch.sin(lat_rad),
            torch.cos(lat_rad),
        ]
        for k in (1, 2, 3, 4):
            pos_feats.append(torch.sin(k * lon_g))
            pos_feats.append(torch.cos(k * lon_g))
        pos = torch.stack(pos_feats, dim=-1).reshape(1, 23 * 45, 11)
        self.register_buffer('pos_feats', pos, persistent=False)

    def _pad_earth_2d(self, x):
        x = F.pad(x, (1, 1, 0, 0), mode='circular')
        return F.pad(x, (0, 0, 1, 1), mode='replicate')

    def _compute_global_context(self, x_tokens, B, noise_field=None):
        # x_tokens: (B, Pl*91*180, D)
        D = self.c_deep
        Pl = self.pl
        z = x_tokens.view(B * Pl, 91, 180, D).permute(0, 3, 1, 2).contiguous()  # (B*Pl, D, 91, 180)
        z_pool = F.avg_pool2d(z, kernel_size=4, stride=4, ceil_mode=True)       # (B*Pl, D, 23, 45)
        z_col = z_pool.view(B, Pl * D, 23 * 45).transpose(1, 2).contiguous()    # (B, 1035, Pl*D)

        h = self.in_proj(self.in_norm(z_col)) + self.pos_proj(self.pos_feats.to(z_col.dtype))
        if noise_field is not None:
            # noise_field: (B, 23*45, noise_ch)
            h_rms = h.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-3).to(h.dtype)
            n_emb = F.linear(noise_field.to(h.dtype), self.bridge_noise_proj.weight.to(h.dtype))
            g = self.bridge_noise_gain.clamp(-0.5, 0.5).to(h.dtype)
            h = h + n_emb * h_rms * g

        for blk in self.blocks:
            h = blk(h)

        u = self.out_proj(self.out_norm(h))                                     # (B, 1035, Pl*D)
        u = u.transpose(1, 2).contiguous().view(B * Pl, D, 23, 45)
        u = self.smooth_dw(self._pad_earth_2d(u))                               # (B*Pl, D, 23, 45)
        u_up = F.interpolate(u, size=(91, 180), mode='bilinear', align_corners=False)
        return u_up.permute(0, 2, 3, 1).contiguous().view(B, Pl, 91, 180, D)

    def forward(self, x_tokens, B, member_seed=None):
        noise_field = None
        if member_seed is not None:
            if isinstance(member_seed, (list, tuple)):
                ns = []
                for s in member_seed:
                    g = torch.Generator(device=x_tokens.device)
                    g.manual_seed(int(s) + 31337)
                    ns.append(torch.randn(1, 23 * 45, self.noise_ch, device=x_tokens.device, generator=g))
                noise_field = torch.cat(ns, dim=0)
            else:
                g = torch.Generator(device=x_tokens.device)
                g.manual_seed(int(member_seed) + 31337)
                noise_field = torch.randn(B, 23 * 45, self.noise_ch, device=x_tokens.device, generator=g)

        if self.training and torch.is_grad_enabled():
            ctx = checkpoint(self._compute_global_context, x_tokens, B, noise_field, use_reentrant=False)
        else:
            ctx = self._compute_global_context(x_tokens, B, noise_field)
        delta_in = (ctx * self.alpha_in.to(ctx.dtype)).reshape(B, self.pl * 91 * 180, self.c_deep)
        delta_out = (ctx * self.alpha_out.to(ctx.dtype)).reshape(B, self.pl * 91 * 180, self.c_deep)
        return delta_in, delta_out


class SolarForcingEmbed(nn.Module):
    """Zero-initialized analytic TOA solar insolation S_0(lat, woy) + dS_0/dt forcing embedding."""
    def __init__(self, c_enc=192, pl=6, hid=96):
        super().__init__()
        self.c_enc = c_enc
        self.pl = pl
        table = compute_weekly_toa_insolation_table(181)  # (52, 2, 181)
        self.register_buffer('toa_table', table, persistent=False)
        lat_rad = torch.deg2rad(torch.linspace(90.0, -90.0, 181))
        lat_trig = torch.stack([torch.sin(lat_rad), torch.cos(lat_rad)], dim=-1)  # (181, 2)
        self.register_buffer('lat_trig', lat_trig, persistent=False)

        self.fc1 = nn.Linear(4, hid)
        self.fc_enc = nn.Linear(hid, pl * c_enc)
        self.fc_surf = nn.Linear(hid, 2 * (2 * c_enc))
        nn.init.zeros_(self.fc_enc.weight)
        nn.init.zeros_(self.fc_enc.bias)
        nn.init.zeros_(self.fc_surf.weight)
        nn.init.zeros_(self.fc_surf.bias)

    def forward(self, woy, dtype):
        # woy: (B,) integer/float week-of-year in 0..51
        idx = (woy.long() % 52).clamp(0, 51)
        s_dyn = self.toa_table[idx].permute(0, 2, 1)  # (B, 181, 2)
        B = s_dyn.shape[0]
        s_lat = self.lat_trig.unsqueeze(0).expand(B, -1, -1)
        feats = torch.cat([s_dyn, s_lat], dim=-1).to(dtype)  # (B, 181, 4)
        h = F.silu(self.fc1(feats))                          # (B, 181, hid)
        # Encoder bias: (B, C, Pl, 181, 1)
        e_enc = self.fc_enc(h).view(B, 181, self.pl, self.c_enc).permute(0, 3, 2, 1).unsqueeze(-1)
        # Decoder surface bias: (B, 2*C, 2, 181, 1)
        e_surf = self.fc_surf(h).view(B, 181, 2, 2 * self.c_enc).permute(0, 3, 2, 1).unsqueeze(-1)
        return e_enc, e_surf


class SpreadHead(nn.Module):
    """Zero-init state-conditioned flow-dependent spread modulator on decoder tokens (B, 2*C, 5, 181, 360)."""
    def __init__(self, c_out=384, levels=5, hid=64):
        super().__init__()
        self.c_out = c_out
        self.levels = levels
        self.conv1 = nn.Conv2d(c_out, hid, kernel_size=3, padding=0)
        self.gn1 = nn.GroupNorm(8, hid)
        self.conv2 = nn.Conv2d(hid, c_out, kernel_size=3, padding=0)
        nn.init.trunc_normal_(self.conv2.weight, std=0.02)
        nn.init.zeros_(self.conv2.bias)
        # Zero-init gain: exact 0.0 at step 0, immediate gradient on step 1!
        self.spread_gain = nn.Parameter(torch.zeros(1, c_out, levels, 1, 1))

    def _pad_earth(self, x):
        x = F.pad(x, (1, 1, 0, 0), mode='circular')
        return F.pad(x, (0, 0, 1, 1), mode='replicate')

    def forward(self, out5, dpert, o_rms, max_gain=0.60):
        # out5: (B, 2*C, 5, 181, 360), dpert: (B, 2*C, 5, 181, 360)
        B, C2, L, H, W = out5.shape
        x = out5.detach().permute(0, 2, 1, 3, 4).reshape(B * L, C2, H, W)
        s = F.silu(self.gn1(self.conv1(self._pad_earth(x))))
        mod = 1.0 + 0.75 * torch.tanh(self.conv2(self._pad_earth(s)))
        mod = mod.view(B, L, C2, H, W).permute(0, 2, 1, 3, 4).contiguous()
        g = self.spread_gain.clamp(-max_gain, max_gain).to(out5.dtype)
        return dpert * o_rms * mod.to(out5.dtype) * g


class CanglongV6Net(nn.Module):
    def __init__(self, base, p_floor, land, noise_ch=16, noise_grid=(46, 90), noise_gain_init=0.05, use_noise=True,
                 use_season=True, use_precip_head=True, precip_floor_beta=40.0, precip_hid=48,
                 multiscale_noise=True, use_upper_refine=False, upper_refine_v2=False,
                 rms_norm_noise=False, decoder_noise=False,
                 # V6 zero-init warm-start upgrades (all default False for V4/V5 strict loading)
                 use_planetary_bridge=False, bridge_dim=384, bridge_depth=2,
                 use_solar_forcing=False,
                 use_ic_pert=False,
                 use_spread_head=False,
                 noise_gain_max=0.60):
        super().__init__()
        self.base = base
        C = base.layer1.dim
        self.C = C
        self.use_noise, self.use_season, self.use_precip_head = use_noise, use_season, use_precip_head
        self.use_upper_refine = use_upper_refine
        self.upper_refine_v2 = upper_refine_v2
        self.rms_norm_noise = rms_norm_noise
        self.decoder_noise = decoder_noise
        self.use_planetary_bridge = bool(use_planetary_bridge)
        self.use_solar_forcing = bool(use_solar_forcing)
        self.use_ic_pert = bool(use_ic_pert)
        self.use_spread_head = bool(use_spread_head)
        self.noise_gain_max = float(noise_gain_max)

        self.noise_ch, self.noise_grid = noise_ch, tuple(noise_grid)
        self.multiscale_noise = multiscale_noise

        # 1. V5 3-harmonic season embedding
        self.season = nn.Sequential(nn.Linear(6, 128), nn.SiLU(), nn.Linear(128, 6 * C))
        nn.init.zeros_(self.season[2].weight)
        nn.init.zeros_(self.season[2].bias)

        # 2. Encoder-side latent noise
        self.noise_proj = nn.Linear(noise_ch, C, bias=False)
        nn.init.normal_(self.noise_proj.weight, std=1.0 / math.sqrt(noise_ch))
        self.noise_gain = nn.Parameter(torch.full((6, C), float(noise_gain_init)))

        # 2b. Decoder-stage latent noise
        if self.decoder_noise:
            self.dec_noise_proj = nn.Linear(noise_ch, 2 * C, bias=False)
            nn.init.normal_(self.dec_noise_proj.weight, std=1.0 / math.sqrt(noise_ch))
            self.dec_noise_gain = nn.Parameter(torch.full((5, 2 * C), float(noise_gain_init)))

        # 3. Precip head + Upper refine head
        self.precip_head = PrecipHead(64, precip_hid)
        if self.use_upper_refine:
            self.upper_refine = UpperRefineHeadV2(50, 64) if self.upper_refine_v2 else UpperRefineHead(50, 64)

        # 4. Precip floor (normalized units)
        self.register_buffer('p_floor', p_floor.view(1, 2, 1, 1, 1))
        self.beta = float(precip_floor_beta)

        # 5. V6: Analytic TOA solar insolation S_0(lat, woy) forcing
        if self.use_solar_forcing:
            self.solar_embed = SolarForcingEmbed(c_enc=C, pl=6, hid=96)

        # 6. V6: Planetary global context bridge on 91x180 deep bottleneck
        if self.use_planetary_bridge:
            self.planetary_bridge = PlanetaryContextBridge(
                pl=6, c_deep=2 * C, d_bridge=bridge_dim, num_heads=12, depth=bridge_depth, noise_ch=noise_ch
            )

        # 7. V6: Seeded initial-condition micro-perturbation (zero-init)
        if self.use_ic_pert:
            self.ic_noise_surf = nn.Parameter(torch.zeros(1, 26, 1, 1))
            self.ic_noise_upper = nn.Parameter(torch.zeros(1, 10, 5, 1, 1))
            land_b, ocean_b = land.bool(), ~land.bool()
            ic_surf_mask = torch.ones((1, 26, 721, 1440), dtype=torch.float32)
            if land_b.any():
                ocean = ocean_b.float()
                land = land_b.float()
                ic_surf_mask[0, 21] = ocean  # siconc
                ic_surf_mask[0, 22] = ocean  # sst
                ic_surf_mask[0, 23] = land   # ro
                ic_surf_mask[0, 24] = land   # stl
                ic_surf_mask[0, 25] = land   # swvl
            self.register_buffer('ic_surf_mask', ic_surf_mask, persistent=False)

        # 8. V6: Flow-dependent state-conditioned SpreadHead (zero-init)
        if self.use_spread_head:
            self.spread_head = SpreadHead(c_out=2 * C, levels=5, hid=64)

    def new_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith('base.')]

    def backbone_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith('base.')]

    def _smooth_periodic_field(self, B, C_num, H, W, device, seed_int):
        g = torch.Generator(device=device)
        g.manual_seed(int(seed_int))
        z1 = torch.randn(B, C_num, 45, 90, device=device, generator=g)
        z1 = F.pad(z1, (1, 1, 0, 0), mode='circular')
        z1 = F.interpolate(z1, size=(H, W + 32), mode='bilinear', align_corners=False)[..., 16:16 + W]
        z0 = torch.randn(B, C_num, 23, 45, device=device, generator=g)
        z0 = F.pad(z0, (1, 1, 0, 0), mode='circular')
        z0 = F.interpolate(z0, size=(H, W + 64), mode='bilinear', align_corners=False)[..., 32:32 + W]
        return (z0 + z1) * (0.5 ** 0.5)

    def _apply_ic_pert(self, surface, upper_air, member_seed):
        B = surface.shape[0]
        if isinstance(member_seed, (list, tuple)):
            zs = [self._smooth_periodic_field(1, 26, 721, 1440, surface.device, int(s) + 1777) for s in member_seed]
            zu = [self._smooth_periodic_field(1, 50, 721, 1440, upper_air.device, int(s) + 5779) for s in member_seed]
            zs = torch.cat(zs, dim=0)
            zu = torch.cat(zu, dim=0)
        else:
            zs = self._smooth_periodic_field(B, 26, 721, 1440, surface.device, int(member_seed) + 1777)
            zu = self._smooth_periodic_field(B, 50, 721, 1440, upper_air.device, int(member_seed) + 5779)

        gs = self.ic_noise_surf.clamp(-0.25, 0.25).to(surface.dtype)
        gu = self.ic_noise_upper.clamp(-0.25, 0.25).to(upper_air.dtype)
        s_pert = zs.to(surface.dtype) * gs * self.ic_surf_mask.to(surface.dtype)
        u_pert = zu.view(B, 10, 5, 721, 1440).to(upper_air.dtype) * gu

        orig_s1 = surface[:, :, 1:2]
        s1 = orig_s1 + s_pert.unsqueeze(2)
        # Preserve non-negative precipitation without altering unperturbed inputs when s_pert == 0
        floor_eff = torch.minimum(orig_s1[:, 4:6].float(), self.p_floor.float())
        p = torch.maximum(s1[:, 4:6].float(), floor_eff).to(surface.dtype)
        s1 = torch.cat([s1[:, :4], p, s1[:, 6:]], dim=1)
        surface = torch.cat([surface[:, :, :1], s1], dim=2)
        upper_air = torch.cat([upper_air[:, :, :, :1], upper_air[:, :, :, 1:2] + u_pert.unsqueeze(3)], dim=3)
        return surface, upper_air

    def _noise(self, B, Pl, Lat, Lon, device, member_seed):
        if isinstance(member_seed, (list, tuple)):
            zs = [self._noise(1, Pl, Lat, Lon, device, s) for s in member_seed]
            return torch.cat(zs, 0)
        g = torch.Generator(device=device)
        g.manual_seed(int(member_seed))
        z1 = torch.randn(B * Pl, self.noise_ch, *self.noise_grid, device=device, generator=g)
        z1 = F.interpolate(z1, size=(Lat, Lon), mode='bilinear', align_corners=True)
        if self.multiscale_noise:
            coarse = (max(8, self.noise_grid[0] // 2), max(16, self.noise_grid[1] // 2))
            z0 = torch.randn(B * Pl, self.noise_ch, *coarse, device=device, generator=g)
            z0 = F.interpolate(z0, size=(Lat, Lon), mode='bilinear', align_corners=True)
            z = (z0 + z1) * (0.5 ** 0.5)
        else:
            z = z1
        return z.view(B, Pl, self.noise_ch, Lat, Lon)

    def _decoder(self, x):
        d = self.base.decoder3d
        x = d.conv_in(x)
        x = d.layer1(x)
        x = d.upsample1(x)
        x = d.layer2(x)
        x = d.upsample2(x)
        x = d.layer3(x)
        x = d.mid_block1(x)
        x = d.mid_block2(x)
        h = d.act_out(d.norm_out(x))
        out = d.conv_out(h)[:, :, :, :721, :1440]
        if self.use_precip_head:
            res = self.precip_head(h)[:, :, :, :721, :1440]
            out = torch.cat([out[:, :4], out[:, 4:6] + res, out[:, 6:]], 1)
        p = out[:, 4:6].float()
        f = self.p_floor.float()
        p = (f + F.softplus(self.beta * (p - f)) / self.beta).to(out.dtype)
        return torch.cat([out[:, :4], p, out[:, 6:]], 1)

    def forward(self, surface, upper_air, woy=None, member_seed=None):
        if self.use_noise and self.use_ic_pert and member_seed is not None:
            surface, upper_air = self._apply_ic_pert(surface, upper_air, member_seed)

        b = self.base
        wind_direction_id = b.wind_direction_processor(
            surface, upper_air, surface_uv_mean=b.surface_uv_mean, surface_uv_std=b.surface_uv_std,
            upper_uv_mean=b.upper_uv_mean, upper_uv_std=b.upper_uv_std)
        if b.input_constant.device != surface.device:
            b.input_constant = b.input_constant.to(surface.device)
        constant = b.conv_constant(b.input_constant)
        if constant.shape[0] != surface.shape[0]:
            constant = constant.expand(surface.shape[0], -1, -1, -1)
        surface_encoded = b.encoder3d(surface)
        upper_air_encoded = b.patchembed4d(upper_air)
        x = torch.concat([upper_air_encoded.squeeze(3), surface_encoded, constant.unsqueeze(2)], dim=2)
        B, C, Pl, Lat, Lon = x.shape

        solar_surf_bias = None
        if self.use_season and woy is not None:
            w = woy.float().view(-1, 1) * (2 * math.pi / 52.0)
            feats = torch.cat([torch.sin(w), torch.cos(w), torch.sin(2 * w), torch.cos(2 * w),
                               torch.sin(3 * w), torch.cos(3 * w)], 1)
            emb = self.season(feats).view(-1, Pl, C)
            x = x + emb.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1).to(x.dtype)

        if self.use_solar_forcing and woy is not None:
            solar_enc_bias, solar_surf_bias = self.solar_embed(woy, x.dtype)
            x = x + solar_enc_bias

        if self.use_noise and member_seed is not None:
            z = self._noise(B, Pl, Lat, Lon, x.device, member_seed)
            pert = torch.einsum('bpkhw,ck->bcphw', z.to(x.dtype), self.noise_proj.weight.to(x.dtype))
            gain = self.noise_gain.clamp(-self.noise_gain_max, self.noise_gain_max).t().to(x.dtype).view(1, C, Pl, 1, 1)
            if self.rms_norm_noise:
                x_rms = x.detach().float().pow(2).mean(dim=(1, 3, 4), keepdim=True).sqrt().clamp_min(1e-3).to(x.dtype)
                x = x + pert * x_rms * gain
            else:
                x = x + pert * gain

        x = x.reshape(B, C, -1).transpose(1, 2)
        x = b.layer1(x, wind_direction_id)
        skip = x
        x = b.downsample(x)
        x = b.layer2(x, wind_direction_id)

        bridge_delta_out = None
        if self.use_planetary_bridge:
            b_seed = member_seed if self.use_noise else None
            bridge_delta_in, bridge_delta_out = self.planetary_bridge(x, B, member_seed=b_seed)
            x = x + bridge_delta_in

        x = b.layer3(x, wind_direction_id)
        if bridge_delta_out is not None:
            x = x + bridge_delta_out

        x = b.upsample(x)
        x = b.layer4(x, wind_direction_id)
        output = torch.concat([x, skip], dim=-1)
        output = output.transpose(1, 2).reshape(B, -1, Pl, Lat, Lon)

        if self.use_noise and self.decoder_noise and member_seed is not None:
            dec_seed = ([int(s) + 7919 for s in member_seed] if isinstance(member_seed, (list, tuple))
                        else int(member_seed) + 7919)
            zd = self._noise(B, 5, Lat, Lon, output.device, dec_seed)
            dpert = torch.einsum('bpkhw,ck->bcphw', zd.to(output.dtype), self.dec_noise_proj.weight.to(output.dtype))
            dgain = self.dec_noise_gain.clamp(-self.noise_gain_max, self.noise_gain_max).t().to(output.dtype).view(1, 2 * C, 5, 1, 1)
            out5 = output[:, :, :5, :, :]
            o_rms = out5.detach().float().pow(2).mean(dim=(1, 3, 4), keepdim=True).sqrt().clamp_min(1e-3).to(output.dtype)
            out5_new = out5 + dpert * o_rms * dgain
            if self.use_spread_head:
                out5_new = out5_new + self.spread_head(out5, dpert, o_rms, max_gain=self.noise_gain_max)
            output = torch.cat([out5_new, output[:, :, 5:, :, :]], dim=2)

        surf_tokens = output[:, :, 3:5, :, :]
        if solar_surf_bias is not None:
            surf_tokens = surf_tokens + solar_surf_bias.to(surf_tokens.dtype)
        output_surface = self._decoder(surf_tokens)
        output_upper_air = b.patchrecovery4d(output[:, :, 0:3, :, :].unsqueeze(3))
        if self.use_upper_refine:
            output_upper_air = self.upper_refine(output_upper_air)
        return output_surface, output_upper_air
