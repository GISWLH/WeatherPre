"""CAS-Canglong V6 (Stage B, 4 seeded members): six weekly means at 0.25 deg from the two previous weekly means.

    from weatherpre.canglong import CanglongV6
    m = CanglongV6.from_pretrained(device="cuda")                       # weights: huggingface.co/LonghaoWang/CAS-Canglong-V6
    s, u = m.normalise(surface, upper)                                  # physical units -> network units
    ds = m.forecast(s, u, init="2020-10-01")                            # xarray, S2S schema

Inputs: `surface` (26, 2, 721, 1440), `upper` (10, 5, 2, 721, 1440), latitude 90 -> -90, longitude 0 -> 359.75. The time axis
holds the means of days -14..-8 and -7..-1 before `init` (00Z). Channel order: SURFACE, UPPER x LEVELS."""
from __future__ import annotations
import datetime as dt, json
import numpy as np, torch, torch.nn.functional as F
from ..hub import autocast, fetch
from .attention import WindAwareEarthAttention3D
from .backbone import CanglongV2_2
from .network import CanglongV6Net

REPO = "LonghaoWang/CAS-Canglong-V6"
SURFACE = ("avg_tnswrf", "avg_tnlwrf", "tciw", "tcc", "lsrr", "crr", "blh", "u10", "v10", "d2m", "t2m", "avg_iews", "avg_inss",
           "slhf", "sshf", "avg_snswrf", "avg_snlwrf", "ssr", "str", "sp", "msl", "siconc", "sst", "ro", "stl", "swvl")
UPPER = ("o3", "z", "t", "u", "v", "w", "q", "cc", "ciwc", "clwc")
LEVELS = (200, 300, 500, 700, 850)
MEMBERS = (0, 1, 2, 3)

def _sdpa(self, x, mask=None):
    """Same weights and arithmetic as WindAwareEarthAttention3D.forward, with the memory-efficient attention kernel."""
    B, nW, N, C = x.shape
    H = self.num_heads
    q, k, v = self.qkv(x).reshape(B, nW, N, 3, H, C // H).permute(3, 0, 4, 1, 2, 5).reshape(3, B, H * nW, N, C // H)
    bias = self.earth_position_bias_table[self.earth_position_index.view(-1)].view(N, N, self.type_of_windows, H).permute(3, 2, 0, 1)
    if mask is None:
        full = bias.reshape(1, H * nW, N, N).expand(B, H * nW, N, N)
    else:
        L = mask.shape[0]
        full = (bias[None, None] + mask.unsqueeze(1).unsqueeze(0)).expand(B // L, L, H, nW, N, N).reshape(B, H * nW, N, N)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=full.to(q.dtype), scale=self.scale)
    return self.proj(out.view(B, H, nW, N, C // H).permute(0, 2, 3, 1, 4).reshape(B, nW, N, C))

def week_index(init: dt.date, lead: int) -> int:
    """0-based 52-week calendar index of the midpoint of forecast week `lead` (1-based)."""
    return min(51, ((init + dt.timedelta(days=7 * lead - 4)).timetuple().tm_yday - 1) // 7)

class CanglongV6:
    def __init__(self, net, mean_std, device):
        self.net, self.device = net, torch.device(device)
        self.sm, self.ss, self.um, self.us = mean_std

    @classmethod
    def from_pretrained(cls, source: str = REPO, device=None, revision=None):
        """`source`: Hugging Face repository id or a local folder with the same files."""
        from safetensors.torch import load_file
        get = lambda f: fetch(source, f, revision)
        cfg = json.loads(get("config.json").read_text(encoding="utf-8"))
        j = json.loads(get("normalization.json").read_text(encoding="utf-8"))
        std = lambda x: max(x, 1e-8)
        sm = np.array([j[v]["mean"] for v in SURFACE], "f4"); ss = np.array([std(j[v]["std"]) for v in SURFACE], "f4")
        um = np.array([[j[v][str(p)]["mean"] for p in LEVELS] for v in UPPER], "f4")
        us = np.array([[std(j[v][str(p)]["std"]) for p in LEVELS] for v in UPPER], "f4")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        static = load_file(get("static.safetensors"))
        full = lambda a: torch.from_numpy(a)[None, ..., None, None, None]
        base = CanglongV2_2(**cfg["backbone"], surface_mean=full(sm), surface_std=full(ss), upper_mean=full(um), upper_std=full(us))
        for n in ("surface_uv_mean", "surface_uv_std", "upper_uv_mean", "upper_uv_std"):    # constants, not part of the weights file
            b = getattr(base, n); delattr(base, n); base.register_buffer(n, b, persistent=False)
        base.input_constant = static["earth"]
        net = CanglongV6Net(base, torch.tensor([-sm[4] / ss[4], -sm[5] / ss[5]]), static["land"], **cfg["model_config"])
        net.load_state_dict(load_file(get("model.safetensors")), strict=True)
        for m in net.modules():
            if isinstance(m, WindAwareEarthAttention3D): m.forward = _sdpa.__get__(m)
        ms = [torch.tensor(a, device=device).reshape(*a.shape, 1, 1, 1) for a in (sm, ss, um, us)]
        return cls(net.to(device).eval(), ms, device)

    def normalise(self, surface, upper, missing="training"):
        """Physical units -> network units. Missing SST / sea ice over land: 'training' = 0 in physical units (as in the training
        archive), 'operational' = 0 in normalised units (as in the live system, where the analysis masks land)."""
        out = []
        for x, m, s in ((surface, self.sm, self.ss), (upper, self.um, self.us)):
            x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
            if torch.isinf(x).any(): raise ValueError("infinite values in the initial state")
            bad = torch.isnan(x)
            if bad.any() and (x.ndim != 4 or bad[:21].any() or bad[23:].any()):
                raise ValueError("missing values are only allowed in siconc and sst")
            y = (torch.nan_to_num(x, nan=0.0) - m.cpu()) / s.cpu()
            out.append(y.masked_fill(bad, 0.0) if missing == "operational" else y)
        return out

    @torch.no_grad()
    def rollout(self, surface, upper, init, weeks=6, members=MEMBERS, verbose=False):
        """Normalised inputs -> physical member mean: surface (26, weeks, 721, 1440), upper (10, 5, weeks, 721, 1440)."""
        init = dt.date.fromisoformat(str(init)[:10])
        s0 = torch.as_tensor(np.asarray(surface)).float()[None].to(self.device); u0 = torch.as_tensor(np.asarray(upper)).float()[None].to(self.device)
        if s0.shape != (1, 26, 2, 721, 1440) or u0.shape != (1, 10, 5, 2, 721, 1440): raise ValueError("wrong input shape")
        S = torch.zeros(26, weeks, 721, 1440); U = torch.zeros(10, 5, weeks, 721, 1440)
        for m in members:
            s, u = s0, u0
            for l in range(weeks):
                with autocast(self.device):
                    a, b = self.net(s, u, woy=torch.tensor([week_index(init, l + 1)], device=self.device),
                                    member_seed=None if m is None else 1000 * m + l)
                a, b = a.float(), b.float()
                if not (torch.isfinite(a).all() and torch.isfinite(b).all()): raise FloatingPointError("non-finite forecast")
                S[:, l] += (a[0] * self.ss + self.sm)[:, 0].cpu() / len(members)
                U[:, :, l] += (b[0] * self.us + self.um)[:, :, 0].cpu() / len(members)
                s, u = torch.cat((s[:, :, 1:], a), 2), torch.cat((u[:, :, :, 1:], b), 3)
                if verbose: print(f"[canglong-v6] member {m} week {l + 1}", flush=True)
        S[4:6].clamp_min_(0)
        return S.numpy(), U.numpy()

    def forecast(self, surface, upper, init, weeks=6, members=MEMBERS, verbose=False):
        """Normalised inputs -> Dataset in the WeatherPre S2S schema (z500 m, t850 K, t2m K, msl hPa, tp mm/day)."""
        import xarray as xr
        from ...s2s import _finish
        S, U = self.rollout(surface, upper, init, weeks, members, verbose)
        f = {"z500": (U[1, 2] / 9.80665, "m", "500 hPa geopotential height"), "t850": (U[2, 4], "K", "850 hPa temperature"),
             "t2m": (S[10], "K", "2 m temperature"), "msl": (S[20] / 100, "hPa", "mean sea-level pressure"),
             "tp": ((S[4] + S[5]) * 86400, "mm/day", "precipitation rate")}
        co = dict(latitude=np.linspace(90, -90, 721), longitude=np.arange(1440) * .25)
        out = {k: xr.DataArray(a.astype("f4"), dims=("week", "latitude", "longitude"), coords=co,
                               attrs=dict(units=q, long_name=n + ", weekly mean")) for k, (a, q, n) in f.items()}
        return _finish(out, dt.datetime.fromisoformat(str(init)[:10]), list(range(1, weeks + 1)), "canglong-v6", "canglong",
                       f"CAS-Canglong V6, mean of {len(members)} members, 0.25deg")
