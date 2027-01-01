"""CAS-Canglong R5.1: 200-member daily-step ensemble at 1.5 deg for 42 days, weekly means of weeks 1-6, and R5.1-SR (0.25 deg).

    from weatherpre.canglong import CanglongR51
    m = CanglongR51.from_pretrained(device="cuda")                      # weights: huggingface.co/LonghaoWang/CAS-Canglong-R5.1
    r = m.run(state, "2020-09-30")                                      # state (2, 41, 120, 240): previous day, start day
    ds = m.forecast(state, init="2020-10-01")                           # ensemble mean in the WeatherPre S2S schema
    hi = m.superres(r, week=3)                                          # 41 fields at 0.25 deg, ensemble mean
    r = m.run(state, "2020-09-30", refine=4); m.superres(r, 3, member=0)  # one member, with texture from T7b

`refine` keeps the fields of all members in memory: about 16 GB of system RAM with 200 members. Without it a T4 machine is enough.

A forecast starts from the daily means of the start day and the day before; week 1 is start+1 .. start+7. With init 00Z on day T the
start day is therefore T-1. `m.standardise(x, day)` turns physical daily means into the network state."""
from __future__ import annotations
import datetime as dt, json
import numpy as np, torch
from ..hub import fetch
from .choose import dist, pick
from .core import IX, NAMES, Core, day
from .net import DayNet
from .superres import SuperRes
from .texture import DI, EDM, Conditions, TexNet, sample

REPO = "LonghaoWang/CAS-Canglong-R5.1"

class CanglongR51:
    def __init__(self, source=REPO, device=None, revision=None):
        from safetensors.numpy import load_file
        self.get = lambda f: fetch(source, f, revision)
        self.cfg = json.loads(self.get("config.json").read_text(encoding="utf-8"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        s = load_file(self.get("inputs.safetensors")); self.inputs = s
        self.core = Core({"names": self.cfg["channels"], "sd": s["sd"], "coef": s["climatology"], "tmid": self.cfg["climatology_tmid"],
                          "static": s["static"]}, self.device)
        self.fields = self.cfg["fields"]; self.models = self.cfg["daily_models"]; self._sr = None

    @classmethod
    def from_pretrained(cls, source=REPO, device=None, revision=None):
        """`source`: Hugging Face repository id or a local folder with the same files."""
        return cls(source, device, revision)

    def _net(self, name, cls):
        from safetensors.torch import load_file
        z = load_file(self.get(f"{name}.safetensors")); scale = z.pop("output_sd").to(self.device)
        n = cls(**self.cfg["networks"][name]); n.load_state_dict({k.removeprefix("net."): v.float() if v.is_floating_point() else v for k, v in z.items()})
        return n.to(self.device).eval().to(memory_format=torch.channels_last), scale

    def standardise(self, x, date):
        """Physical daily means (41, 120, 240) of one date -> network state. Rain in mm/day, top net long-wave flux negative downward."""
        c = self.core.clim(np.array([day(date)]))[0]
        return ((torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device) - c) / self.core.sd[:, None, None]).clamp(-30, 30).cpu().numpy()

    @torch.no_grad()
    def run(self, state, start, members=50, refine=0, models=None, seed=None, weeks=range(1, 7), verbose=False):
        """42 daily steps of every member. -> dict with `mean`, `spread` (6 weeks, 13 fields, 120, 240), `mean_<model>`, `mean41` (all 41
        channels). `members` per daily model, even (mirrored noise pairs). `refine` = N also returns N members of each model (chosen to
        represent all, no observation used): `members41`, `texture` (rain mm/day and OLR W/m2 at 0.25 deg for
        each of `weeks`), `ids`."""
        MD, NM, OUT, c, dev = list(models or self.models), members, self.fields, self.core, self.device
        if NM % 2 or not 0 <= refine <= NM: raise ValueError("members must be even and refine <= members")
        x0 = torch.as_tensor(np.asarray(state))
        if x0.shape != (2, 41, 120, 240) or not torch.isfinite(x0).all(): raise ValueError("state must be finite with shape (2, 41, 120, 240)")
        d0 = day(start); seed = seed if seed is not None else 1000 + (d0 - day(str(start)[:4] + "-01-07")) // 7
        oi = [IX[n] for n in OUT]; sd = c.sd[oi][:, None, None]; FC = self.cfg["selection_fields"]; iw = [IX[n] for n in FC]
        N = len(MD) * NM; res, M = {}, []; m41 = torch.zeros(6, 41, 120, 240, dtype=torch.float64, device=dev)
        if refine:
            raw = torch.zeros(N, 6, 41, 120, 240); wk = torch.empty((N, 6, 41, 120, 240), dtype=torch.float16)
            dy = torch.empty((N, 42, len(DI), 120, 240), dtype=torch.float16); six = torch.zeros((N, 6, len(FC), 120, 240), device=dev)
        for km, m in enumerate(MD):
            D, ts = self._net(m, DayNet); g = torch.Generator(dev).manual_seed(seed)
            n = torch.randn((NM // 2, 42, D.nz), device=dev, generator=g); n = torch.stack([n, -n], 1).reshape(NM, 42, D.nz); q = []
            dn = torch.from_numpy(self.inputs[f"drift_{m}"]).to(dev).clone(); dn[:, OUT.index("olr")] *= -1; dn = (dn / sd).float()
            for j, zz in zip(range(0, NM, 25), n.split(25)):
                h = x0[None].to(dev).float().expand(len(zz), -1, -1, -1, -1); pr, x = h[:, 0], h[:, 1]; I = slice(km * NM + j, km * NM + j + len(zz)); s7 = 0
                o = torch.zeros(len(zz), 6, len(OUT), 120, 240, device=dev)
                for t in range(42):
                    l = t // 7; y = c.step(D, x, pr, np.repeat(d0, len(zz)) + t, zz[:, t], ts); pr, x = x, y; cl = c.clim(np.array([d0 + t + 1]))
                    f = y[:, oi] * sd + cl[:, oi]; f[:, 1] = f[:, 1].clamp_min(0); f[:, 2] = -f[:, 2]; o[:, l] += f / 7
                    p = y * c.sd[:, None, None] + cl; p[:, 3].clamp_min_(0); p[:, 4].neg_(); m41[l] += p.double().sum(0) / 7
                    if refine:
                        raw[I, l] += p.cpu() / 7; u = y.clone(); u[:, oi] -= dn[l]; s7 = u / 7 + (s7 if t % 7 else 0); dy[I, t] = u[:, DI].half().cpu()
                        for v, i in enumerate(iw):
                            six[I, l, v] += (u[:, i] * c.sd[i] + cl[:, i]).clamp_min(0) / 7 if FC[v] == "tp" else u[:, i] / 7
                        if t % 7 == 6: wk[I, l] = s7.half().cpu()
                q.append(o)
            q = torch.cat(q); res[f"raw_{m}"] = q.mean(0).cpu().numpy(); q = q - torch.from_numpy(self.inputs[f"bias_{m}"]).to(dev)
            res[f"mean_{m}"] = q.mean(0).cpu().numpy(); M.append((q.sum(0), (q.double() ** 2).sum(0), len(q))); del D, q
            if verbose: print(f"[canglong-r5.1] {m}: {NM} members", flush=True)
        n = sum(k for _, _, k in M); mean = sum(s for s, _, _ in M) / n
        var = (sum(s for _, s, _ in M) / n - mean.double() ** 2).clamp_min(0) * n / (n - 1); mean[:, OUT.index("tp")].clamp_min_(0)
        m41 = (m41 / n).float(); m41[:, oi] = mean.float()          # bias-corrected for the 13 fields, raw model mean for the other 28
        res.update(mean=mean.cpu().numpy(), spread=var.sqrt().float().cpu().numpy(), mean41=m41.cpu().numpy(), start=str(start)[:10], seed=seed, models=MD, members=NM)
        if refine:
            w = torch.cos(torch.deg2rad(90 - 1.5 * torch.arange(120.))).to(dev).clamp(min=0)[:, None].expand(120, 240); w = (w / w.sum()).flatten()
            ids = pick(np.mean([dist(six[:, l, v].flatten(1), w) for l in range(6) for v in range(len(FC))], 0), np.repeat(np.arange(len(MD)), NM), refine)[0]
            res.update(ids=ids, members41=raw[ids].numpy(), weeks=list(weeks), texture=self._texture(wk, dy, ids, d0, seed, list(weeks), verbose))
        return res

    @torch.no_grad()
    def daily(self, state, start, days=15, members=50, models=None, seed=None, verbose=False):
        """Ensemble mean of the daily means of start+1 .. start+days: array (days, 13 fields, 120, 240), same members as `run`.
        Raw model output: the bias maps of `run` hold for weekly means and are not applied."""
        MD, c, dev, OUT = list(models or self.models), self.core, self.device, self.fields; x0 = torch.as_tensor(np.asarray(state))
        if members % 2 or not 1 <= days <= 42: raise ValueError("members must be even and days within 1..42")
        if x0.shape != (2, 41, 120, 240) or not torch.isfinite(x0).all(): raise ValueError("state must be finite with shape (2, 41, 120, 240)")
        d0 = day(start); seed = seed if seed is not None else 1000 + (d0 - day(str(start)[:4] + "-01-07")) // 7
        oi = [IX[n] for n in OUT]; sd = c.sd[oi][:, None, None]; s = torch.zeros(days, len(OUT), 120, 240, dtype=torch.float64, device=dev)
        for m in MD:
            D, ts = self._net(m, DayNet); g = torch.Generator(dev).manual_seed(seed)
            n = torch.randn((members // 2, 42, D.nz), device=dev, generator=g); n = torch.stack([n, -n], 1).reshape(members, 42, D.nz)
            for z in n.split(25):
                h = x0[None].to(dev).float().expand(len(z), -1, -1, -1, -1); pr, x = h[:, 0], h[:, 1]
                for t in range(days):
                    pr, x = x, c.step(D, x, pr, np.repeat(d0, len(z)) + t, z[:, t], ts)
                    f = x[:, oi] * sd + c.clim(np.array([d0 + t + 1]))[:, oi]; f[:, 1] = f[:, 1].clamp_min(0); f[:, 2] = -f[:, 2]; s[t] += f.double().sum(0)
            del D
            if verbose: print(f"[canglong-r5.1] {m}: {members} members, {days} days", flush=True)
        return (s / (len(MD) * members)).float().cpu().numpy()

    def _texture(self, wk, dy, ids, d0, seed, weeks, verbose):
        c, dev, T = self.core, self.device, self.cfg["texture"]; s = self.inputs; K = T["cutoff_wave"]
        X = Conditions(c, s["texture_mean"], s["texture_sd"], s["texture_static"]); G, rs = self._net("T7b", TexNet); G = EDM(G); rs = rs.reshape(1, 2, 1, 1)
        rest = [i for i in range(41) if i not in DI]; between = torch.Generator(dev).manual_seed(7); out = []
        for l in weeks:
            r = []
            for i in ids:
                x = torch.zeros((7, 41, 120, 240), device=dev); x[:, rest] = wk[i, l - 1].to(dev).float()[None, rest]; x[:, DI] = dy[i, 7 * (l - 1):7 * l].to(dev).float()
                na, co, se, z, (mm, ss) = X(c.lp(x, .85 * K, 1.15 * K)[None], [d0 + 7 * (l - 1) + 1])
                g = torch.Generator(dev).manual_seed(100000 * (seed - 1000) + 1000 * l + int(i))
                e = sample(G, (na, co, se), torch.randn((1, 2, 720, 1440), device=dev, generator=g), between, T["steps"], T["sigma_max"], eta=T["eta"])
                r.append(X.phys(e * rs + z, mm, ss)[0].half().cpu().numpy())
            out.append(np.stack(r))
            if verbose: print(f"[canglong-r5.1] texture week {l}", flush=True)
        return np.stack(out)

    def superres(self, r, week, member=None):
        """0.25 deg fields (dict name -> (720, 1440)) of one week from `run`: the ensemble mean, or refined member number `member`."""
        if self._sr is None:
            from safetensors import safe_open
            f = safe_open(str(self.get("superres.safetensors")), "np"); s = json.loads(self.get("superres.json").read_text(encoding="utf-8"))
            self._sr = SuperRes(f.get_tensor, (s["baseline"], s["wind"], s["texture_coupling"]), self.inputs["sd"])
        start = str(np.datetime64(r["start"]) + 7 * (week - 1) + 1)
        if member is None: return self._sr.fields(r["mean41"][week - 1], start)
        if "texture" not in r: raise ValueError("members need run(..., refine=N)")
        i = int(r["ids"][member]); dr = np.zeros((41, 120, 240), "f4"); m = r["models"][i // r["members"]]
        for v, f in zip(self.fields, self.inputs[f"drift_{m}"][week - 1]): dr[IX[v]] = f
        return self._sr.fields(r["members41"][member, week - 1], start, r["texture"][r["weeks"].index(week), member], dr, i + r["seed"])

    def forecast(self, state, init, members=50, verbose=False):
        """Ensemble mean for init 00Z in the WeatherPre S2S schema; `state` holds the daily means of init-2 and init-1 days."""
        init = dt.date.fromisoformat(str(init)[:10])
        return self.to_dataset(self.run(state, str(init - dt.timedelta(days=1)), members, verbose=verbose), init)

    def forecast_daily(self, state, init, days=15, members=50, verbose=False):
        """Ensemble mean of the daily means of days 1..N for init 00Z, in the schema of `weatherpre.daily`; `state` as in `forecast`."""
        init = dt.date.fromisoformat(str(init)[:10])
        return self.daily_dataset(self.daily(state, str(init - dt.timedelta(days=1)), days, members, verbose=verbose), init, self.fields, members * len(self.models))

    @staticmethod
    def daily_dataset(a, init, fields, n):
        import xarray as xr
        from ...daily import finish
        co = dict(lead=24 * np.arange(1, len(a) + 1), latitude=90 - 1.5 * np.arange(121), longitude=1.5 * np.arange(240)); out = {}
        for v, (k, u, name) in {"z500": (9.80665, "m", "500 hPa geopotential height"), "t850": (1, "K", "850 hPa temperature"), "t2m": (1, "K", "2 m temperature"),
                                "msl": (100, "hPa", "mean sea-level pressure"), "tp": (1, "mm/day", "precipitation")}.items():
            if v not in fields: continue
            x = a[:, list(fields).index(v)] / k; x = np.concatenate([x, np.broadcast_to(x[:, -1:].mean(-1, keepdims=True), x[:, -1:].shape)], 1)     # 90S row = ring mean at 88.5S
            out[v] = xr.DataArray(x.astype("f4"), dims=("lead", "latitude", "longitude"), coords=co, attrs=dict(units=u, long_name=name + ", daily mean"))
        return finish(xr.Dataset(out), np.datetime64(str(init)[:10], "ns"), "canglong-r5.1", "canglong-hf", f"CAS-Canglong R5.1, mean of {n} members, 1.5deg, no bias correction")

    def to_dataset(self, r, init, field="mean"):
        import xarray as xr
        from ...s2s import _finish
        U = {"z500": ("m", "500 hPa geopotential height"), "t850": ("K", "850 hPa temperature"), "t2m": ("K", "2 m temperature"),
             "msl": ("hPa", "mean sea-level pressure"),
             "tp": ("mm/day", "precipitation rate"), "u850": ("m/s", "850 hPa eastward wind"), "u200": ("m/s", "200 hPa eastward wind")}
        co = dict(latitude=90 - 1.5 * np.arange(121), longitude=1.5 * np.arange(240)); out = {}
        for v, (u, n) in U.items():
            if v not in self.fields: continue
            a = r[field][:, self.fields.index(v)] / {"z500": 9.80665, "msl": 100}.get(v, 1)
            a = np.concatenate([a, np.broadcast_to(a[:, -1:].mean(-1, keepdims=True), a[:, -1:].shape)], 1)     # no 90S row in the model: ring mean at 88.5S
            out[v] = xr.DataArray(a.astype("f4"), dims=("week", "latitude", "longitude"), coords=co, attrs=dict(units=u, long_name=n + ", weekly mean"))
        return _finish(out, dt.datetime.fromisoformat(str(init)[:10]), list(range(1, 7)), "canglong-r5.1", "canglong",
                       f"CAS-Canglong R5.1, mean of {len(r['models']) * r['members']} members, 1.5deg")

__all__ = ["CanglongR51", "NAMES"]
