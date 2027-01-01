"""Daily-mean forecasts and scores: puts daily-step models (CAS-Canglong R5.1) and 6-hourly models on the same quantity.

Daily mean = mean of 00, 06, 12 and 18 UTC, for forecasts, ERA5 and climatology alike; tp is the 24 h total [mm/day]. Day d covers hours 24(d-1) .. 24d-6 after a 00Z init.
Schema: dims (lead, latitude, longitude) with lead = 24 d [h]; valid_time = first hour of that day; attrs mean="daily".

Lead 0 is the initial state: taken from the forecast data where it exists (IFS, GEFS), otherwise from ERA5 for the
WeatherBench 2 runs that start from ERA5 (GraphCast, Pangu, FuXi)."""
from __future__ import annotations
import warnings
import numpy as np, pandas as pd, xarray as xr
from . import registry as R
from .common import gcs_open

VARIABLES = ("z500", "t850", "t2m", "msl", "tp")
WB2 = {"z500": ("geopotential", 500, 9.80665), "t850": ("temperature", 850, 1.0), "t2m": ("2m_temperature", None, 1.0), "msl": ("mean_sea_level_pressure", None, 100.0),
       "tp": ("total_precipitation_24hr", None, 1e-3)}
ERA5_LAST = np.datetime64("2021-12-31")
H, DAY = np.timedelta64(1, "h"), np.timedelta64(1, "D")

def _era5(times, variables) -> xr.Dataset:
    """ERA5 at the given times, WeatherPre names and units, 1.5 deg."""
    d = gcs_open(R.WB2_TRUTH); out = {}
    for v in variables:
        n, lev, k = WB2[v]; a = d[n].sel(time=np.asarray(times, "datetime64[ns]"))
        out[v] = (a.sel(level=lev, drop=True) if lev else a).load() / k
    return xr.Dataset(out).sortby("latitude")

def finish(u: xr.Dataset, init, model, backend, source) -> xr.Dataset:
    it = np.datetime64(init, "ns"); u = u.assign_coords(init_time=it, valid_time=("lead", it + (u.lead.values.astype(int) - 24) * H)); u["lead"].attrs["units"] = "hours"
    u.attrs.update(model=model, backend=backend, source=source, init=f"{pd.Timestamp(it):%Y-%m-%dT%HZ}", scale="weather", mean="daily")
    return u.sortby("latitude").transpose("lead", "latitude", "longitude")

def from_leads(u: xr.Dataset, days) -> xr.Dataset:
    """6-hourly weather-schema forecast including lead 0 -> daily means; days with a missing step are left out."""
    have = set(int(h) for h in u.lead.values); ok = [d for d in days if all(h in have for h in range(24 * d - 24, 24 * d, 6))]
    if not ok: raise ValueError("no complete day: 6-hourly steps are needed")
    if len(ok) < len(list(days)): warnings.warn(f"{u.attrs.get('model')}: days {sorted(set(days) - set(ok))} incomplete - skipped")
    v = [x for x in VARIABLES if x in u and x != "tp"]; w = u[v].drop_vars(["valid_time", "init_time"], errors="ignore")
    m = xr.concat([w.sel(lead=list(range(24 * d - 24, 24 * d, 6))).mean("lead") for d in ok], "lead").assign_coords(lead=[24 * d for d in ok])
    for x in v: m[x].attrs = {**u[x].attrs, "long_name": u[x].attrs.get("long_name", x) + ", daily mean"}
    if "tp" in u and all(24 * d in have for d in ok):                   # accumulated since init -> daily totals
        z = u.tp.drop_vars(["valid_time", "init_time"], errors="ignore"); m["tp"] = xr.concat([z.sel(lead=24 * d, drop=True) - (z.sel(lead=24 * d - 24, drop=True) if d > 1 else 0) for d in ok], "lead").assign_coords(lead=[24 * d for d in ok]).clip(min=0).assign_attrs(units="mm/day", long_name="precipitation, daily total")
    return finish(m, u.init_time.values, *(u.attrs.get(k, "") for k in ("model", "backend", "source")))

def _wb2_rain(key, t, days) -> xr.DataArray | None:
    """Daily totals [mm/day] of a WeatherBench 2 forecast, or None (Pangu has no precipitation). The archive has metres, except FuXi: mm."""
    d = gcs_open(R.WB2_HOSTED[key]["path"]).sel(time=np.datetime64(t, "ns")); td = lambda h: np.array(h, "timedelta64[h]").astype("timedelta64[ns]")
    days = [x for x in days if td(24 * x) in d.prediction_timedelta.values]
    for n in ("total_precipitation_24hr", "total_precipitation_24hr_from_6hr"):
        if n in d and days:
            return (d[n].sel(prediction_timedelta=td([24 * x for x in days])).load() * (1 if key == "fuxi" else 1000)).clip(min=0).rename(prediction_timedelta="lead").assign_coords(lead=[24 * x for x in days]) \
                .drop_vars("time", errors="ignore").assign_attrs(units="mm/day", long_name="precipitation, daily total")

def forecast(model, variables, days, init, cache=None, verbose=True) -> xr.Dataset:
    """Daily means of days 1..N of a hosted model, 00Z init."""
    from . import api, catalog as C
    from .s2s import to_1p5
    days = list(days); t = api._init(init); vs = [v for v in variables if v in VARIABLES]; m = api._canon(model)
    if not vs: raise ValueError(f"daily means are available for {', '.join(VARIABLES)}")
    if t == "latest" or t.hour: raise api.BackendUnavailable("daily means need a dated 00Z init, e.g. init='2020-10-03'")
    if m == "canglong-r5.1":
        from .adapters import canglong_hf
        u = canglong_hf.daily(m, t, days, vs, cache or api.DATA)
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*leads \[0\] not in the hosted data.*")
            be, key, _ = api.resolve(m, t, [24]); rain = "tp" in vs and be == "wb2"; ask = [v for v in vs if v != "tp"] if be == "wb2" else vs
            if not ask: raise ValueError(f"{m}: ask for tp together with another variable")
            part = [v for v in ask if v != "tp"] if be == "gefs" else ask; h = list(range(0, 24 * max(days) + (6 if "tp" in part else 0), 6))
            if not part: raise ValueError(f"{m}: ask for tp together with another variable")
            u = api.forecast(m, part, init=t, lead_hours=h, cache=cache, verbose=False)
            if part != ask:                                                 # GEFS has no rain at lead 0: fetch it on its own
                r = api.forecast(m, ["tp"], init=t, lead_hours=h[1:] + [24 * max(days)], cache=cache, verbose=False).tp
                u = u.drop_vars("valid_time").reindex(lead=[*h, 24 * max(days)]).assign(tp=r.drop_vars(["valid_time", "init_time"], errors="ignore"))
        if u.sizes["latitude"] != 121: u = to_1p5(u)
        if 0 not in u.lead.values:
            if u.attrs.get("backend") != "wb2" or C.get(m).kind != "AI": raise api.BackendUnavailable(f"{m}: no initial state (lead 0) for the first daily mean")
            a = _era5([np.datetime64(t)], [v for v in vs if v in u]).rename(time="lead").assign_coords(lead=[0]).assign_coords(latitude=u.latitude, longitude=u.longitude)
            at = {v: u[v].attrs for v in u.data_vars}; b = u.attrs; i = u.init_time.values
            u = xr.concat([a, u.drop_vars(["valid_time", "init_time"])], "lead").transpose("lead", "latitude", "longitude").assign_coords(init_time=i); u.attrs = b
            for v in at: u[v].attrs = at[v]
        u = from_leads(u, days); p = _wb2_rain(key, t, [int(h) // 24 for h in u.lead.values]) if rain else None
        if p is not None: u["tp"] = p.transpose("lead", "latitude", "longitude").reindex(lead=u.lead)
    if verbose: print(f"[weatherpre] {m} init={u.attrs['init']} backend={u.attrs['backend']} daily means, days {int(u.lead[0]) // 24}..{int(u.lead[-1]) // 24} vars={','.join(u.data_vars)}")
    return u

def _stack(u, t0) -> xr.Dataset:
    """Daily means -> WeatherBench 2 names; label = first hour of the day."""
    n = {}
    for v in u.data_vars: name, lev, k = WB2[v]; n[name] = (u[v] * k).expand_dims(level=[lev]) if lev else u[v] * k
    return xr.Dataset(n)

def truth(init, days, variables) -> tuple[xr.Dataset, xr.Dataset]:
    """(ERA5 daily means, daily climatology 1990-2019) in the WeatherBench 2 schema."""
    d0 = np.datetime64(init, "D"); dd = d0 + (np.array(list(days)) - 1) * DAY
    mv = [v for v in variables if v != "tp"]; rain = len(mv) < len(variables)
    e = _era5(np.concatenate([d.astype("datetime64[h]") + np.arange(0, 24, 6) * H for d in dd]), mv)
    e = xr.concat([e.isel(time=slice(4 * i, 4 * i + 4)).mean("time") for i in range(len(dd))], "time").assign_coords(time=dd.astype("datetime64[ns]"))
    if rain: e["tp"] = _era5(dd + DAY, ["tp"]).tp.assign_coords(time=dd.astype("datetime64[ns]"))      # the 24 h up to the end of each day
    c = gcs_open(R.WB2_CLIM); doy = sorted({int(pd.Timestamp(d).dayofyear) for d in dd}); o = {}
    for v in mv: n, lev, _ = WB2[v]; a = c[n].sel(dayofyear=doy); o[n] = (a.sel(level=[lev]) if lev else a).load().mean("hour")
    if rain:
        nx = [int(pd.Timestamp(d + DAY).dayofyear) for d in dd]; a = c["total_precipitation_24hr"].sel(hour=0, drop=True).sel(dayofyear=sorted(set(nx))).load()
        o["total_precipitation_24hr"] = xr.concat([a.sel(dayofyear=nx[[int(pd.Timestamp(d).dayofyear) for d in dd].index(j)], drop=True) for j in doy], "dayofyear").assign_coords(dayofyear=doy)
    return _stack(e, d0), xr.Dataset(o).sortby("latitude")

def score(u: xr.Dataset, obs, clim) -> pd.DataFrame:
    """Area-weighted RMSE and ACC of each day (WeatherBench-X). Columns: variable, lead_h, rmse, acc."""
    from .evaluate import evaluate
    vs = [v for v in VARIABLES if v in u]; t0 = np.datetime64(u.init_time.values, "ns"); days = u.lead.values.astype(int) // 24
    p = _stack(u[vs].drop_vars(["init_time", "valid_time"]), t0).assign_coords(lead=((days - 1) * DAY).astype("timedelta64[ns]")).rename(lead="prediction_timedelta").expand_dims(time=[t0])
    p = p.assign_coords(latitude=obs.latitude.values, longitude=obs.longitude.values)
    r = evaluate(p, obs, np.array([t0]), [int(h) for h in (days - 1) * 24], tuple(vs), clim).to_dataframe().reset_index()
    h = (r.lead_time / pd.Timedelta(hours=1)).astype(int) + 24
    return pd.concat([pd.DataFrame({"variable": v, "lead_h": h, "rmse": r[f"{v}_rmse"] / WB2[v][2], "acc": r[f"{v}_acc"]}) for v in vs], ignore_index=True)

def compare(models, variables, leads, init, cache=None, verbose=True, extra=None):
    """-> (forecasts, scores, truth label, skipped). Used by `weatherpre.compare(..., mean="daily")`."""
    from . import api
    days = list(range(1, leads.max_hours // 24 + 1)); fc, skipped = {}, {}
    for m in models:
        try: fc[m] = forecast(m, variables, days, init, cache, verbose)
        except Exception as e: skipped[m] = f"{type(e).__name__}: {str(e)[:200]}"
    fc.update(extra or {})
    if not fc: raise api.BackendUnavailable(f"no model produced daily means: {skipped}")
    t0 = next(iter(fc.values())).init_time.values
    if np.datetime64(t0, "D") + len(days) * DAY > ERA5_LAST: return fc, pd.DataFrame(), "none (ERA5 in WeatherBench 2 ends 2021-12 here)", skipped
    obs, clim = truth(t0, days, [v for v in variables if v in VARIABLES]); rows = []
    for m, u in fc.items(): s = score(u, obs, clim); s.insert(0, "model", m); rows.append(s)
    sc = pd.concat(rows, ignore_index=True); sc.insert(0, "init", str(t0)[:13])
    return fc, sc, "ERA5 daily means (WeatherBench 2), ACC vs 1990-2019 climatology", skipped
