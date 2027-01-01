"""Regenerates every README image/table from real runs.   python scripts/make_examples.py <stage> ...
stages: aifs_latest | aurora | hours | week | days15 | latest_models | hero | quickstart | s2s"""
import sys, warnings, pathlib, pickle, numpy as np, xarray as xr
warnings.filterwarnings("ignore")
import weatherpre as wp
from weatherpre import maps, registry as R, horizon
from weatherpre.common import gcs_open
IMG = pathlib.Path("docs/img"); IMG.mkdir(parents=True, exist_ok=True)
RES = pathlib.Path("results/examples"); RES.mkdir(parents=True, exist_ok=True)
INIT = "2020-10-03"
AUR = pathlib.Path("data/forecasts/aurora_2020-10-03T00Z_360h.nc")
AUR_H = pathlib.Path("data/forecasts/aurora_2020-10-03T00Z_48h.nc")
CACHE = pathlib.Path("data/cache"); CACHE.mkdir(parents=True, exist_ok=True)   # re-style plots without re-downloading

def cached(key, fn):
    f = CACHE / f"{key}.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    out = fn(); pickle.dump(out, open(f, "wb")); return out

def era5_z500(valid):
    ds = gcs_open(R.WB2_TRUTH); return (ds.geopotential.sel(time=np.datetime64(valid, "ns"), level=500) / 9.80665).sortby("latitude").load()

def aurora_extra(preset=None):
    f = AUR_H if preset == "hours" else AUR       # Aurora 0.25deg run on HF ZeroGPU (see run_aurora.py); optional
    if not f.exists(): return {}
    return {"aurora": xr.open_dataset(f).load()}

def horizon_stage(preset, lead_for_map, title):
    def run():
        fc, table, info = horizon.compare("auto", INIT, preset, extra=aurora_extra(preset))
        return {m: d.load() for m, d in fc.items()}, table, info
    fc, table, info = cached(preset, run)
    print("truth:", info["truth"], "skipped:", info["skipped"])
    table.round(3).to_csv(RES / f"{INIT}_{preset}_scores.csv", index=False)
    valid = np.datetime64(INIT + "T00") + np.timedelta64(lead_for_map, "h")
    truth = cached(f"era5_z500_{str(valid)[:13]}", lambda: era5_z500(valid))
    maps.plot_models({m: d for m, d in fc.items() if d.sizes["latitude"] < 400 or m == "aurora"}, "z500", lead_for_map, truth,
                     str(IMG / f"{INIT}_{preset}_z500_models.png"), f"{title}: +{lead_for_map} h from {INIT} 00Z",
                     scores=table, subtitle=f"500 hPa geopotential height [dam], valid {str(valid)[:13].replace('T', ' ')}Z  ·  "
                     f"ERA5 = verifying analysis  ·  bold line = 588 dam (subtropical high edge)")
    maps.plot_scores(table, str(IMG / f"{INIT}_{preset}_scores.png"), f"{title}: forecast error vs lead time, init {INIT} 00Z",
                     subtitle=f"area-weighted RMSE vs {info['truth'].replace(' (WeatherBench 2)', '')}, scored with WeatherBench-X  ·  solid = AI, dashed = NWP  ·  lower is better")
    return fc, table

stage = sys.argv[1:]
if "aifs_latest" in stage:
    ds = cached("aifs", lambda: wp.forecast("aifs", init="latest", lead_days=15).load())
    maps.plot_maps(ds, ("z500", "t2m", "tp"), [24, 120, 240, 360], str(IMG / "aifs_latest_maps.png"))
if "hours" in stage:
    fc, table = horizon_stage("hours", 24, "Next 48 h")
    maps.plot_maps(fc["ifs-hres"], ("z500", "t2m", "msl"), [6, 12, 24, 48], str(IMG / f"{INIT}_hours_hres_maps.png"))
if "week" in stage:   horizon_stage("week", 168, "Next week")
if "days15" in stage: horizon_stage("15days", 360, "Next 15 days")
if "latest_models" in stage:
    fc, table, info = cached("latest", lambda: horizon.compare("auto", "latest", "week"))
    print(info["truth"], info["skipped"])
    if len(table): table.round(3).to_csv(RES / "latest_week_scores.csv", index=False)
    if "consensus" in info: info["consensus"].round(3).to_csv(RES / "latest_week_consensus.csv", index=False)
    init = next(iter(fc.values())).attrs["init"]
    for v in ("z500", "t2m"):
        maps.plot_models(fc, v, 120, None, str(IMG / f"latest_week_{v}_models.png"), f"Latest cycle: +120 h from {str(init)[:13].replace('T', ' ')}Z",
                         subtitle=f"{maps.STYLE[v]['label']}  ·  valid times are in the future: no verification yet, compare the models by eye")
if "hero" in stage:           # README hero: daily means of days 1-15, every Monday; dates fixed before scoring (FuXi's archive ends 2020-12-16)
    M = ["canglong-r5.1", "graphcast", "pangu", "fuxi", "ifs-hres", "ifs-ens", "gefs"]; I = [str(np.datetime64("2020-10-05") + np.timedelta64(7 * k, "D")) for k in range(11)]
    c = cached("hero", lambda: wp.compare(M, "t2m,t850,tp,z500,msl", "15d", init=I, mean="daily"))
    daily = c.scores.groupby(["model", "variable", "lead_h"], as_index=False)[["rmse", "acc"]].mean()
    daily.round(4).to_csv(RES / "2020-10_12_daily_scores.csv", index=False)
    maps.plot_daily(daily, str(IMG / "daily_2020-10_12_scores.png"), title="Daily means, days 1–15: average of 11 forecasts, every Monday from 5 October to 14 December 2020",
                    subtitle="Scored against ERA5 at 1.5°. R5.1, IFS ENS and GEFS are ensemble means, the others single forecasts; dashed = physics-based. "
                             "Public GraphCast, Pangu and IFS HRES archives end at day 10; Pangu has no precipitation.")
    print(c); print("skipped:", c.skipped)
if "quickstart" in stage:     # the same four hosted models every 12 h (instantaneous fields)
    c = cached("quickstart", lambda: wp.compare(["graphcast", "pangu", "gefs", "ifs-hres"], "z500,t2m", "7d", init=INIT))
    c.summary().round(3).to_csv(RES / f"{INIT}_quickstart_scores.csv", index=False)
    c.plot_maps(str(IMG / "quickstart_z500_maps.png"), "z500", 120)
    print(c); print(c.ranking())
if "s2s" in stage:            # S2S: every Monday/Thursday init of October 2020, weeks 1-6, vs ERA5 weekly means
    S2S_MODELS = ["canglong-r5.1", "ifs-ext", "gefs", "cfsv2", "persistence", "climatology"]
    def run_s2s():
        c = wp.compare(S2S_MODELS, "t2m,z500,tp", "6w", init="2020-10-01..2020-10-29")
        c.forecasts = {m: d.load() for m, d in c.forecasts.items()}; return c
    c = cached("s2s_oct2020", run_s2s)
    # FuXi-S2S is scored independently on CUDA. Preserve it when refreshing the other models.
    import pandas as pd
    from comparison_figures import WEEK_FILE, draw, load_scores
    existing = pd.read_csv(RES / WEEK_FILE)
    fuxi = existing.loc[existing.model == "fuxi-s2s"]
    if len(fuxi) != 9 * 3 * 6 or c.skipped:
        raise ValueError("Missing October forecast scores")
    scores = pd.concat([c.scores, fuxi], ignore_index=True)
    means = scores.assign(mse=scores.rmse ** 2).groupby(["model", "variable", "week"], as_index=False).agg(
        rmse=("mse", "mean"), acc=("acc", "mean"), n_inits=("init", "nunique"))
    means["rmse"] = np.sqrt(means.rmse)
    scores.round(4).to_csv(RES / WEEK_FILE, index=False)
    means.round(3).to_csv(RES / "s2s_2020-10_scores.csv", index=False)
    draw(*load_scores())
    for wk in (1, 3):
        c.plot_maps(str(IMG / f"s2s_2020-10-01_week{wk}_t2m.png"), "t2m", wk)
    print(c); print(c.ranking("acc")); print("skipped:", c.skipped)
