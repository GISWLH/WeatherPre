"""Bias-corrected ECMWF extended range for the October 2020 S2S comparison (the `ifs-ext`, corrected rows of the README).

For each start the mean error of the 20 reforecasts (2000-2019, same start date, lead week and grid cell, ensemble mean) against ERA5
is removed from the 2020 forecast. No 2020 data enter the correction. Rain is cut off at zero. Scored like every other model.
    python scripts/score_ifs_corrected.py      # about 2.5 GB of downloads -> results/examples/s2s_2020-10_scores_ifs_corrected.csv"""
import datetime as dt, pathlib, time, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from weatherpre import s2s
from weatherpre.common import gcs_open
from weatherpre.registry import B
warnings.filterwarnings("ignore")
INITS = [f"2020-10-{d:02d}" for d in (1, 5, 8, 12, 15, 19, 22, 26, 29)]
WEEKS = list(range(1, 7)); LEADS = ((np.array(WEEKS) - 1) * s2s.WEEK).astype("timedelta64[ns]")
OUT = pathlib.Path("results/examples/s2s_2020-10_scores_ifs_corrected.csv")
RE = B + "ifs_extended_range/weekly/ifs-ext-reforecast-{}-weekly_avg_ens_mean.zarr"

def load(d, tries=6):
    for k in range(tries):
        try: return d.load()
        except Exception:
            if k == tries - 1: raise
            time.sleep(5)

def bias(v):
    """dict init -> (week, latitude, longitude) mean reforecast error in WeatherPre units, latitude ascending."""
    name, lev, scale, _, _ = s2s.WB2_VARS[v]
    fc, era = gcs_open(RE.format("full-single-level" if lev is None else "pressure-levels"))[name], gcs_open(s2s.ERA5_WEEKLY)[name]
    if lev is not None: fc, era = fc.sel(level=lev), era.sel(level=lev)
    dims = ("latitude", "longitude")
    with ThreadPoolExecutor(8) as p:
        obs = dict(zip(range(2000, 2020), p.map(lambda y: load(era.sel(time=slice(f"{y}-10-01", f"{y}-12-08"))).sortby("latitude").transpose("time", *dims), range(2000, 2020))))
        def one(a):
            i, y = a
            f = load(fc.sel(forecast_time=i, hindcast_year=y - 2020, prediction_timedelta=LEADS)).sortby("latitude").transpose("prediction_timedelta", *dims)
            assert str(f.time.values)[:10] == f"{y}{i[4:]}"
            return f.values - obs[y].sel(time=f.time.values + LEADS).values
        return {i: np.mean(list(p.map(one, [(i, y) for y in range(2000, 2020)])), 0) * scale for i in INITS}

if __name__ == "__main__":
    V = ["t2m", "z500", "tp"]; E = {v: bias(v) for v in V}; rows = []
    for i in INITS:
        d = s2s.ifs_ext(dt.datetime.fromisoformat(i), WEEKS, V).load()
        for v in V: d[v] = d[v] - E[v][i]
        d["tp"] = d.tp.clip(min=0); r = s2s.score(d, V)
        rows += [pd.DataFrame(dict(init=i + "T00", model="ifs-ext-corrected", variable=v, week=r.week, rmse=r[f"{v}_rmse"], acc=r[f"{v}_acc"])) for v in V]
    s = pd.concat(rows, ignore_index=True); s.round(4).to_csv(OUT, index=False)
    print(s.groupby(["variable", "week"])[["rmse", "acc"]].mean().round(3).unstack("week").to_string()); print("wrote", OUT)
