"""CAS-Canglong V6 and R5.1 hindcasts, published next to the weights on Hugging Face as small 1.5 deg netCDF files in the S2S schema.

`hindcast/index.json` in each repository lists the available starts. Other dates need a GPU and an ERA5 state: see
`weatherpre.canglong` (CanglongV6, CanglongR51)."""
from __future__ import annotations
import datetime as dt, json, urllib.request, warnings
from pathlib import Path
import xarray as xr

REPOS = {"canglong-v6": "LonghaoWang/CAS-Canglong-V6", "canglong-r5.1": "LonghaoWang/CAS-Canglong-R5.1"}
URL = "https://huggingface.co/{repo}/resolve/main/hindcast/{name}"

def _get(repo: str, name: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(URL.format(repo=repo, name=name), headers={"User-Agent": "weatherpre"}), timeout=120) as r:
        return r.read()

def starts(model: str) -> list[str]:
    """Published hindcast starts, 'YYYY-MM-DD' (00Z)."""
    return json.loads(_get(REPOS[model], "index.json"))["starts"]

def daily(model: str, init, days, variables, cache: Path) -> xr.Dataset:
    """Published daily means (see weatherpre.daily), R5.1 only."""
    from ..api import BackendUnavailable
    have = json.loads(_get(REPOS[model], "index.json")).get("daily", []); day = f"{init:%Y-%m-%d}"
    if day not in have:
        raise BackendUnavailable(f"{model}: daily means are published for {', '.join(have) or 'no start yet'}, not for {day}. "
                                 f"Run other dates with weatherpre.canglong.CanglongR51.forecast_daily on a GPU (https://huggingface.co/{REPOS[model]}).")
    f = Path(cache) / model / f"daily_{day}.nc"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True); p = f.with_suffix(".part"); p.write_bytes(_get(REPOS[model], f"daily_{day}.nc")); p.replace(f)
    with xr.open_dataset(f, decode_timedelta=False) as d: u = d.load()          # keep lead in hours
    ok = [24 * d for d in days if 24 * d in u.lead.values]
    if not ok: raise BackendUnavailable(f"{model}: daily means cover days 1..{int(u.lead.max()) // 24} only")
    return u[[v for v in variables if v in u]].sel(lead=ok)

def forecast(model: str, init, weeks, variables, cache: Path) -> xr.Dataset:
    from ..api import BackendUnavailable
    have = starts(model); day = "latest" if init == "latest" else f"{init:%Y-%m-%d}"
    if day not in have or (init != "latest" and init.hour):
        cls = {"canglong-v6": "CanglongV6", "canglong-r5.1": "CanglongR51"}[model]
        raise BackendUnavailable(f"{model}: hosted hindcasts exist for {len(have)} starts ({have[0]} .. {have[-1]}, 00Z), not for {day}. "
                                 f"Run other dates with weatherpre.canglong.{cls} on a GPU (https://huggingface.co/{REPOS[model]}).")
    f = Path(cache) / model / f"{day}.nc"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True); p = f.with_suffix(".part"); p.write_bytes(_get(REPOS[model], f.name)); p.replace(f)
    with xr.open_dataset(f) as d: u = d.load()
    ok = [w for w in weeks if w in u.week.values]
    if not ok: raise BackendUnavailable(f"{model}: forecasts cover weeks 1..{int(u.week.max())} only")
    if len(ok) < len(weeks): warnings.warn(f"{model}: weeks {sorted(set(weeks) - set(ok))} beyond week {int(u.week.max())} - skipped")
    if u.attrs.get("model") != model or dt.datetime.fromisoformat(str(u.init_time.values)[:10]) != init: raise ValueError(f"{f}: not the requested forecast")
    return u[[v for v in variables if v in u]].sel(week=ok)
