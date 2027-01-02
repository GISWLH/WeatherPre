"""Preserve live R5.1-SR forecasts before the next release replaces them."""

import json
import re

import numpy as np
import pandas as pd
import xarray as xr

from ..adapters import canglong_earth
from .archives import CACHE, save
from .fields import match
from .scores import THRESHOLDS, score


def release_windows(record, cutoff):
    """Native weekly boundaries are inclusive calendar dates, converted to [start, end)."""
    published = pd.Timestamp(record["published"]).tz_convert("UTC").tz_localize(None)
    if published > cutoff:
        return
    init = pd.Timestamp(record["forecast_start_date"])
    for week in record["times"]:
        start = pd.Timestamp(week["start"])
        end = pd.Timestamp(week["end"]) + pd.Timedelta(days=1)
        if start != init + pd.Timedelta(weeks=int(week["week"]) - 1) or end != start + pd.Timedelta(weeks=1):
            raise ValueError("Unexpected Canglong forecast window")
        if published > start:
            status = "published_after_window_start"
        elif end > cutoff:
            status = "awaiting_observations"
        else:
            status = "window_complete"
        yield dict(
            version=record["model_version"],
            release=record["version"],
            input_period=record["input_data_period"],
            members=record["ensemble_size"],
            init=init,
            published=record["published"],
            available_at_init=published <= init,
            week=week["week"],
            valid_start=start,
            valid_end=end,
            cutoff=cutoff,
            status=status,
        )


def archive(cutoff):
    """Cache the two surface fields and retain a dated inventory, outside nominal-origin scores."""
    root = CACHE / "canglong"
    release = canglong_earth.release()
    version = release["version"]
    if not re.fullmatch(r"canglong-\d{8}-\d{8}-\d{8}T\d{6}Z", version):
        raise ValueError("Invalid Canglong release identifier")
    index = root / version / "release.json"
    surface = index.parent / "surface.nc"
    missing = not index.exists() or not surface.exists()
    published = pd.Timestamp(release["published"]).tz_convert("UTC").tz_localize(None)
    if missing and published <= cutoff:
        manifest = canglong_earth.manifest(version)
        attrs = manifest["attributes"]
        if attrs["model_version"] == "CAS-Canglong R5.1-SR":
            record = dict(version=version, published=release["published"], times=manifest["times"])
            for key in ("model_version", "forecast_start_date", "input_data_period", "ensemble_size"):
                record[key] = attrs[key]
            weeks = [row["week"] for row in release_windows(record, cutoff)]
            data = canglong_earth.forecast("latest", weeks, ["t2m", "tp"], root)
            if data.attrs["release"] != version or list(data.week.values) != weeks or set(data.data_vars) != {"t2m", "tp"}:
                raise ValueError("Incomplete or changed Canglong release, retry")
            save(surface, data.to_netcdf(engine="scipy"))
            save(index, json.dumps(record).encode())
    return pd.DataFrame(
        row for path in sorted(root.glob("*/release.json")) for row in release_windows(json.loads(path.read_text()), cutoff)
    )


def station_week(data, window, sites, obs):
    """Pair the native 00/06/12/18 UTC weekly mean and seven daily rain totals."""
    step = data.sel(week=window.week)
    start, end = window.valid_start, window.valid_end
    if (
        data.attrs["release"] != window.release
        or pd.Timestamp(step.valid_start.values) != start
        or pd.Timestamp(step.valid_end.values) != end
        or step.t2m.units != "K"
        or step.tp.units != "mm/day"
    ):
        raise ValueError("Inconsistent R5.1-SR cache")
    fields = step[["t2m", "tp"]].to_array().transpose("latitude", "longitude", "variable")
    temp, rain = match(step.latitude.values, step.longitude.values, fields.values, sites).T
    pairs = pd.DataFrame(
        dict(
            release=window.release,
            week=window.week,
            continent=sites.continent,
            station=sites.index,
            latitude=sites.LATITUDE,
            longitude=sites.LONGITUDE,
            forecast_C=temp - 273.15,
            forecast_mm=rain * 7,
            observed_C=np.nan,
            observed_mm=np.nan,
        )
    )
    if window.status == "window_complete":
        temp_times = pd.date_range(start, end, freq="6h", inclusive="left")
        rain_times = pd.date_range(start, end, freq="D", inclusive="right")
        # With only a native mean there is no way to remove individual forecast slots.
        pairs["observed_C"] = obs["T"].unstack("STATION").reindex(temp_times).mean(skipna=False)
        pairs["observed_mm"] = obs.P.unstack("STATION").reindex(rain_times).sum(min_count=7)
    return pairs


def issued_tables(sites, obs, cutoff, days):
    """Score complete weeks that began after publication, separately from nominal cycles."""
    inventory = archive(cutoff)
    results = {"r51-sr": inventory}
    pairs, scores = [], []
    if not inventory.empty:
        eligible = inventory[
            (inventory.status != "published_after_window_start") & (inventory.valid_start >= cutoff - pd.Timedelta(days=days))
        ]
        for release, windows in eligible.groupby("release"):
            data = xr.load_dataset(CACHE / "canglong" / release / "surface.nc")
            pairs.extend(station_week(data, week, sites, obs) for week in windows.itertuples())
    for matched in pairs:
        for (release, week, continent), group in matched.groupby(["release", "week", "continent"]):
            for unit, metric, threshold in [("C", "MAE_C", None), ("mm", "TS", THRESHOLDS["W"])]:
                valid = group[[f"observed_{unit}", f"forecast_{unit}"]].dropna()
                if not valid.empty:
                    result = score(*valid.to_numpy().T, threshold)
                    scores.append(dict(release=release, week=week, continent=continent, metric=metric, pairs=len(valid), **result))
    results["r51-sr-stations"] = (
        pd.concat(pairs, ignore_index=True)
        if pairs
        else pd.DataFrame(
            columns=[
                "release",
                "week",
                "continent",
                "station",
                "latitude",
                "longitude",
                "forecast_C",
                "forecast_mm",
                "observed_C",
                "observed_mm",
            ]
        )
    )
    results["r51-sr-scores"] = pd.DataFrame(
        scores, columns=["release", "week", "continent", "metric", "pairs", "score", "threshold_mm", "hits", "misses", "false_alarms"]
    )
    return results
