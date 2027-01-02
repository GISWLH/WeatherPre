"""Validate product metadata and interpolate before computing scalar wind speed."""

import hashlib
import io
import os

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from ..common import cfgrib, gcs_open
from ..registry import WB2_CLIM
from .archives import CACHE, files, save


def match(lat, lon, values, sites):
    """Bilinear on a global rectilinear grid, including Gaussian latitudes."""
    x = (sites.LONGITUDE.to_numpy() - lon[0]) % 360 + lon[0]
    if np.any(x > lon[-1]) and np.isclose(lon[-1] + (lon[1] - lon[0]), lon[0] + 360):
        lon = np.append(lon, lon[0] + 360)
        values = np.concatenate([values, values[:, :1]], axis=1)
    points = np.column_stack([sites.LATITUDE, x])
    grid = RegularGridInterpolator((lat, lon), values, bounds_error=False, fill_value=np.nan)
    return grid(points)


def precip(amount, start, end):
    """Resolve six-hour buckets and running totals, preserving gaps and rejecting resets."""
    if end - start == 6:
        result = amount[end]
    elif start == 0 and end - 6 in amount:
        result = amount[end] - amount[end - 6]
    else:
        raise ValueError(f"Unsupported or incomplete accumulation {start}-{end}")
    return np.where(result >= 0, result, np.nan)


def cached_fields(name, init, hours, sites):
    """Invalidate a station slice when its site list, leads or GRIB files change."""
    raw = [path for path, _, _ in files(name, init, hours)]
    fingerprint = hashlib.sha256(sites.to_csv().encode())
    for path in raw:
        timestamp = path.stat().st_mtime_ns if path.exists() else 0
        fingerprint.update(f"{path}:{timestamp}".encode())
    path = CACHE / "matched" / f"{name}-{init:%Y%m%d%H}-{fingerprint.hexdigest()[:20]}.npz"
    if path.exists():
        with np.load(path) as data:
            # CFS bundles can have the same last step but different requested windows.
            if name != "cfsv2" or hours.issubset(data["hours"]):
                return {int(h): dict(zip("TVP", row)) for h, row in zip(data["hours"], data["values"]) if h in hours}, str(data["version"])
    steps, version = operational(name, init, hours, sites)
    if steps:
        missing = np.full(len(sites), np.nan)
        values = [[step.get(var, missing) for var in "TVP"] for step in steps.values()]
        buf = io.BytesIO()
        np.savez(buf, hours=list(steps), values=values, version=version)
        save(path, buf.getvalue())
    return steps, version


def operational(name, init, hours, sites):
    cfgrib()
    import eccodes as ec

    fields = {k: {} for k in ("2t", "10u", "10v", "tp")}
    starts, grids, versions = {}, {}, set()
    for path, _, _ in files(name, init, hours):
        if not path.exists():
            continue
        with path.open("rb") as fd:
            while (g := ec.codes_grib_new_from_file(fd)) is not None:
                try:

                    def read(key):
                        return ec.codes_get(g, key)

                    if (
                        read("dataDate") != int(init.strftime("%Y%m%d"))
                        or read("dataTime") != init.hour * 100
                        or read("stepUnits") != 1
                        or read("scanningMode") != 0
                    ):
                        raise ValueError(f"Unexpected GRIB cycle, step units or grid: {path}")
                    h = read("endStep")
                    if h not in hours:
                        continue
                    key = read("shortName")
                    if key not in fields or h in fields[key]:
                        raise ValueError(f"Unexpected or duplicate {key} +{h}: {path}")
                    versions.add(str(read("generatingProcessIdentifier")))
                    grid = read("md5GridSection")
                    if grid not in grids:
                        grids[grid] = (ec.codes_get_array(g, "distinctLatitudes"), ec.codes_get_array(g, "distinctLongitudes"))
                    lat, lon = grids[grid]
                    values = ec.codes_get_values(g).reshape(len(lat), len(lon))
                    if read("bitmapPresent"):
                        values[values == read("missingValue")] = np.nan
                    unit = read("units")
                    if key == "tp":
                        if read("stepType") != "accum" or unit not in ("m", "kg m**-2"):
                            raise ValueError(f"Unsupported precipitation in {path}")
                        starts[h] = read("startStep")
                    elif read("stepType") != "instant" or unit != ("K" if key == "2t" else "m s**-1"):
                        raise ValueError(f"Unexpected {key} units or averaging in {path}")
                    fields[key][h] = match(lat, lon, values, sites) * (1000 if unit == "m" else 1)
                finally:
                    ec.codes_release(g)
    result = {}
    for h in sorted(hours):
        step = {}
        if h in fields["2t"]:
            step["T"] = fields["2t"][h] - 273.15
        if h in fields["10u"] and h in fields["10v"]:
            step["V"] = np.hypot(fields["10u"][h], fields["10v"][h])
        if h in starts and (starts[h] != 0 or h == 6 or starts.get(h - 6) == 0):
            step["P"] = precip(fields["tp"], starts[h], h)
        if step:
            result[h] = step
    return result, ",".join(sorted(versions))


def climatology(plan, sites):
    """Use the same valid six-hour slots as forecasts, with the WB2 day-of-year convention."""
    times = sorted({time for _, _, _, start, end in plan for time in pd.date_range(start, end, freq="6h", inclusive="right")})
    names = ["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "total_precipitation_6hr"]
    ds = gcs_open(WB2_CLIM)[names].sel(dayofyear=sorted({t.dayofyear for t in times})).load()
    result = {}
    for time in times:
        step = ds.sel(dayofyear=time.dayofyear, hour=time.hour)
        arrays = step.to_array().transpose("latitude", "longitude", "variable").values
        temp, u, v, rain = match(ds.latitude.values, ds.longitude.values, arrays, sites).T
        result[time] = {"T": temp - 273.15, "V": np.hypot(u, v), "P": rain * 1000}
    return result


def aurora(init, sites):
    """One cached two-day ZeroGPU hindcast from operational IFS analyses."""
    path = CACHE / f"aurora-{init:%Y%m%d%H}.nc"
    if not path.exists():
        from ..adapters import hf_space

        if not os.environ.get("HF_TOKEN"):
            raise ValueError("Set HF_TOKEN for a new Aurora run")
        ds = hf_space.aurora(init.to_pydatetime(), list(range(6, 49, 6)))
        tmp = path.with_suffix(".tmp")
        ds[["t2m"]].to_netcdf(tmp)
        tmp.replace(path)
    data = xr.load_dataset(path, decode_timedelta=False)
    if pd.Timestamp(data.init_time.values) != init or data.t2m.attrs["units"] != "K" or list(data.lead.values) != list(range(6, 49, 6)):
        raise ValueError("Unexpected Aurora cache")
    return {
        int(h): {"T": match(data.latitude.values, data.longitude.values, step, sites) - 273.15}
        for h, step in zip(data.lead.values, data.t2m.values)
    }
