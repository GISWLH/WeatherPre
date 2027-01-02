"""GHCNh, USCRN gauges and recent METARs, all times naive UTC."""

import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from xml.etree import ElementTree

import pandas as pd
import requests

from .archives import CACHE, get, save
from .panel import CONTINENT, GAUGES, region

BUCKET = "https://noaa-ghcnh-pds.s3.amazonaws.com"
IEM = "https://mesonet.agron.iastate.edu"
FIELDS = {"temperature": "T", "wind_speed": "V", "precipitation_24_hour": "P"}
LIMITS = {"T": (-90, 60), "V": (0, 100), "P": (0, 2000)}


def station_files(year, continents=False):
    prefix = f"hourly/access/by-year/{year}/psv/GHCNh_" + ("" if continents else "CH")
    params = {"list-type": 2, "prefix": prefix}
    while True:
        root = ElementTree.fromstring(get(f"{BUCKET}/?{urlencode(params)}"))
        for item in root.findall("{*}Contents"):
            key = item.findtext("{*}Key")
            if not continents or key.split("_")[-2] in CONTINENT:
                yield key, int(item.findtext("{*}Size")), item.findtext("{*}ETag")
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            break
        params["continuation-token"] = token


def ghcnh(item):
    key, size, tag = item
    path = CACHE / "obs" / key.split("/")[-1]
    stamp = path.with_suffix(".etag")
    if not (stamp.exists() and stamp.read_text() == tag and path.exists() and path.stat().st_size == size):
        raw = get(f"{BUCKET}/{key}")
        if len(raw) != size:
            raise IOError(f"Updated during download, retry {key}")
        save(path, raw)
        save(stamp, tag.encode())
    return path


def reports(path, first):
    cols = ["STATION", "DATE", "LATITUDE", "LONGITUDE"]
    for field in FIELDS:
        cols.extend([field, field + "_Quality_Code", field + "_Measurement_Code"])
    frame = pd.read_csv(path, sep="|", usecols=cols, dtype=str, keep_default_na=False)
    frame = frame[frame.DATE >= first.strftime("%Y-%m-%d")].copy()
    for field, code in FIELDS.items():
        value = pd.to_numeric(frame[field], errors="coerce")
        clean = frame[field + "_Quality_Code"].isin(["", "1"])
        if code == "P":
            # Require a reported 24 h amount. A trace is below measurement resolution.
            flag = frame[field + "_Measurement_Code"]
            clean &= flag.isin(["", "T"])
            value = value.mask(flag.eq("T") & value.notna(), 0)
        frame[code] = value.where(clean)
    return frame[["STATION", "DATE", "LATITUDE", "LONGITUDE", "T", "V", "P"]]


def metar(now, continents=False):
    # Fetch only the tail that may still be missing at NCEI.
    airport = {k[-4:]: k for k in CONTINENT if k[2] == "I"}
    prefix = "world" if continents else "iem"
    path = CACHE / f"{prefix}-{now:%Y%m%d%H}.csv"
    if not path.exists():
        if continents:
            ids = sorted(airport)
        else:
            stations = json.loads(get(f"{IEM}/geojson/network/CN__ASOS.geojson"))
            ids = sorted(f["id"] for f in stations["features"] if f["id"].startswith("Z"))
        start, stop = now - pd.Timedelta(days=3), now + pd.Timedelta(days=1)
        query = urlencode(
            dict(
                station=ids,
                data=["tmpc", "sknt"],
                year1=start.year,
                month1=start.month,
                day1=start.day,
                year2=stop.year,
                month2=stop.month,
                day2=stop.day,
                tz="Etc/UTC",
                format="onlycomma",
                latlon="yes",
                report_type=3,
            ),
            doseq=True,
        )
        save(path, get(f"{IEM}/cgi-bin/request/asos.py?{query}"))
    raw = pd.read_csv(path, na_values=["M"])
    return pd.DataFrame(
        dict(
            STATION=raw.station.map(airport) if continents else "CHI0000" + raw.station,
            DATE=raw.valid,
            LATITUDE=raw.lat,
            LONGITUDE=raw.lon,
            T=raw.tmpc,
            V=raw.sknt * (1852 / 3600),
        )
    )


def gauge(name, first, now):
    """USCRN P_CALC covers the hour ending at UTC_DATE + UTC_TIME."""
    parts = []
    for year in range(first.year, now.year + 1):
        filename = f"CRNH0203-{year}-{name}.txt"
        path = CACHE / "uscrn" / filename
        if not path.exists() or year >= pd.Timestamp.now("UTC").year - 1:
            try:
                save(path, get(f"https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/{year}/{filename}"))
            except requests.HTTPError as error:
                if error.response.status_code == 404:
                    continue
                raise
        parts.append(pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1, 2, 6, 7, 12], dtype=str))
    if not parts:
        return pd.DataFrame()
    rows = pd.concat(parts, ignore_index=True)
    rows.index = pd.to_datetime(rows[1] + rows[2], format="%Y%m%d%H%M")
    rows = rows.loc[(rows.index >= first) & (rows.index <= now)].sort_index()
    rows = rows[~rows.index.duplicated(keep=False)]
    if rows.empty:
        return pd.DataFrame()
    mm = pd.to_numeric(rows[12], errors="coerce")
    amount = mm.where(mm >= 0).rolling("24h", min_periods=24).sum().round(3)
    return pd.DataFrame(dict(STATION="USW000" + rows[0], DATE=rows.index, LATITUDE=rows[7], LONGITUDE=rows[6], P=amount)).reset_index(
        drop=True
    )


def quality(frame, now):
    frame = frame.copy()
    frame["DATE"] = pd.to_datetime(frame.DATE, format="mixed", utc=True).dt.tz_localize(None)
    for col in ("LATITUDE", "LONGITUDE", *LIMITS):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame[
        (frame.DATE <= now)
        & (frame.DATE == frame.DATE.dt.floor("6h"))
        & frame.LATITUDE.between(-90, 90)
        & frame.LONGITUDE.between(-180, 180)
    ].copy()
    for code, bounds in LIMITS.items():
        frame[code] = frame[code].where(frame[code].between(*bounds))
    # Reject conflicting duplicates per element. Exclude station moves from fixed-site matching.
    coords = frame.groupby("STATION")[["LATITUDE", "LONGITUDE"]]
    stable = (coords.max() - coords.min()).max(axis=1) <= 0.05
    sites = coords.first()[stable]
    grouped = frame[frame.STATION.isin(sites.index)].groupby(["STATION", "DATE"])[list(LIMITS)]
    valid = grouped.first().where(grouped.nunique() == 1).dropna(how="all")
    sites = sites.loc[valid.index.get_level_values(0).unique()]
    return sites, valid


def coalesce(sites, obs):
    """Use a single identifier for co-located ICAO and WMO reports, preferring WMO."""
    canonical = sites.assign(code=sites.index).groupby(["LATITUDE", "LONGITUDE"]).code.transform("max")
    renamed = obs.rename(index=canonical.to_dict(), level="STATION")
    grouped = renamed.groupby(level=["STATION", "DATE"])
    return grouped.first().where(grouped.nunique() == 1).dropna(how="all")


def complete_rain_weeks(obs):
    rain = obs.P.unstack("STATION").asfreq("6h")
    valid = rain.notna()
    complete = valid.copy()
    for day in range(1, 7):
        complete &= valid.shift(4 * day, fill_value=False)
    return set(valid.index[complete.any(axis=1)])


def regional_rain_weeks(obs, cutoff, days):
    """Keep the first complete rain week per continent even off the calendar schedule."""
    first_end = cutoff - pd.Timedelta(days=days - 7)
    ends = set()
    for _, sub in obs.groupby(obs.index.get_level_values("STATION").map(region)):
        eligible = [end for end in complete_rain_weeks(sub) if first_end <= end <= cutoff]
        if eligible:
            ends.add(min(eligible))
    return ends


def observations(now, days, continents=False):
    first = now - pd.Timedelta(days=days + 7)
    items = [item for year in range(first.year, now.year + 1) for item in station_files(year, continents)]
    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(ghcnh, items))
    data = pd.concat([reports(path, first) for path in files], ignore_index=True)
    tail = metar(now, continents)
    tail = tail[pd.to_datetime(tail.DATE) > pd.to_datetime(data.DATE).max()]
    frames = [data, tail]
    if continents:
        with ThreadPoolExecutor(5) as pool:
            frames.extend(pool.map(lambda name: gauge(name, first, now), GAUGES))
    sites, obs = quality(pd.concat(frames, ignore_index=True), now)
    obs = coalesce(sites, obs)
    # Require at least one complete day ending at the cutoff.
    counts = obs[["T", "V"]].unstack("STATION").sort_index()
    full = counts.asfreq("6h").rolling(4, min_periods=4).mean().notna().any(axis=1)
    cutoff = full[full].index.max()
    if pd.isna(cutoff):
        raise ValueError("No complete observation day")
    return sites, obs, cutoff
