"""Rolling cache of operational surface GRIB messages, indexed by cycle and lead."""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import local

import pandas as pd
import requests

from ..adapters import cfs, ecmwf_opendata, gefs, noaa_s3

CACHE = Path("data/station")
ECMWF = "https://storage.googleapis.com/ecmwf-open-data"
_worker = local()
MODELS = ("gfs", "aigfs", "gefs", "ifs-hres", "aifs-single", "cfsv2")


def get(url, span=None):
    if not hasattr(_worker, "session"):
        _worker.session = requests.Session()
    headers = {"Range": f"bytes={span[0]}-{span[1] - 1}"} if span else {}
    for attempt in range(4):
        try:
            with _worker.session.get(url, headers=headers, timeout=90) as response:
                response.raise_for_status()
                data = response.content
                if span and (response.status_code != 206 or len(data) != span[1] - span[0]):
                    raise OSError("invalid byte range")
                return data
        except OSError as error:
            if attempt == 3 or isinstance(error, requests.HTTPError) and error.response.status_code == 404:
                raise
            time.sleep(2**attempt)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def window_plan(cutoff, days=30, rain_ends=(), *, continents=False):
    """Sample fixed calendar cycles, keeping only windows fully inside the observation period."""
    first = cutoff - pd.Timedelta(days=days)
    origins = pd.date_range(first.normalize() - pd.Timedelta(days=35), cutoff, freq="6h")
    for init in origins:
        # Stable subsampling allows unattended runs to reuse yesterday's downloads.
        n = init.toordinal()
        daily = (init.hour == 0 and n % 3 == 0) or (n % 5 == 0 and init.hour == 6 * (1 + n % 3))
        recent = init >= cutoff - pd.Timedelta(days=3)
        for scale, width, count in [("D", 1, 15), ("W", 7, 6)]:
            if scale == "D" and not (daily or recent):
                continue
            for lead in range(1, count + 1):
                end = init + pd.Timedelta(days=width * lead)
                start = end - pd.Timedelta(days=width)
                if scale == "W":
                    # Retain sparse fully reported weeks irrespective of rain amount.
                    if init.hour and lead > 2:
                        continue
                    scheduled = daily if continents else (init.hour == 0 and n % 3 == 0)
                    if not scheduled and end not in rain_ends:
                        continue
                if first <= start and end <= cutoff:
                    yield init, scale, lead, start, end


def horizon(name, init):
    if name == "gefs":
        return 840 if init.hour == 0 else 384
    if name == "cfsv2":
        return 1008
    if name == "ifs-hres" and init.hour in (6, 18):
        return 144
    return 360


def required(plan):
    cycles = {}
    for init, scale, lead, start, end in plan:
        stop = (end - init) // pd.Timedelta(hours=1)
        begin = (start - init) // pd.Timedelta(hours=1)
        for name in MODELS:
            if stop <= horizon(name, init):
                hours = cycles.setdefault((name, init), set())
                hours.update(range(begin + 6, stop + 1, 6))
                if begin and name in ecmwf_opendata.MODELS:
                    hours.add(begin)
    return cycles


def noaa_ranges(index, h):
    rows = index.splitlines()
    spans = []
    for i, row in enumerate(rows):
        # At +6 the running total duplicates the first bucket and may be the last record.
        if len(spans) == 4:
            break
        if re.search(r":TMP:2 m above ground:|:[UV]GRD:10 m above ground:", row) or f":APCP:surface:{h - 6}-{h} hour acc" in row:
            spans.append((int(row.split(":")[1]), int(rows[i + 1].split(":")[1])))
    return spans


def surface(name, init, h):
    if name in ecmwf_opendata.MODELS:
        model, stream = ecmwf_opendata.MODELS[name]
        root = f"{ECMWF}/{init:%Y%m%d/%H}z/{model}/0p25/{stream}/{init:%Y%m%d%H}0000-{h}h-{stream}-fc"
        rows = map(json.loads, get(root + ".index").splitlines())
        spans = [(r["_offset"], r["_offset"] + r["_length"]) for r in rows if r["param"] in ("2t", "10u", "10v", "tp")]
        url = root + ".grib2"
    else:
        url = gefs.url(init, h) if name == "gefs" else noaa_s3._urls(name, init, h)[-1]
        spans = noaa_ranges(get(url + ".idx").decode(), h)
    if not spans or len(spans) > 4:
        raise ValueError(f"unexpected fields at {url}: {spans}")
    return ranges(url, spans)


def ranges(url, spans):
    merged = []
    for a, b in sorted(spans):
        if merged and merged[-1][1] == a:
            a = merged.pop()[0]
        merged.append((a, b))
    return b"".join(get(url, span) for span in merged)


def cfs_fields(init, stem, h):
    url = cfs.url(init, stem)
    rows = get(url + ".idx").decode().splitlines()
    # U/V are interleaved in batches of varying length.
    offsets = [int(row.split(":")[1]) for row in rows]
    spans = [(offsets[i], offsets[i + 1]) for i, row in enumerate(rows) if int(row.split(":")[5].split()[0]) <= h]
    if len(spans) != (2 if stem == "wnd10m" else 1) * (h // 6):
        raise ValueError(f"unexpected CFS index at {url}")
    return ranges(url, spans)


def files(name, init, hours):
    folder = CACHE / name / f"{init:%Y%m%d%H}"
    if name == "cfsv2":
        for stem in ("tmp2m", "wnd10m"):
            yield folder / f"{stem}-to-{max(hours)}.grib2", cfs_fields, (init, stem, max(hours))
    else:
        for h in sorted(hours):
            yield folder / f"{h}.grib2", surface, (name, init, h)


def download(cycles, workers=12):
    jobs = [job for key, hours in cycles.items() for job in files(*key, hours) if not job[0].exists()]

    def fetch(job):
        path, reader, args = job
        try:
            save(path, reader(*args))
        except OSError as error:
            if isinstance(error, requests.HTTPError) and error.response.status_code == 404:
                print(f"Archive gap: {path}", flush=True)
            else:
                print(path, error, flush=True)
                return job

    print(f"Fetching {len(jobs)} surface files", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        retry = []
        for i, failed in enumerate(pool.map(fetch, jobs), 1):
            if failed:
                retry.append(failed)
            if i % 100 == 0:
                print(i, flush=True)
    for path, reader, args in retry:
        save(path, reader(*args))
