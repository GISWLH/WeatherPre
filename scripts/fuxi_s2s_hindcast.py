"""FuXi-S2S hindcasts for the S2S comparison in the README: official ONNX model, 42 days, any number of members, weekly means, scores.

    pip install -e . onnxruntime-gpu
    python scripts/fuxi_s2s_hindcast.py --out out --members 51 2020-10-12

The model (2 GB) comes from https://zenodo.org/records/15718402 (CC BY-NC-ND 4.0).
The sea-surface temperature mask comes from github.com/tpys/FuXi-S2S.
Sampling depends on the seed, session order and GPU. Scores will vary across runs.
For a 00 UTC start on day T the inputs are the ERA5 daily means of days T-2 and T-1, and lead day 1 is day T."""

import argparse, datetime as dt, hashlib, shutil, tarfile, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
from weatherpre import registry as R, s2s
from weatherpre.common import gcs_open

URL = "https://zenodo.org/records/15718402/files/model-1.0.tar?download=1"
MASK = "https://raw.githubusercontent.com/tpys/FuXi-S2S/HEAD/data/mask.nc"
LV = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
SF = dict(
    t2m="2m_temperature",
    d2m="2m_dewpoint_temperature",
    sst="sea_surface_temperature",
    ttr="top_net_thermal_radiation",
    u10="10m_u_component_of_wind",
    v10="10m_v_component_of_wind",
    u100="100m_u_component_of_wind",
    v100="100m_v_component_of_wind",
    msl="mean_sea_level_pressure",
    tcwv="total_column_water_vapour",
    tp="total_precipitation",
)
UP = dict(
    z="geopotential", t="temperature", u="u_component_of_wind", v="v_component_of_wind", q="specific_humidity"
)
CH = [f"{k}{l}" for k in UP for l in LV] + list(SF)
OUT = ["t2m", "z500", "t850", "msl", "tp"]
IX = [CH.index(c) for c in OUT]
UNITS = ["K", "m", "K", "hPa", "mm/day"]
SCALE = np.array([1, 1 / 9.80665, 1, 0.01, 24])[:, None, None]  # tp is mm per hour in the model
LOCK = threading.Lock()
WORK = Path("data/fuxi_s2s_work")
HASHES = {
    "fuxi_s2s": "628d86076810d3d5c53a7a27f10e67b08051e2d2e5c9224a2df96cba8ecd8ea8",
    "fuxi_s2s.onnx": "bcc3419ef698cb894b17fae2c5e40ded05d87ed8d4ba9f6342c9f0afff3c70f5",
    "mask.nc": "252acc576bf32c47af244191c1a77cb7c750adfaaeeeaf1dfb70f0ecc07682ab",
}


def verify(path, name):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != HASHES[name]:
            raise ValueError(f"Unexpected SHA-256 for {name}")


def fetch_inputs():
    models = {"fuxi_s2s.onnx", "fuxi_s2s"}
    if any(not (WORK / name).is_file() for name in models):
        archive = WORK / "model.tar"
        urllib.request.urlretrieve(URL, archive)
        with tarfile.open(archive) as tf:
            for member in tf:
                name = Path(member.name).name
                if not member.isfile() or name not in models:
                    continue
                tmp = WORK / (name + ".part")
                with tf.extractfile(member) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                verify(tmp, name)
                tmp.replace(WORK / name)
        archive.unlink()
    if not (WORK / "mask.nc").is_file():
        tmp = WORK / "mask.part"
        urllib.request.urlretrieve(MASK, tmp)
        verify(tmp, "mask.nc")
        tmp.replace(WORK / "mask.nc")
    for name in HASHES:
        verify(WORK / name, name)


def pick(z, t):
    with LOCK:
        return z.sel(time=t)  # the time index is not thread-safe on first use


def cell(a):
    """Area-weight 0.25° fields onto 1.5° cells, ignoring NaN values over land for SST."""
    la = np.cos(np.deg2rad(90 - 0.25 * np.arange(721))) + 1e-6
    x = np.concatenate([a[:, -3:], a, a[:, :3]], 1)
    ok = np.isfinite(x)
    x = np.where(ok, x, 0)
    wx = np.r_[0.5, np.ones(5), 0.5]

    def red(y):
        y = sum(wx[j] * y[:, j : j + 1440 : 6] for j in range(7))
        y = np.pad(y * la[:, None], ((3, 3), (0, 0)))
        return sum(wx[j] * y[j : j + 721 : 6] for j in range(7))

    weights = red(ok.astype("f8"))
    return np.divide(red(x), weights, out=np.full_like(weights, np.nan), where=weights > 0)


def surface(d, k):
    h = pd.date_range(d, periods=24, freq="h")
    f = lambda t: cell(pick(ar[SF[k]], t).values.astype("f8"))
    with ThreadPoolExecutor(6) as p:
        a = np.mean(list(p.map(f, h)), 0)
    return np.clip(a * 1000, 0, 1000) if k == "tp" else a / 3600 if k == "ttr" else a


def dayfields(d):
    f = WORK / f"day_{d}.npy"
    if f.exists():
        return np.load(f)
    s = pick(wb, pd.date_range(d, periods=4, freq="6h"))
    up = [
        s[n]
        .sel(level=LV)
        .transpose("time", "level", "latitude", "longitude")
        .sortby("latitude", ascending=False)
        .load()
        .mean("time")
        .values
        for n in UP.values()
    ]
    with ThreadPoolExecutor(4) as p:
        sf = list(p.map(lambda k: surface(d, k), SF))
    a = np.concatenate(up + [np.stack(sf)]).astype("f4")
    assert a.shape == (76, 121, 240)
    np.save(f, a)
    return a


def session(path, seed):
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    ort.set_seed(seed)
    o = ort.SessionOptions()
    o.enable_cpu_mem_arena = False
    s = ort.InferenceSession(str(path), sess_options=o, providers=["CUDAExecutionProvider"])
    if "CUDAExecutionProvider" not in s.get_providers():
        raise SystemExit("onnxruntime cannot use the GPU (CUDA version?)")
    return s


def member(s, x):
    w = np.zeros((6, 5, 121, 240))
    cur = x[None].copy()
    for k in range(42):
        (cur,) = s.run(None, {"input": cur, "step": np.array([k], "f4")})
        w[k // 7] += cur[0, -1][IX] / 7
    return w


def main():
    global wb, ar
    p = argparse.ArgumentParser()
    p.add_argument("init", nargs="+")
    p.add_argument("--members", type=int, default=51)
    p.add_argument("--out", default="out")
    p.add_argument("--seed", type=int, default=20201012)
    a = p.parse_args()
    if a.members < 1:
        p.error("--members must be positive")
    for start in a.init:
        dt.date.fromisoformat(start)
    WORK.mkdir(exist_ok=True, parents=True)
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    fetch_inputs()
    wb = gcs_open(R.WB2_TRUTH)
    ar = xr.open_zarr(
        "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
        chunks=None,
        storage_options=dict(token="anon"),
    )
    sea = xr.open_dataarray(WORK / "mask.nc").values.squeeze().astype(bool)
    k = CH.index("sst")
    s = session(WORK / "fuxi_s2s.onnx", a.seed)
    co = dict(latitude=90 - 1.5 * np.arange(121), longitude=1.5 * np.arange(240))
    for i in a.init:
        T = np.datetime64(i)
        x = np.stack([dayfields(str(T - 2)), dayfields(str(T - 1))])
        x[:, k] = np.where(sea, x[:, k], np.nan)
        m = sum(member(s, x) for _ in range(a.members)) / a.members * SCALE
        if not np.isfinite(m).all():
            raise ValueError(f"Non-finite forecast for {i}")
        m[:, 4] = np.clip(m[:, 4], 0, None)
        d = {
            v: xr.DataArray(
                m[:, j].astype("f4"),
                dims=("week", "latitude", "longitude"),
                coords=co,
                attrs=dict(units=UNITS[j]),
            )
            for j, v in enumerate(OUT)
        }
        u = s2s._finish(
            d,
            dt.datetime.fromisoformat(i),
            list(range(1, 7)),
            "fuxi-s2s",
            "onnx",
            f"FuXi-S2S, mean of {a.members} members",
        )
        u.to_netcdf(out / f"fuxi-s2s_{i}.nc")
        r = s2s.score(u, ["t2m", "z500", "tp"])
        r.insert(0, "members", a.members)
        r.insert(0, "init", i)
        r.to_csv(out / f"scores_{i}.csv", index=False)
        print(r.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
