"""Daily means: averaging windows, lead 0, and refusal of cases that cannot be averaged (offline)."""
import numpy as np, pytest, xarray as xr
import weatherpre as wp
from weatherpre import api, daily

def _u(leads, model="gefs", backend="gefs"):
    la, lo = np.arange(-90, 90.1, 1.5), np.arange(0, 360, 1.5); L = np.array(leads)
    a = np.broadcast_to(L[:, None, None].astype("f4"), (len(L), 121, 240)).copy()
    u = xr.Dataset({"t2m": (("lead", "latitude", "longitude"), a, {"units": "K"})}, dict(lead=L, latitude=la, longitude=lo))
    return u.assign_coords(init_time=np.datetime64("2020-10-03", "ns"), valid_time=("lead", np.datetime64("2020-10-03", "ns") + L * np.timedelta64(1, "h"))).assign_attrs(model=model, backend=backend, source="x")

def test_windows():
    d = daily.from_leads(_u(range(0, 48, 6)), [1, 2])
    assert list(d.lead.values) == [24, 48] and d.attrs["mean"] == "daily"
    np.testing.assert_allclose(d.t2m[:, 0, 0], [9, 33])                     # mean of 0,6,12,18 and 24..42
    assert str(d.valid_time.values[1])[:13] == "2020-10-04T00"

def test_incomplete_days():
    with pytest.warns(UserWarning, match="incomplete"): d = daily.from_leads(_u(range(0, 42, 6)), [1, 2])
    assert list(d.lead.values) == [24]
    with pytest.raises(ValueError, match="6-hourly"): daily.from_leads(_u(range(0, 48, 12)), [1, 2])

def test_initial_state_only_for_era5_started_runs(monkeypatch):
    monkeypatch.setattr(daily, "_era5", lambda t, vs: _u([0])[vs].drop_vars(["valid_time", "init_time"]).rename(lead="time") * 0 + 100)
    monkeypatch.setattr(api, "forecast", lambda m, *a, **k: _u(range(6, 24, 6), m, "wb2"))
    np.testing.assert_allclose(daily.forecast("graphcast", ["t2m"], [1], "2020-10-03", verbose=False).t2m, (100 + 6 + 12 + 18) / 4)
    with pytest.raises(api.BackendUnavailable, match="initial state"): daily.forecast("ifs-hres", ["t2m"], [1], "2020-10-03", verbose=False)

def test_compare_arguments():
    for kw in (dict(lead="6w"), dict(lead="12h")):
        with pytest.raises(ValueError, match="daily"): wp.compare(["gefs"], "t2m", init="2020-10-03", mean="daily", **kw)
    with pytest.raises(api.BackendUnavailable): wp.compare(["gefs"], "t2m", "7d", init="2020-10-03T12", mean="daily", verbose=False)

def test_r51_dataset():
    pytest.importorskip("torch")
    from weatherpre.canglong import CanglongR51
    f = ["t2m", "tp", "olr", "z500"]; a = np.full((3, 4, 120, 240), 9.80665 * 5500, "f4"); d = CanglongR51.daily_dataset(a, "2020-10-03", f, 200)
    assert d.z500.shape == (3, 121, 240) and list(d.lead.values) == [24, 48, 72] and "tp" not in d
    np.testing.assert_allclose(d.z500, 5500, rtol=1e-6)

def test_hosted_daily_file(monkeypatch, tmp_path):
    """Lead stays in hours after the netCDF round trip, and unpublished starts give a clear error."""
    import json
    from weatherpre.adapters import canglong_hf
    f = tmp_path / "x.nc"; daily.from_leads(_u(range(0, 72, 6), "canglong-r5.1", "canglong-hf"), [1, 2, 3]).to_netcdf(f)
    monkeypatch.setattr(canglong_hf, "_get", lambda repo, name: json.dumps({"starts": [], "daily": ["2020-10-03"]}).encode() if name == "index.json" else f.read_bytes())
    u = daily.forecast("canglong-r5.1", ["t2m"], [1, 2], "2020-10-03", cache=tmp_path, verbose=False)
    assert list(u.lead.values) == [24, 48] and u.attrs["mean"] == "daily"
    with pytest.raises(api.BackendUnavailable, match="2020-10-03"): daily.forecast("canglong-r5.1", ["t2m"], [1], "2020-10-04", cache=tmp_path, verbose=False)
