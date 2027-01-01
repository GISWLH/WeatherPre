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
    assert d.z500.shape == (3, 121, 240) and list(d.lead.values) == [24, 48, 72] and d.tp.attrs["units"] == "mm/day"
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

def test_rain_totals():
    """Accumulated rain -> 24 h totals; the last day needs the lead at its end."""
    u = _u(range(0, 54, 6)); u["tp"] = u.t2m * 0 + xr.DataArray(np.arange(9) ** 2.0, dims="lead", coords={"lead": u.lead})
    d = daily.from_leads(u, [1, 2]); np.testing.assert_allclose(d.tp[:, 0, 0], [16, 64 - 16]); assert d.tp.attrs["units"] == "mm/day"
    assert "tp" not in daily.from_leads(u.sel(lead=slice(0, 42)), [1, 2])

def test_gefs_rain_is_fetched_on_its_own(monkeypatch):
    """GEFS has no rain at lead 0; asking for it must not lose the first or the last day."""
    from weatherpre import api
    def fake(m, v, init, lead_hours, **k):
        u = _u(lead_hours)
        if list(v) == ["tp"]: assert 0 not in lead_hours; return (u.t2m * 0 + u.lead / 6.0).to_dataset(name="tp")
        assert "tp" not in v; return u
    monkeypatch.setattr(api, "forecast", fake); monkeypatch.setattr(api, "resolve", lambda *a: ("gefs", "gefs", None))
    d = daily.forecast("gefs", ["t2m", "tp"], range(1, 4), "2020-10-05", verbose=False)
    assert list(d.lead.values) == [24, 48, 72] and np.isfinite(d.t2m).all(); np.testing.assert_allclose(d.tp[:, 0, 0], 4)

def test_archive_rain_units(monkeypatch):
    """WeatherBench 2 keeps rain in metres, but FuXi in mm."""
    t = np.datetime64("2020-10-05", "ns"); td = (np.arange(1, 9) * 6).astype("timedelta64[h]").astype("timedelta64[ns]")
    a = lambda n, x: xr.Dataset({n: (("time", "prediction_timedelta", "longitude", "latitude"), np.full((1, 8, 4, 3), x))}, dict(time=[t], prediction_timedelta=td, longitude=range(4), latitude=range(3)))
    monkeypatch.setattr(daily, "gcs_open", lambda p: a("total_precipitation_24hr_from_6hr", 2.5) if "fuxi" in p else a("total_precipitation_24hr", 0.0025))
    for m in ("fuxi", "graphcast"): r = daily._wb2_rain(m, t, [1, 2, 3]); np.testing.assert_allclose(r, 2.5); assert list(r.lead.values) == [24, 48]

def test_plot_daily(tmp_path):
    import pandas as pd
    from weatherpre import maps
    d = np.arange(1, 16); m = {"canglong-r5.1": 1.0, "fuxi": 1.2, "pangu": 1.1}
    s = pd.concat([pd.DataFrame({"model": k, "variable": v, "lead_h": 24 * d, "rmse": a * d, "acc": 1 - a * d / 40}) for k, a in m.items() for v in ("t2m", "tp") if (k, v) != ("pangu", "tp")])
    s = s[(s.model != "pangu") | (s.lead_h <= 240)]; f = tmp_path / "x.png"; maps.plot_daily(s, str(f), title="t"); assert f.stat().st_size > 20000
    w = s[s.lead_h <= 144].assign(week=lambda d: d.lead_h // 24, acc=lambda d: d.acc - .9).drop(columns="lead_h"); g = tmp_path / "w.png"   # weekly table, negative ACC
    maps.plot_daily(w, str(g), title="t"); assert g.stat().st_size > 20000
