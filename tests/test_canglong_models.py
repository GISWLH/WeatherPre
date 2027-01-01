"""CAS-Canglong V6 / R5.1: hosted hindcasts (offline, faked) and the inference code (small checks that need no weights)."""
import datetime as dt, json
import numpy as np, pytest, xarray as xr
from weatherpre import api, catalog as C, leads as L
from weatherpre.adapters import canglong_hf as H

W6 = L.parse("6w")

def _nc(model, init, path):
    from weatherpre.s2s import _finish
    lat, lon = np.linspace(90, -90, 121), np.arange(240) * 1.5
    d = {v: xr.DataArray(np.full((6, 121, 240), k, "f4"), dims=("week", "latitude", "longitude"), coords=dict(latitude=lat, longitude=lon))
         for v, k in (("t2m", 280.0), ("z500", 5500.0), ("tp", 3.0))}
    _finish(d, init, range(1, 7), model, "canglong-hf", "test").to_netcdf(path)

@pytest.fixture
def hub(monkeypatch, tmp_path):
    calls = []
    def get(repo, name):
        calls.append(name)
        if name == "index.json": return json.dumps({"starts": ["2020-10-01", "2020-10-05"]}).encode()
        f = tmp_path / "src.nc"; _nc({v: k for k, v in H.REPOS.items()}[repo], dt.datetime.fromisoformat(name[:10]), f); return f.read_bytes()
    monkeypatch.setattr(H, "_get", get); return calls

@pytest.mark.parametrize("model", ["canglong-v6", "canglong-r5.1"])
def test_hosted_hindcast(model, hub, tmp_path):
    assert C.get(model).hosted and api.resolve(model, "2020-10-01", W6)[0] == "canglong-hf"
    u = api.forecast(model, "t2m,tp", "week2-4", init="2020-10-05", cache=tmp_path / "c", verbose=False)
    assert list(u.week.values) == [2, 3, 4] and set(u.data_vars) == {"t2m", "tp"} and u.attrs["model"] == model
    api.forecast(model, "t2m", "6w", init="2020-10-05", cache=tmp_path / "c", verbose=False)
    assert hub.count("2020-10-05.nc") == 1                                      # second call reads the cache

def test_unpublished_start_points_to_the_model_code(hub, tmp_path):
    for init in ("2021-01-04", "latest", "2020-10-01T12"):
        with pytest.raises(api.BackendUnavailable, match="CanglongV6"):
            api.forecast("canglong-v6", "t2m", "6w", init=init, cache=tmp_path, verbose=False)

def test_aliases_do_not_shadow_the_live_model():
    assert C.canonical("cas-canglong") == "canglong" and C.canonical("canglong-r51") == "canglong-r5.1"

def test_superres_grid_conserves_cell_means():
    pytest.importorskip("torch")
    from weatherpre.canglong.r51 import superres as S
    c = np.random.default_rng(0).gamma(1.0, 3.0, (120, 240)).astype("f4")
    assert np.allclose(np.bincount(S.CELL.ravel(), weights=S.W.ravel()), 1)
    y = S.conserve(S.up(c), c, "tp")
    assert y.shape == (720, 1440) and y.min() >= 0 and np.abs(S.down(y) - c).max() < 1e-4

def test_member_choice_is_balanced():
    pytest.importorskip("torch")
    from weatherpre.canglong.r51.choose import pick
    x = np.random.default_rng(1).normal(size=(40, 30)); D = np.abs(x[:, None] - x[None]).mean(-1); g = np.repeat(np.arange(4), 10)
    s, _ = pick(D, g, 2)
    assert len(set(s)) == 8 and (np.bincount(g[s]) == 2).all()

def test_calendar_and_networks():
    torch = pytest.importorskip("torch")
    from weatherpre.canglong.v6.model import SURFACE, UPPER, week_index
    from weatherpre.canglong.r51.core import NAMES, day
    from weatherpre.canglong.r51.net import DayNet
    assert len(SURFACE) == 26 and len(UPPER) == 10 and len(NAMES) == 41 and day("1979-01-02") == 1
    assert week_index(dt.date(2020, 10, 8), 1) == 40 and week_index(dt.date(2020, 12, 31), 1) == 0      # turns over with the year
    n = DayNet(C=41, extra=47, d0=16, d1=16, d2=64, n1=1, n2=1, nz=4, drop=0., path=0.).eval()
    with torch.no_grad(): y = n(torch.zeros(1, 2 * 41 + 47, 120, 240), torch.zeros(1, 4), torch.zeros(1, 4))
    assert y.shape == (1, 41, 120, 240)

@pytest.mark.network
def test_published_hindcasts():
    for m in H.REPOS:
        u = api.forecast(m, "t2m,z500,tp", "6w", init="2020-10-01", verbose=False)
        assert u.sizes == {"week": 6, "latitude": 121, "longitude": 240} and 270 < float(u.t2m.mean()) < 295

def test_unlisted_model_runs_by_name_only():
    assert "canglong-v6" in C.MODELS and "canglong-v6" not in set(C.table().model)
    assert "canglong-v6" not in {m.name for m in C.for_scale(C.S2S)} and "canglong-r5.1" in {m.name for m in C.for_scale(C.S2S)}
