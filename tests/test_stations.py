from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from weatherpre.stations.archives import required, window_plan
from weatherpre.stations.fields import match, precip
from weatherpre.stations.observations import coalesce, complete_rain_weeks, quality
from weatherpre.stations.plots import LABELS, STYLES, panel, plot
from weatherpre.stations.scores import aggregate, common, score, windows


def test_plan_uses_full_windows_and_sufficient_origin_history():
    cutoff = pd.Timestamp("2027-01-02 06")
    plan = list(window_plan(cutoff))
    assert {t.hour for t, *rest in plan} == {0, 6, 12, 18}
    for scale, length, count in [("D", 1, 15), ("W", 7, 6)]:
        subset = [row for row in plan if row[1] == scale]
        assert {row[2] for row in subset} == set(range(1, count + 1))
        for init, _, lead, start, end in subset:
            assert cutoff - pd.Timedelta(days=30) <= start < end <= cutoff
            assert end == init + pd.Timedelta(days=lead * length)
            assert start == end - pd.Timedelta(days=length)
    cycle = required([row for row in plan if row[1:3] == ("W", 6)])
    assert {name for name, init in cycle} == {"cfsv2"}
    assert all(hours == set(range(846, 1009, 6)) for hours in cycle.values())


def test_match_descending_latitude_and_wrapped_longitude():
    sites = pd.DataFrame(dict(LATITUDE=[30.5, 32], LONGITUDE=[-1, -1]))
    value = match(np.array([31, 30]), np.array([358, 360]), np.array([[1, 3], [4, 6]]), sites)
    np.testing.assert_allclose(value, [3.5, np.nan])


def test_qc_dedup_conflict_move_and_missing():
    now = pd.Timestamp("2026-12-30")
    frame = pd.DataFrame(
        dict(
            STATION=["CHI", "CHM", "A", "A", "B", "B"],
            DATE=now,
            LATITUDE=[20, 20, 21, 21, 25, 26],
            LONGITUDE=110,
            T=[10, 10, 5, 6, 0, 0],
            V=1,
            P=[-1, np.nan, 0, 0, 0, 0],
        )
    )
    sites, obs = quality(frame, now)
    merged = coalesce(sites, obs)
    assert list(merged.index.get_level_values(0)) == ["A", "CHM"]
    assert np.isnan(merged.loc[("A", now), "T"])
    assert np.isnan(merged.loc[("CHM", now), "P"])
    assert merged.loc[("A", now), "P"] == 0


def test_accumulated_and_bucket_precip_resets_and_gaps():
    amounts = {6: np.array([1, 2]), 12: np.array([4, 1]), 18: np.array([2, 0])}
    np.testing.assert_allclose(precip(amounts, 0, 12), [3, np.nan])
    np.testing.assert_array_equal(precip(amounts, 12, 18), [2, 0])
    with pytest.raises(ValueError):
        precip({12: amounts[12]}, 0, 12)
    assert np.isnan(aggregate(np.array([[1], [np.nan]]), "P")[0])


def test_slots_are_right_closed_and_rain_is_counted_once():
    init = pd.Timestamp("2026-12-01 06")
    times = pd.date_range(init, periods=29, freq="6h")
    sites = pd.DataFrame(index=["x"])
    obs = pd.DataFrame(
        dict(P=2.0, T=np.arange(29.0), V=3.0), index=pd.MultiIndex.from_product([sites.index, times], names=["STATION", "DATE"])
    )
    obs.loc[("x", times[1]), "T"] = np.nan
    climate = {t: {"P": np.array([0.5]), "T": np.array([i])} for i, t in enumerate(times)}
    plan = [(init, "D", 1, init, times[4]), (init, "W", 1, init, times[-1])]
    results = windows(plan, sites, obs, {}, climate)
    for scale, total in [("D", 2), ("W", 14)]:
        row = results[scale, 1, "P"].iloc[0]
        assert row.obs == row.climatology == total
    row = results["D", 1, "T"].iloc[0]
    assert row.obs == row.climatology == 3
    assert times[-1] in complete_rain_weeks(obs)
    obs.loc[("x", times[4]), "P"] = np.nan
    assert times[-1] not in complete_rain_weeks(obs)
    assert ("W", 1, "P") not in windows(plan, sites, obs, {}, climate)
    assert np.isnan(aggregate(np.array([[1], [np.nan], [2], [np.nan]]), "V")[0])


def test_common_pairs_exclude_gaps_and_separate_short_runs():
    frame = pd.DataFrame(
        dict(gfs=[1, 2, 3, 4], gefs=[1, 2, np.nan, 4], aigfs=[1, np.nan, np.nan, np.nan], climatology=1, aurora=[np.nan, np.nan, 2, np.nan])
    )
    groups = {key: (names, rows.index.tolist()) for key, names, rows in common(frame)}
    assert groups["main"] == (["climatology", "gfs", "gefs"], [0, 1, 3])
    assert groups["aigfs"] == (["climatology", "aigfs"], [0])
    assert groups["aurora"] == (["climatology", "gfs", "aurora"], [2])


def test_metrics():
    obs, pred = np.array([0, 0.1, 1, 0]), np.array([0, 0.2, 0, 0.1])
    result = score(obs, pred, 0.1)
    assert result["hits"] == result["misses"] == result["false_alarms"] == 1
    assert result["score"] == pytest.approx(1 / 3)
    assert np.isnan(score(obs, pred, 2)["score"])
    assert score(obs, pred)["score"] == pytest.approx(0.3)


def test_weekly_rain_extended_group_adds_stations_separately():
    frame = pd.DataFrame({"station": ["x", "x", "y"], "gfs": [0, 1, 1], "ifs-hres": [0, 1, np.nan], "climatology": 1})
    main, extended = common(frame, weekly_rain=True)
    assert main[0] == "main" and list(main[2].station) == ["x", "x"]
    assert extended[1] == ["climatology", "gfs"]
    assert list(extended[2].station) == ["x", "x", "y"]


def test_plot_preserves_gaps_and_model_endpoints():
    from matplotlib.figure import Figure

    data = pd.DataFrame(dict(model=["gefs", "gefs", "gfs"], lead=[1, 3, 1], score=[1, 3, 2]))
    lines = panel(Figure().subplots(), data, "W", "T", [1, 2, 3])
    np.testing.assert_allclose(lines["gefs"].get_ydata(), [1, np.nan, 3])
    np.testing.assert_allclose(lines["gfs"].get_ydata(), [2, np.nan, np.nan])


@pytest.mark.parametrize("scale", ["D", "W"])
def test_published_lines_and_counts_match_csv(scale, monkeypatch):
    from matplotlib.figure import Figure

    folder = Path(__file__).parents[1] / "results" / "stations"
    scores = pd.read_csv(folder / "scores.csv")
    samples = pd.read_csv(folder / "samples.csv")
    keys = ["scale", "variable", "lead", "group"]
    pairs = samples.stations.str.split().str.len().groupby([samples[k] for k in keys]).sum()
    np.testing.assert_array_equal(scores.pairs, pairs.reindex(pd.MultiIndex.from_frame(scores[keys])))
    scores = scores[(scores.scale == scale) & scores.group.isin(["main", "aurora"])]
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *args, **kwargs: figures.append(fig))
    plot(folder, scale)
    plotted = {}
    for axis in figures[0].axes:
        var = next(k for k, v in LABELS.items() if v == axis.get_ylabel())
        group = "aurora" if any(line.get_label() == "Aurora" for line in axis.lines) else "main"
        for line in axis.lines:
            name = next(k for k, v in STYLES.items() if v[0] == line.get_label())
            for lead, value in zip(line.get_xdata(), line.get_ydata()):
                if np.isfinite(value):
                    plotted[var, group, name, lead] = value
    expected = scores.set_index(["variable", "group", "model", "lead"]).score.dropna().to_dict()
    assert plotted == expected
