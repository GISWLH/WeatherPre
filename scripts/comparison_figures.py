"""Rebuild the shared case, the weekly-only best case and the averages from the published scores.

Run from the repository root after installing WeatherPre.
    python scripts/comparison_figures.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context

from weatherpre import maps

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "results/examples"
IMAGES = ROOT / "docs/img"
FOCUS = "canglong-r5.1"
WEEKLY = [FOCUS, "fuxi-s2s", "ifs-ext", "gefs", "cfsv2", "persistence", "climatology"]
DAILY = [FOCUS, "graphcast", "pangu", "fuxi", "ifs-hres", "ifs-ens", "gefs"]
WEEK_FILE = "s2s_2020-10_scores_per_init.csv"
DAY_FILE = "2020-10_12_daily_scores_per_init.csv"


def mean_rank(scores, lead):
    """Give each variable and lead one vote among forecast models available at that lead."""
    models = scores.loc[~scores.model.isin(maps.BASELINE)]
    errors = models.pivot(index=["init", "variable", lead], columns="model", values="rmse")
    ranks = errors.rank(axis=1, method="average")[FOCUS]
    if ranks.isna().any():
        raise ValueError("R5.1 is missing a score")
    return ranks.groupby("init").mean()


def select_start(weekly, daily):
    ranks = pd.DataFrame({"weekly": mean_rank(weekly, "week"), "daily": mean_rank(daily, "lead_h")})
    common = ranks.dropna().sort_values(["weekly", "daily"], kind="stable")
    if common.empty:
        raise ValueError("No common forecast date")
    return common.index[0], ranks


def aggregate(scores, lead, models):
    # Match Comparison.summary for weekly scores and the historical daily table for daily scores.
    if lead == "week":
        scores = scores.assign(rmse=scores.rmse**2)
    g = scores.groupby(["model", "variable", lead])[["rmse", "acc"]].mean().reset_index()
    if lead == "week":
        g["rmse"] = np.sqrt(g.rmse)
    return (
        g.assign(order=g.model.map(models.index)).sort_values(["order", "variable", lead]).drop(columns="order")
    )


def load_scores(folder=SCORES):
    w = pd.read_csv(folder / WEEK_FILE)
    d = pd.read_csv(folder / DAY_FILE)
    w["init"] = w.init.str[:10]
    d["init"] = d.init.str[:10]
    # The last two planned Mondays fall outside the public FuXi weather archive.
    d = d[d.init <= "2020-12-14"]
    for frame, models, starts, lead, sizes in [
        (w, WEEKLY, 9, "week", [18, 18, 18, 15, 18, 18, 18]),
        (d, DAILY, 11, "lead_h", [75, 50, 40, 75, 50, 75, 75]),
    ]:
        counts = frame.groupby(["init", "model"]).rmse.count().unstack()
        if (
            len(counts) != starts
            or set(counts.columns) != set(models)
            or not counts[models].eq(sizes, axis="columns").all().all()
            or frame.duplicated(["init", "model", "variable", lead]).any()
        ):
            raise ValueError(f"Incomplete or duplicate scores for {lead}")
    return w, d


@rc_context({"font.family": "DejaVu Sans"})
def draw(weekly, daily, images=IMAGES):
    start, ranks = select_start(weekly, daily)
    date = pd.Timestamp(start)
    label = f"{date.day} {date:%B %Y}"
    print(ranks.round(3).to_string())
    print(f"Selected {start} across {len(ranks.dropna())} common starts")
    note = (
        "Weekly means vs ERA5 at 1.5°. R5.1 includes bias correction. Dashed lines show NWP models. "
        "Dotted references are excluded from ranks. GEFS ends at week 5."
    )
    best = ranks.weekly.idxmin()
    stamp = pd.Timestamp(best)
    maps.plot_daily(
        aggregate(weekly[weekly.init == best], "week", WEEKLY),
        images / "s2s_2020-10_best_weekly.png",
        variables=("t2m", "z500", "tp"),
        title=f"Weeks 1–6 from {stamp.day} {stamp:%B %Y}   |   R5.1’s best mean RMSE rank among all 9 starts",
        subtitle=note,
    )
    for case in (True, False):
        w = weekly[weekly.init == start] if case else weekly
        d = daily[daily.init == start] if case else daily
        wt = (
            f"Weeks 1–6 from {label}   |   R5.1’s best weekly RMSE rank among shared starts"
            if case
            else "Weeks 1–6   |   Mean scores for 9 starts in October 2020"
        )
        dt = (
            f"Days 1–15 from {label}   |   Selected by R5.1’s six-week RMSE rank"
            if case
            else "Days 1–15   |   Mean scores for 11 Mondays from 5 October to 14 December 2020"
        )
        maps.plot_daily(
            aggregate(w, "week", WEEKLY),
            images / ("s2s_2020-10_scores.png" if case else "s2s_2020-10_mean_scores.png"),
            variables=("t2m", "z500", "tp"),
            title=wt,
            subtitle=note,
        )
        maps.plot_daily(
            aggregate(d, "lead_h", DAILY),
            images / ("quickstart_scores.png" if case else "daily_2020-10_12_scores.png"),
            title=dt,
            subtitle="Daily means vs ERA5 at 1.5°. Dashed lines show NWP models. "
            "GraphCast, Pangu and IFS HRES end at day 10. Pangu has no precipitation forecast.",
        )
    return start


if __name__ == "__main__":
    draw(*load_scores())
