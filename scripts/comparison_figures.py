"""Rebuild the two published October cases and the averages from the full-grid scores.

Run from the repository root after installing WeatherPre.
    python scripts/comparison_figures.py          # offline score plots
    python scripts/comparison_figures.py --maps   # also fetch the fields for the two maps
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, rc_context
from matplotlib.ticker import MaxNLocator

from weatherpre import forecast, maps, s2s

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "results/examples"
IMAGES = ROOT / "docs/img"
FOCUS = "canglong-r5.1"
WEEKLY = [FOCUS, "ifs-ext", "gefs", "cfsv2", "persistence", "climatology"]
DAILY = [FOCUS, "graphcast", "pangu", "fuxi", "ifs-hres", "ifs-ens", "gefs"]
WEEK_FILE = "s2s_2020-10_scores_per_init.csv"
DAY_FILE = "2020-10_12_daily_scores_per_init.csv"
HEIGHT_MODELS = ("graphcast", "pangu", "gefs", "ifs-hres")
TEMPERATURE_MODELS = (FOCUS, "ifs-ext", "persistence", "gefs", "cfsv2")
DAILY_MEAN_TITLE = "Mean · 5 Oct – 14 Dec 2020"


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
        (w, WEEKLY, 9, "week", [18, 18, 15, 18, 18, 18]),
        (d, DAILY, 11, "lead_h", [75, 50, 40, 75, 50, 75, 75]),
    ]:
        counts = frame.groupby(["init", "model"]).rmse.count().unstack()
        if (
            len(counts) != starts
            or set(counts.columns) != set(models)
            or not counts[models].eq(sizes, axis="columns").all().all()
            or frame.duplicated(["init", "model", "variable", lead]).any()
            or not frame.loc[frame.model != "climatology", "acc"].between(-1, 1).all()
        ):
            raise ValueError(f"Incomplete, duplicate or invalid scores for {lead}")
    return w, d


INK = "#172D46"
MUTED = "#50677F"
GRID = "#DFE7EF"
COLORS = {
    "graphcast": "#2365DC", "pangu": "#DB680F", "fuxi": "#008978",
    "canglong-r5.1": "#A63785", "ifs-hres": "#D63D4F", "ifs-ens": "#6143C5",
    "ifs-ext": "#2365DC", "gefs": "#147C9E", "cfsv2": "#DB680F",
    "persistence": "#47566C", "climatology": "#939FB1",
}
STYLE = {"font.family": "DejaVu Sans", "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED}


def heading(fig, date):
    fig.text(.5, 1 - .27 / fig.get_figheight(), date, ha="center", va="center", fontsize=20, weight="bold")


@rc_context(STYLE)
def plot_scores(scores, path, date):
    weekly = "week" in scores
    variables = ("t2m", "z500", "tp") if weekly else ("t2m", "t850", "tp", "z500", "msl")
    models = WEEKLY if weekly else DAILY
    scores = scores.assign(lead=scores.week if weekly else scores.lead_h / 24)
    ticks = range(1, 7) if weekly else (1, 5, 10, 15)
    fig, axes = plt.subplots(2, len(variables), figsize=(15, 7.5), sharex=True)
    fig.subplots_adjust(left=.046, right=.98, top=.747, bottom=.115, wspace=.28, hspace=.32)
    heading(fig, date)
    handles = {}
    for col, var in enumerate(variables):
        data = scores.loc[scores.variable == var]
        for row, metric in enumerate(("rmse", "acc")):
            ax = axes[row, col]
            values = data.pivot(index="lead", columns="model", values=metric)
            for model in models:
                if model not in values or values[model].isna().all():
                    continue
                end = values.index.get_loc(values[model].last_valid_index())
                line, = ax.plot(
                    values.index, values[model], color=COLORS[model], lw=2,
                    ls=maps._dash(model), solid_capstyle="round", dash_capstyle="round",
                    marker="o", markersize=5, markeredgecolor="white", markeredgewidth=.8,
                    markevery=None if weekly else [end],
                )
                handles[model] = line
            ax.set_xticks(ticks)
            ax.set_xlim(.85 if weekly else .65, ticks[-1] + (.15 if weekly else .35))
            ax.tick_params(length=0, labelsize=11, pad=6)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, lw=.85)
            if metric == "rmse":
                ax.set_ylim(0, values.max().max() * 1.09)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.set_title(maps.LONG[var], color=INK, fontsize=13, weight="bold", pad=27)
                label = f"RMSE ({maps.RMSE_UNIT[var]})"
            else:
                ax.set_ylim(-.36 if weekly else 0, 1.04)
                ax.set_yticks([-.25, 0, .25, .5, .75, 1] if weekly else np.arange(0, 1.1, .2))
                if weekly:
                    ax.axhline(0, color="#A4B6C8", lw=1, zorder=1)
                label = "ACC"
            ax.text(.5, 1.04, label, transform=ax.transAxes, color=MUTED, ha="center", va="bottom", fontsize=11)
    fig.legend([handles[m] for m in models], [maps.LABELS[m] for m in models],
               loc="center", bbox_to_anchor=(.5, .9), ncol=len(models), frameon=False,
               fontsize=11.5, handlelength=2.4, columnspacing=1.55, handletextpad=.6)
    fig.supxlabel("Forecast week" if weekly else "Forecast day", y=.022, color=MUTED, fontsize=12)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw(weekly, daily, images=IMAGES):
    # Keep the published dates fixed when correcting the verification grid.
    start = "2020-10-12"
    for date, filename in [(start, "s2s_2020-10_scores.png"), ("2020-10-08", "s2s_2020-10_best_weekly.png")]:
        plot_scores(weekly[weekly.init == date], images / filename, date)
    plot_scores(daily[daily.init == start], images / "quickstart_scores.png", start)
    plot_scores(aggregate(weekly, "week", WEEKLY), images / "s2s_2020-10_mean_scores.png", "Mean · October 2020")
    plot_scores(aggregate(daily, "lead_h", DAILY), images / "daily_2020-10_12_scores.png", DAILY_MEAN_TITLE)
    return start


@rc_context(STYLE)
def plot_fields(fields, variable, date, label, path):
    cols = len(fields) // 2
    fig, rects, (_, height) = maps._layout(
        2, cols, panel_w=14 / cols, head=.62, title=.45, gap_w=.28, gap_h=.24, foot=.85,
    )
    heading(fig, date)
    if variable == "z500":
        palette = ["#302764", "#325FAA", "#3B95BF", "#73C4CB", "#C6E7DC",
                   "#FFF2C2", "#FFCE81", "#F89659", "#D75446", "#9D2846"]
    else:
        palette = ["#183D83", "#2C79BE", "#78B9DF", "#C5E3F1", "#F9FAF7",
                   "#FCE0BD", "#F7A569", "#D9553D", "#94243F"]
    cmap, norm = maps._norm(variable, maps._cmap(palette, variable))
    for (name, field), rect in zip(fields.items(), rects, strict=True):
        _, im = maps._map(fig, rect, maps._wrap(field), variable, cmap, norm)
        x, y, w, h = rect
        fig.text(x + w / 2, y + h + .1 / height, maps.LABELS[name],
                 ha="center", va="bottom", weight="bold", fontsize=14)
    cb = maps._cbar(fig, (.2, .52 / height, .6, .15 / height), im, variable)
    cb.ax.tick_params(labelsize=11, length=0, pad=5)
    cb.outline.set_visible(False)
    cb.set_label(label, fontsize=12, color=MUTED, labelpad=6)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def height_map(datasets, images=IMAGES):
    fields = {name: datasets[name].z500.sel(lead=120) for name in HEIGHT_MODELS}
    date = np.datetime_as_string(datasets["graphcast"].init_time.values, unit="D")
    plot_fields(fields, "z500", date, "Day 5 · 500 hPa geopotential height (dam)",
                images / "quickstart_z500_maps.png")


def temperature_map(datasets, images=IMAGES):
    start = datasets["ifs-ext"].valid_start.sel(week=3).values
    fields = {"era5": s2s.era5_anomaly(start, "t2m")}
    for name in TEMPERATURE_MODELS:
        fields[name] = s2s.anomaly(datasets[name][["t2m"]].sel(week=[3])).t2m.sel(week=3)
    date = np.datetime_as_string(datasets["ifs-ext"].init_time.values, unit="D")
    plot_fields(fields, "t2m_anom", date, "Week 3 · 2 m temperature anomaly (K)",
                images / "s2s_2020-10-01_week3_t2m.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", action="store_true", help="Fetch and plot the README forecast maps")
    args = parser.parse_args()
    draw(*load_scores())
    if args.maps:
        height_map({m: forecast(m, "z500", [120], init="2020-10-03") for m in HEIGHT_MODELS})
        temperature_map({m: forecast(m, "t2m", "w3", init="2020-10-01") for m in TEMPERATURE_MODELS})
