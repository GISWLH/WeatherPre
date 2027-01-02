"""Render only the scores read back from the distributed CSV."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STYLES = {
    "gfs": ("GFS", "#2873b5", "o"),
    "aigfs": ("AIGFS", "#cc5529", "s"),
    "gefs": ("GEFS", "#158575", "^"),
    "ifs-hres": ("IFS HRES", "#864ea1", "D"),
    "aifs-single": ("AIFS Single", "#b13b70", "v"),
    "cfsv2": ("CFSv2", "#946515", "P"),
    "climatology": ("Climatology", "#566170", "X"),
    "aurora": ("Aurora", "#0099be", "h"),
}
LABELS = {"P": "Precipitation TS", "T": "2 m temperature MAE (°C)", "V": "10 m wind MAE (m/s)"}


def panel(ax, rows, scale, var, leads):
    lines = {}
    for name, (label, color, marker) in STYLES.items():
        scores = rows.loc[rows.model == name].set_index("lead").score
        if scores.empty:
            continue
        (line,) = ax.plot(leads, scores.reindex(leads), lw=1.65, marker=marker, ms=5, color=color, label=label, markerfacecolor="white")
        lines[name] = line
    ax.set_xticks(leads, [f"{scale}{i}" for i in leads])
    ax.set_xlim(leads[0] - 0.3, leads[-1] + 0.3)
    ax.set_ylabel(LABELS[var])
    if var == "P":
        ax.set_ylim(-0.035, 1.035)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="y", color="#dbe2e9", lw=0.7)
    ax.set_axisbelow(True)
    return lines


def plot(folder, scale, continent=None):
    scores = pd.read_csv(folder / "scores.csv")
    coverage = pd.read_csv(folder / "coverage.csv", parse_dates=["valid_start", "valid_end"])
    scores = scores[scores.scale == scale]
    coverage = coverage[(coverage.scale == scale) & coverage.group.isin(["main", "aurora"])]
    if continent:
        scores = scores[scores.continent == continent]
        coverage = coverage[coverage.continent == continent]
    if coverage.empty:
        return
    first, last = coverage.valid_start.min(), coverage.valid_end.max()
    fig = plt.figure(figsize=(12, 10))
    grid = fig.add_gridspec(3, 4, top=0.87, left=0.085, right=0.98, bottom=0.05, hspace=0.32, wspace=0.65)
    title = f"{continent} · " if continent else ""
    fig.suptitle(f"{title}{first:%Y-%m-%d %H} – {last:%Y-%m-%d %H} UTC", y=0.985, fontsize=14)
    lines = {}
    for i, var in enumerate(LABELS):
        rows = scores[scores.variable == var]
        separate = rows[rows.group == "aurora"]
        ax = fig.add_subplot(grid[i, :3] if not separate.empty else grid[i, :])
        leads = np.arange(1, 16 if scale == "D" else 7)
        lines.update(panel(ax, rows[rows.group == "main"], scale, var, leads))
        if not separate.empty:
            sub = fig.add_subplot(grid[i, 3])
            lines.update(panel(sub, separate, scale, var, np.arange(1, 3)))
    fig.legend(
        handles=[lines[k] for k in STYLES if k in lines],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        frameon=False,
        ncol=4,
        fontsize=11,
    )
    prefix = continent.lower().replace(" ", "-") + "-" if continent else ""
    fig.savefig(folder / f"{prefix}{scale}.png", dpi=250)
    plt.close(fig)
