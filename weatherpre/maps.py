"""Publication-style global maps and score charts straight from the returned xarray Dataset.

Maps use a Robinson globe cut at 60°S with `robinson_lat_clip` (GISWLH/cartopy-robinson-lat-clip): the oval keeps
its curved sides instead of the rectangular side cuts `set_extent(lat_min=-60)` would give."""
from __future__ import annotations
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np, xarray as xr

MIN_LAT = -60.0                                   # southern cut of every map (Antarctica hidden)
INK, INK2, INK3 = "#1b1b1a", "#52514e", "#8a8984"  # text: primary / secondary / muted
RULE, LAND, OCEAN = "#d9d8d3", "#e9e8e4", "#ffffff"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "savefig.facecolor": "white",
                     "figure.facecolor": "white", "axes.titlesize": 9})

# one fixed colour per model across every figure (validated 8-slot categorical order); NWP drawn dashed
MODEL_COLORS = {"graphcast": "#2a78d6", "pangu": "#eb6834", "fuxi": "#1baf7a", "gencast": "#eda100",
                "neuralgcm": "#e87ba4", "aurora": "#008300", "ifs-ens": "#4a3aa7", "ifs-hres": "#e34948",
                "aifs-single": "#2a78d6", "aigfs": "#1baf7a", "gfs": "#4a3aa7", "gefs": "#7d5ba6",
                "ifs-ext": "#e34948", "cfsv2": "#4a3aa7", "persistence": "#8a8984", "climatology": "#b8b7b2",
                "fcn3": "#76b900", "aifs2": "#1f5fa8", "aurora-1.5": "#2f9e44", "atlas": "#5c940d", "ucast": "#c2255c",
                "fuxi-s2s": "#1baf7a", "dlesym": "#0b7285", "ace2": "#e67700", "weathernext2": "#eda100",
                "canglong": "#1b998b", "canglong-r5.1": "#111111"}
NWP = {"ifs-hres", "ifs-ens", "gfs", "gefs", "ifs-ext", "cfsv2"}
BASELINE = {"persistence", "climatology"}
LABELS = {"ifs-hres": "IFS HRES", "hres": "IFS HRES", "ifs-ens": "IFS ENS mean", "graphcast": "GraphCast", "pangu": "Pangu-Weather",
          "fuxi": "FuXi", "gencast": "GenCast mean", "neuralgcm": "NeuralGCM", "aurora": "Aurora",
          "aifs-single": "AIFS", "aigfs": "AIGFS", "gfs": "GFS", "era5": "ERA5", "gefs": "GEFS mean",
          "ifs-ext": "ECMWF ext. range", "fuxi-s2s": "FuXi-S2S", "cfsv2": "CFSv2", "persistence": "Persistence", "climatology": "Climatology",
          "canglong": "CAS-Canglong", "canglong-r5.1": "CAS-Canglong R5.1"}

def _cmap(colors, name):
    return mcolors.LinearSegmentedColormap.from_list(name, colors)

# per variable: unit conversion, discrete levels, colormap, contour overlay (step, highlighted level)
Z500 = _cmap(["#2c1e5c", "#3b4fa0", "#3f8fc0", "#8cc7d4", "#e8eed2", "#f6d58c", "#ef9a4d", "#d4513a", "#8e1c2e"], "z500")
T2M = _cmap(["#1d2f6f", "#3164a8", "#6fa3cf", "#c5dbe9", "#f2f1ee", "#f4cfae", "#e3895d", "#bd3f32", "#6e1426"], "t2m")
MSL = _cmap(["#27407a", "#5b86bb", "#a9c6df", "#eef0ef", "#eccba5", "#cf8a57", "#8f4423"], "msl")
TP = _cmap(["#e6f2ee", "#a8d8c8", "#5fb3b4", "#3a84b0", "#3a529c", "#4b2c86", "#7a1c6e"], "tp")
STYLE = {
    "z500": dict(label="500 hPa geopotential height [dam]", scale=0.1, levels=np.arange(492, 597, 4), cmap=Z500,
                 contour=8, highlight=588, extend="both"),
    "t850": dict(label="850 hPa temperature [°C]", offset=-273.15, levels=np.arange(-36, 33, 3), cmap=T2M,
                 contour=None, extend="both"),
    "t2m": dict(label="2 m temperature [°C]", offset=-273.15, levels=np.arange(-40, 41, 4), cmap=T2M,
                contour=None, extend="both"),
    "msl": dict(label="mean sea-level pressure [hPa]", levels=np.arange(976, 1045, 4), cmap=MSL,
                contour=8, highlight=None, extend="both"),
    "tp": dict(label="precipitation since init [mm]", levels=[2, 5, 10, 25, 50, 100, 200, 400], cmap=TP,
               contour=None, extend="max", under="white"),
}
RMSE_UNIT = {"z500": "m", "t850": "K", "t2m": "K", "msl": "hPa", "tp": "mm/day"}
ANOM = _cmap(["#1d2f6f", "#3164a8", "#6fa3cf", "#c5dbe9", "#f7f7f5", "#f4cfae", "#e3895d", "#bd3f32", "#6e1426"], "anom")
WETDRY = _cmap(["#8c510a", "#bf812d", "#dfc27d", "#f6e8c3", "#f7f7f5", "#c7eae5", "#80cdc1", "#35978f", "#01665e"], "wetdry")
STYLE.update({   # S2S: weekly-mean anomalies vs the ERA5 1990-2017 weekly climatology
    "z500_anom": dict(label="500 hPa height anomaly, weekly mean [dam]", scale=0.1, levels=np.arange(-12, 13, 2), cmap=ANOM, contour=None, extend="both"),
    "t850_anom": dict(label="850 hPa temperature anomaly, weekly mean [K]", levels=np.arange(-6, 6.1, 1), cmap=ANOM, contour=None, extend="both"),
    "t2m_anom": dict(label="2 m temperature anomaly, weekly mean [K]", levels=np.arange(-6, 6.1, 1), cmap=ANOM, contour=None, extend="both"),
    "msl_anom": dict(label="sea-level pressure anomaly, weekly mean [hPa]", levels=np.arange(-12, 13, 2), cmap=ANOM, contour=None, extend="both"),
    "tp_anom": dict(label="precipitation anomaly, weekly mean [mm/day]", levels=np.arange(-5, 5.1, 1), cmap=WETDRY, contour=None, extend="both"),
})

def _wrap(x):
    """lon 0..360 -> -180..180 (cartopy needs a monotonic, non-wrapping axis); south of the cut is dropped."""
    x = x.transpose(..., "latitude", "longitude")
    x = x.assign_coords(longitude=(((x.longitude + 180) % 360) - 180)).sortby("longitude").sortby("latitude")
    return x.sel(latitude=slice(MIN_LAT - 3, None))

def _field(da, var):
    st = STYLE[var]
    v = da * st.get("scale", 1) + st.get("offset", 0)
    from cartopy.util import add_cyclic_point
    data, lon = add_cyclic_point(v.values, coord=v.longitude.values)
    return lon, v.latitude.values, data

def _norm(var, cmap=None):
    st = STYLE[var]; cm = cmap or st["cmap"]; lv = st["levels"]
    n = len(lv) - 1 + (st["extend"] in ("both", "min")) + (st["extend"] in ("both", "max"))
    colors = cm(np.linspace(0, 1, n))
    cmap, norm = mcolors.from_levels_and_colors(lv, colors, extend=st["extend"])
    if st.get("under"): cmap.set_under(st["under"])
    return cmap, norm

def _aspect():
    import cartopy.crs as ccrs
    from robinson_lat_clip import equatorial_x_limits, projected_parallel_y
    p = ccrs.Robinson(); x0, x1 = equatorial_x_limits(p)
    return (x1 - x0) / (p.y_limits[1] - projected_parallel_y(MIN_LAT, p))

def _layout(rows, cols, panel_w=3.6, head=0.78, title=0.36, gap_w=0.16, gap_h=0.12, foot=0.0, side=0.0):
    """Explicit panel rectangles (inches) -> fig + list of axes rects in figure fractions."""
    ph = panel_w / _aspect()
    W = 0.3 + cols * panel_w + (cols - 1) * gap_w + 0.3 + side
    H = head + rows * (title + ph) + (rows - 1) * gap_h + foot + 0.15
    fig = plt.figure(figsize=(W, H))
    rects = []
    for r in range(rows):
        for c in range(cols):
            x = 0.3 + c * (panel_w + gap_w); y = H - head - (r + 1) * (title + ph) - r * gap_h
            rects.append((x / W, y / H, panel_w / W, ph / H))
    return fig, rects, (W, H)

def _map(fig, rect, da, var, cmap, norm):
    import cartopy.crs as ccrs, cartopy.feature as cfeature
    from robinson_lat_clip import clip_robinson_south_of
    ax = fig.add_axes(rect, projection=ccrs.Robinson()); ax.set_global()
    pc = ccrs.PlateCarree(); st = STYLE[var]
    lon, lat, z = _field(da, var)
    im = ax.contourf(lon, lat, z, levels=st["levels"], cmap=cmap, norm=norm, extend=st["extend"], transform=pc)
    if st.get("contour"):
        f = int(round(1.0 / abs(float(da.latitude[1] - da.latitude[0]))))      # isolines from a ~1 deg field: smooth on 0.25 deg
        if f > 1: lon, lat, z = _field(da.coarsen(latitude=f, longitude=f, boundary="trim").mean(), var)
        step = st["levels"][1] - st["levels"][0]
        lv = np.arange(st["levels"][0], st["levels"][-1] + step, st["contour"])
        ax.contour(lon, lat, z, levels=lv, colors="#1b1b1a", linewidths=0.35, alpha=0.45, transform=pc)
        if st.get("highlight"):
            ax.contour(lon, lat, z, levels=[st["highlight"]], colors="#1b1b1a", linewidths=1.0, transform=pc)
    ax.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.45, edgecolor="#2d2d2b", alpha=0.85)
    ax.gridlines(xlocs=range(-180, 181, 60), ylocs=range(-60, 91, 30), linewidth=0.3, color="white", alpha=0.55)
    clip_robinson_south_of(ax, min_lat=MIN_LAT, keep_full_ylim=False)
    ax.spines["geo"].set_edgecolor("#9a9994"); ax.spines["geo"].set_linewidth(0.6)
    return ax, im

def _panel_title(fig, rect, left, right="", color=None, size=9.5):
    x, y, w, h = rect; yy = y + h + 0.012
    if color:
        fig.patches.append(matplotlib.patches.Rectangle((x, yy + 0.002), 0.006, 0.022, transform=fig.transFigure,
                                                        color=color, figure=fig, clip_on=False))
        x += 0.011
    fig.text(x, yy, left, fontsize=size, fontweight="bold", color=INK, va="bottom")
    if right: fig.text(rect[0] + w, yy, right, fontsize=size - 1, color=INK2, va="bottom", ha="right")

def _header(fig, title, subtitle, H):
    fig.text(0.3 / fig.get_figwidth(), 1 - 0.22 / H, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.3 / fig.get_figwidth(), 1 - 0.5 / H, subtitle, fontsize=9, color=INK2, va="top")

def _cbar(fig, cax_rect, im, var, orientation="horizontal"):
    cax = fig.add_axes(cax_rect)
    cb = fig.colorbar(im, cax=cax, orientation=orientation, spacing="uniform", drawedges=False)
    cb.outline.set_linewidth(0.4); cb.outline.set_edgecolor("#9a9994")
    cax.tick_params(labelsize=8, length=2, width=0.4, color="#9a9994")
    st = STYLE[var]; lv = st["levels"]
    if var == "tp": cb.set_ticks(lv)
    else: cb.set_ticks(lv[:: max(1, len(lv) // 8)])
    cb.set_label(st["label"], fontsize=8.5, color=INK2, labelpad=4)
    return cb

def _name(m): return LABELS.get(m, m)
def _color(m, i=0):
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
    return MODEL_COLORS.get(m, pal[i % len(pal)])
def _dash(m): return (0, (1, 1.6)) if m in BASELINE else (0, (4, 2)) if m in NWP else "-"
def _valid(ds, h): return np.datetime_as_string(ds.valid_time.sel(lead=h).values, unit="h").replace("T", " ") + "Z"
def _init(ds):
    return np.datetime_as_string(np.datetime64(ds.init_time.values), unit="h").replace("T", " ") + "Z" if "init_time" in ds.coords else str(ds.attrs.get("init"))

def plot_maps(ds: xr.Dataset, variables=("z500", "t2m", "tp"), leads=None, out="maps.png", title=None, robust=True):
    """Rows = variables, columns = lead times, one model. Shared colour scale per row."""
    ds = _wrap(ds); variables = [v for v in variables if v in ds]
    leads = list(leads) if leads is not None else [int(x) for x in ds.lead.values[:: max(1, len(ds.lead) // 4)]][:4]
    leads = [h for h in leads if h in ds.lead.values]
    rows, cols = len(variables), len(leads)
    fig, rects, (W, H) = _layout(rows, cols, panel_w=3.7, side=1.05, gap_h=0.22)
    for r, v in enumerate(variables):
        cmap, norm = _norm(v)
        for c, h in enumerate(leads):
            rect = rects[r * cols + c]
            ax, im = _map(fig, rect, ds[v].sel(lead=h), v, cmap, norm)
            _panel_title(fig, rect, f"+{h} h", f"valid {_valid(ds, h)}")
        x, y, w, hgt = rects[r * cols + cols - 1]
        _cbar(fig, (x + w + 0.22 / W, y + 0.08 * hgt, 0.11 / W, 0.84 * hgt), im, v, "vertical")
    model = ds.attrs.get("model", "")
    _header(fig, title or f"{_name(model)} forecast · init {_init(ds)}",
            f"{ds.attrs.get('source', ds.attrs.get('backend', ''))}  ·  "
            + "  ·  ".join(STYLE[v]["label"] for v in variables)
            + ("  ·  bold line = 588 dam" if "z500" in variables else ""), H)
    fig.savefig(out, dpi=150); plt.close(fig)
    return out

def plot_models(dsets: dict, var="z500", lead=168, truth: xr.DataArray | None = None, out="models.png", title="",
                scores=None, subtitle=None):
    """One panel per model at a fixed lead (+ optional truth panel first). `scores`: compare() table -> RMSE badge."""
    panels = ([("era5", _wrap(truth))] if truth is not None else []) + \
             [(m, _wrap(d[var].sel(lead=lead))) for m, d in dsets.items() if lead in d.lead.values]
    rmse = {}
    if scores is not None and len(scores) and f"{var}_rmse" in scores:
        s = scores[scores.lead_h == lead].set_index("model")[f"{var}_rmse"].dropna(); rmse = s.to_dict()
    if rmse:   # truth first, then best -> worst
        panels = panels[:1] + sorted(panels[1:], key=lambda p: rmse.get(p[0], np.inf))
    n = len(panels); cols = 2 if n <= 4 else 4 if n > 6 else 3; rows = int(np.ceil(n / cols))
    fig, rects, (W, H) = _layout(rows, cols, panel_w=3.9 if cols > 2 else 4.6, foot=0.62, gap_h=0.2)
    cmap, norm = _norm(var); best = min(rmse, key=rmse.get) if rmse else None
    for i, (name, da) in enumerate(panels):
        ax, im = _map(fig, rects[i], da, var, cmap, norm)
        if name == "era5": right = "verifying analysis"
        elif name in rmse: right = f"RMSE {rmse[name]:.1f} {RMSE_UNIT.get(var, '')}" + ("  ★ best" if name == best else "")
        else: right = "NWP" if name in NWP else "AI"
        _panel_title(fig, rects[i], _name(name), right, color=None if name == "era5" else MODEL_COLORS.get(name, INK3))
    for j in range(n, rows * cols):   # empty slots: legend note
        x, y, w, h = rects[j]
        fig.text(x + w / 2, y + h / 2, "panels ordered by RMSE\n(area-weighted, WeatherBench-X)" if rmse else "",
                 ha="center", va="center", fontsize=8.5, color=INK3, linespacing=1.5)
    x0 = rects[0][0]; x1 = rects[cols - 1][0] + rects[cols - 1][2]; cw = 0.5 * (x1 - x0)
    _cbar(fig, (x0 + (x1 - x0 - cw) / 2, 0.36 / H, cw, 0.11 / H), im, var)
    _header(fig, title, subtitle or (STYLE[var]["label"] + ("  ·  bold line = 588 dam" if var == "z500" else "")), H)
    fig.savefig(out, dpi=150); plt.close(fig)
    return out

def plot_scores(table, out, title="", fields=("z500", "t850", "t2m"), subtitle=None):
    """Lines = models (fixed colours, NWP dashed), x = lead [days]: RMSE from the compare() table."""
    fields = [f for f in fields if f"{f}_rmse" in table and table[f"{f}_rmse"].notna().any()]
    fig, axs = plt.subplots(1, len(fields), figsize=(4.0 * len(fields) + 0.6, 3.9), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.66, bottom=0.15, wspace=0.22)
    order = [m for m in MODEL_COLORS if m in set(table.model)] + sorted(set(table.model) - set(MODEL_COLORS))
    handles = {}
    for ax, f in zip(axs[0], fields):
        for m in order:
            d = table[table.model == m].sort_values("lead_h")
            if not d[f"{f}_rmse"].notna().any(): continue
            ln, = ax.plot(d.lead_h / 24, d[f"{f}_rmse"], color=MODEL_COLORS.get(m, INK3), lw=1.8,
                          ls=(0, (4, 2)) if m in NWP else "-", marker="o", ms=3.2, mec="white", mew=0.6,
                          solid_capstyle="round", zorder=3)
            handles[m] = ln
        ax.set_title(f"{STYLE[f]['label'].split(' [')[0]}", loc="left", fontsize=10, fontweight="bold", color=INK, pad=18)
        ax.text(0, 1.03, f"RMSE [{RMSE_UNIT[f]}]", transform=ax.transAxes, fontsize=8, color=INK3, va="bottom", ha="left")
        ax.set_xlabel("lead time [days]", fontsize=8.5)
        ax.grid(axis="y", color=RULE, lw=0.6); ax.set_axisbelow(True); ax.set_ylim(bottom=0)
        ax.tick_params(length=0, labelsize=8)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#9a9994"); ax.spines["bottom"].set_linewidth(0.6)
    fig.legend(handles.values(), [_name(m) for m in handles], loc="upper left", bbox_to_anchor=(0.055, 0.855),
               ncol=len(handles), frameon=False, fontsize=8.5, handlelength=2.2, columnspacing=1.4)
    fig.text(0.06, 0.97, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.06, 0.905, subtitle or "area-weighted RMSE (WeatherBench-X) · solid = AI, dashed = NWP · lower is better",
             fontsize=8.5, color=INK2, va="top")
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def plot_skill(summary, out, scale="weather", variables=("z500", "t2m"), title="", subtitle=None, mean=None):
    """Tidy summary (model, variable, lead_h|week, rmse, acc) -> rows = metrics, columns = variables.
    Solid = AI, dashed = NWP, dotted = baseline."""
    x = "week" if scale == "s2s" else "lead_h"
    variables = [v for v in variables if v in set(summary.variable)]
    metrics = [m for m in ("rmse", "acc") if m in summary and summary[summary.variable.isin(variables)][m].notna().any()]
    fig, axs = plt.subplots(len(metrics), len(variables), figsize=(3.9 * len(variables) + 0.6, 3.0 * len(metrics) + 1.2), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=1 - 1.15 / (3.0 * len(metrics) + 1.2), bottom=0.1, wspace=0.25, hspace=0.45)
    models = list(dict.fromkeys(summary.model)); handles = {}
    for i, met in enumerate(metrics):
        for j, v in enumerate(variables):
            ax = axs[i][j]
            for k, m in enumerate(models):
                d = summary[(summary.model == m) & (summary.variable == v)].sort_values(x)
                if not d[met].notna().any(): continue
                xs = d[x] if x == "week" else d[x] / 24
                ln, = ax.plot(xs, d[met], color=_color(m, k), lw=1.8, ls=_dash(m), marker="o", ms=3.2, mec="white", mew=0.6, zorder=3)
                handles[m] = ln
            unit = f" [{RMSE_UNIT.get(v, '')}]" if met == "rmse" else ""
            ax.set_title(f"{v} {met.upper()}{unit}", loc="left", fontsize=9.5, fontweight="bold", color=INK)
            ax.set_xlabel("week" if x == "week" else "forecast day" if mean else "lead time [days]", fontsize=8.5)
            if x == "week": ax.set_xticks(sorted(set(summary[x])))
            ax.grid(axis="y", color=RULE, lw=0.6); ax.set_axisbelow(True)
            if met == "rmse": ax.set_ylim(bottom=0)
            else: ax.axhline(0.6 if x == "lead_h" else 0, color=INK3, lw=0.6, ls=":")
            ax.tick_params(length=0, labelsize=8)
            for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    H = fig.get_figheight()
    fig.legend(handles.values(), [_name(m) for m in handles], loc="upper left", bbox_to_anchor=(0.06, 1 - 0.62 / H),
               ncol=min(len(handles), 7), frameon=False, fontsize=8.5, handlelength=2.2, columnspacing=1.2)
    fig.text(0.07, 1 - 0.12 / H, title, fontsize=12.5, fontweight="bold", color=INK, va="top")
    fig.text(0.07, 1 - 0.40 / H, subtitle or (("daily means, " if mean else "") + "area-weighted RMSE / ACC (WeatherBench-X) · RMSE lower is better, ACC higher is better · "
             "solid = AI, dashed = NWP, dotted = baseline"), fontsize=8.3, color=INK2, va="top")
    fig.savefig(out, dpi=150); plt.close(fig)
    return out

LONG = {"z500": "500 hPa height", "t850": "850 hPa temperature", "t2m": "2 m temperature", "msl": "Sea-level pressure", "tp": "Precipitation"}

SHADE = ("#f0d9a6", "#faf3e4")

def plot_daily(summary, out, focus="canglong-r5.1", variables=("t2m", "t850", "tp", "z500", "msl"), title="", subtitle=None):
    """Daily-mean (column lead_h) or weekly-mean (column week) scores: RMSE above, ACC below, one column per variable.
    Shading marks first and second among available forecast models, excluding persistence and climatology."""
    weekly = "week" in summary
    variables = [v for v in variables if v in set(summary.variable)]; n = len(variables); W, H = (4.5 if weekly else 2.75) * n + 0.55, 6.1
    fig, axs = plt.subplots(2, n, figsize=(W, H), squeeze=False, sharex=True); models = [m for m in dict.fromkeys(summary.model) if m != focus] + [focus]; handles = {}
    fig.subplots_adjust(left=0.42 / W, right=1 - 0.12 / W, top=1 - 1.5 / H, bottom=0.5 / H, wspace=0.2, hspace=0.3)
    for i, met in enumerate(("rmse", "acc")):
        for j, v in enumerate(variables):
            ax = axs[i][j]; t = summary[summary.variable == v].assign(day=lambda d: d.week if weekly else d.lead_h // 24).pivot(index="day", columns="model", values=met)
            competitors = t.drop(columns=list(BASELINE - {focus}), errors="ignore")
            rank = competitors.rank(axis=1, ascending=met == "rmse")[focus]
            for d, q in rank.items():
                if q <= 2: ax.axvspan(d - .5, d + .5, color=SHADE[q > 1], lw=0, zorder=0)
            for k, m in enumerate(models):
                if m not in t or not t[m].notna().any(): continue
                y = t[m].dropna(); f = m == focus
                handles[m], = ax.plot(y.index, y, color="#a58fc4" if m == "gefs" else _color(m, k), lw=2.6 if f else 1.5, ls=_dash(m), zorder=4 if f else 3, solid_capstyle="round")
            ax.set_xlim(.5, t.index.max() + .5); ax.set_xticks([d for d in (range(1, 9) if weekly else (1, 5, 10, 15)) if d <= t.index.max()])
            lo = np.nanmin(t.values); ax.set_ylim(bottom=0 if lo >= 0 else lo - .05); ax.grid(axis="y", color=RULE, lw=0.6); ax.set_axisbelow(True)
            if i == 0: ax.text(0, 1.13, LONG.get(v, v), transform=ax.transAxes, fontsize=10.5, fontweight="bold", color=INK, va="bottom")
            ax.text(0, 1.03, f"RMSE [{RMSE_UNIT.get(v, '') or 'mm/day'}]" if met == "rmse" else "ACC", transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
            if i == 1: ax.set_xlabel("forecast week" if weekly else "forecast day", fontsize=8.5)
            ax.tick_params(length=0, labelsize=8.5, labelbottom=True)
            for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    x = 0.42 / W; order = [focus] + [m for m in models if m != focus and m in handles]; h = [handles[m] for m in order if m in handles]; lab = [_name(m) for m in order if m in handles]
    h += [matplotlib.patches.Patch(color=c) for c in SHADE]; lab += [f"{_name(focus).split()[-1]} first", "second"]
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(x - 0.006, 1 - 0.66 / H), ncol=len(h), frameon=False, fontsize=9, handlelength=2.2, columnspacing=1.3, borderaxespad=0)
    fig.text(x, 1 - 0.12 / H, title, fontsize=13, fontweight="bold", color=INK, va="top"); fig.text(x, 1 - 0.4 / H, subtitle or "", fontsize=9, color=INK2, va="top")
    fig.savefig(out, dpi=150); plt.close(fig)
    return out

def plot_s2s(dsets: dict, var="t2m", week=3, out="s2s.png", truth=True, scores=None, title=None):
    """Weekly-mean anomaly maps, one panel per model (+ ERA5 when the week is in the past)."""
    from . import s2s
    st = f"{var}_anom"
    panels = []
    first = next(iter(dsets.values()))
    start = np.datetime64(first.valid_start.sel(week=week).values, "D")
    if truth and start <= s2s.ERA5_WEEKLY_LAST:
        try: panels.append(("era5", s2s.era5_anomaly(start, var)))
        except Exception: pass
    for m, d in dsets.items():
        if var in d and week in d.week.values and m != "climatology":
            panels.append((m, s2s.anomaly(d)[var].sel(week=week)))
    acc = {}
    if scores is not None and len(scores) and "acc" in scores:
        s = scores[(scores.variable == var) & (scores.week == week)].set_index("model")["acc"].dropna(); acc = s.to_dict()
    if acc: panels = panels[:1] + sorted(panels[1:], key=lambda p: -acc.get(p[0], -9)) if panels and panels[0][0] == "era5" else sorted(panels, key=lambda p: -acc.get(p[0], -9))
    n = len(panels); cols = 2 if n <= 4 else 3; rows = int(np.ceil(n / cols))
    fig, rects, (W, H) = _layout(rows, cols, panel_w=4.2, foot=0.62, gap_h=0.2)
    cmap, norm = _norm(st)
    for i, (name, da) in enumerate(panels):
        ax, im = _map(fig, rects[i], _wrap(da), st, cmap, norm)
        right = "observed" if name == "era5" else (f"ACC {acc[name]:.2f}" if name in acc else ("NWP" if name in NWP else "AI"))
        _panel_title(fig, rects[i], _name(name), right, color=None if name == "era5" else _color(name, i))
    x0 = rects[0][0]; x1 = rects[cols - 1][0] + rects[cols - 1][2]; cw = 0.6 * (x1 - x0)
    _cbar(fig, (x0 + (x1 - x0 - cw) / 2, 0.36 / H, cw, 0.11 / H), im, st)
    end = start + np.timedelta64(6, "D")
    _header(fig, title or f"Week {week} outlook · {str(start)} – {str(end)}",
            f"{STYLE[st]['label']} vs ERA5 1990–2017 weekly climatology · init {_init(first)}", H)
    fig.savefig(out, dpi=150); plt.close(fig)
    return out
