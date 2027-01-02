<!-- readme-visual-refresh:banner -->
![WeatherPre: 30 AI and NWP models, one call, one xarray.Dataset, scored against ERA5 (hand-drawn header)](assets/readme/header.svg)
<!-- /readme-visual-refresh:banner -->

<div align="center">

# <img src="assets/logo.svg" width="44" align="absmiddle" alt=""> WeatherPre

**One line to forecast. One line to compare.**<br>
Weather (≤ 15 days) and sub-seasonal-to-seasonal (> 15 days) forecasts from 30 AI and NWP models (+ 2 baselines) (GraphCast, AIFS, Aurora, FourCastNet 3, GEFS, ECMWF extended range, CFSv2 …), scored against ERA5 with WeatherBench-X.

[![CI](https://github.com/GISWLH/WeatherPre/actions/workflows/ci.yml/badge.svg)](https://github.com/GISWLH/WeatherPre/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
![Models](https://img.shields.io/badge/models-30%20%2B%202%20baselines-orange)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GISWLH/WeatherPre/blob/main/notebooks/colab_earth2studio.ipynb)

[English](README.md) · [中文](README_zh.md) · [Examples](docs/EXAMPLES.md) · [Survey](docs/SURVEY.md) · [GPU routes](docs/GPU.md) · [Contributing](CONTRIBUTING.md)

<img src="docs/img/quickstart_scores.png" width="100%" alt="Daily RMSE and anomaly correlation for seven models initialized on 12 October 2020">

[Weeks 1–6](docs/img/s2s_2020-10_scores.png) · [11-start daily average](docs/img/daily_2020-10_12_scores.png) · [9-start weekly average](docs/img/s2s_2020-10_mean_scores.png)

</div>

```python
import weatherpre as wp

ds  = wp.forecast("graphcast", "z500", "7d", init="2020-10-03")            # model, variable, horizon -> xarray
cmp = wp.compare(["canglong-r5.1", "fuxi", "ifs-ens", "gefs"], "t2m,tp", "15d",
                 init="2020-10-12", mean="daily")                           # a subset of the models and fields above
cmp.ranking()                                                               # who wins, scored vs ERA5
```

## ✨ Why WeatherPre

**Research universe update (19 Oct 2026):** [PBC calibration, GenFocal downscaling
and gray-swan ERF diagnostics](docs/RESEARCH.md) are available.
`wp.load_research(...)` defaults to official author code/weights (`lite=True` is explicit), with optional `weatherpre[research]`. Their catalog
status is `research`; untrained lite outputs do not enter forecast rankings.

* **Model × variable × horizon → result.** No GRIB plumbing, no regridding, no per-model APIs: one `xarray.Dataset` with the same names and units for every model.
* **Two forecast scales, one interface.** `"48h"`, `"7d"`, `"15d"` → *weather* (fields at lead hours); `"6w"`, `"45d"`, `"week3-4"` → *S2S* (weekly means and anomalies).
* **Accuracy built in.** `wp.compare(...)` scores every model on the same grid with [WeatherBench-X](https://github.com/google-research/weatherbenchX) (area-weighted RMSE and ACC; ERA5 for the past, IFS analysis for recent cycles), averages over many inits, ranks the models and draws the figures.
* **No GPU needed for 15 models + 2 baselines.** Hosted forecasts are streamed from WeatherBench 2, ECMWF Open Data, NOAA's open buckets, canglong.earth and Hugging Face. GPU models (AIFS v2, Aurora 1.5, FourCastNet 3, Atlas, U-CAST, WeatherNext 2, FuXi-S2S …) run through [NVIDIA Earth2Studio](https://github.com/NVIDIA/earth2studio) or a Hugging Face ZeroGPU Space with **the same call**.
* **Nothing re-implemented.** Every third-party route wraps an upstream product or package, so you get the official numbers. Only our own CAS-Canglong R5.1 networks live here (`weatherpre.canglong`).
* **Publication-ready figures.** Robinson maps, skill curves and S2S anomaly panels in one call.

## 🚀 Install

```bash
pip install "weatherpre @ git+https://github.com/GISWLH/WeatherPre"      # Python >= 3.11
pip install "weatherpre[gpu] @ git+https://github.com/GISWLH/WeatherPre" "earth2studio[fcn3]"   # optional: GPU models
pip install "weatherpre[canglong] @ git+https://github.com/GISWLH/WeatherPre"                    # optional: run CAS-Canglong R5.1 yourself
```

## ⚡ Quick start

```python
import weatherpre as wp

# weather scale (<= 15 days): fields at lead hours
ds = wp.forecast("aifs", "t2m", "15d")                                   # latest ECMWF AIFS cycle, 0.25°
ds = wp.forecast("gefs", ["z500", "tp"], "48h", init="2020-10-03")       # NOAA GEFS ensemble mean
ds = wp.forecast("aurora", "msl", "7d", init="2020-10-03")               # GPU: HF ZeroGPU (HF_TOKEN) or Earth2Studio
ds = wp.forecast("e2s:FCN3", "t2m", "7d", init="2020-10-03")             # any Earth2Studio model by class name

# S2S scale (> 15 days): weekly means, week k = days 7(k-1)..7k after init
s = wp.forecast("ifs-ext", "t2m", "6w", init="2020-10-01")               # ECMWF extended range, weeks 1-6
s = wp.forecast("cfsv2", "tp", "week3-4")                                # latest CFSv2, weeks 3-4
s = wp.forecast("canglong", "t2m", "6w")                                 # latest CAS-Canglong run (canglong.earth), weeks 1-6
s = wp.forecast("canglong-r5.1", "t2m", "6w", init="2020-10-01")         # CAS-Canglong R5.1: published hindcast
wp.anomaly(s)                                                            # vs ERA5 1990-2017 weekly climatology

# accuracy comparison
cmp = wp.compare("auto", "z500", "15d", init="2020-10-03")               # best hosted models for that date
cmp = wp.compare(["ifs-ext", "gefs", "cfsv2", "persistence", "climatology"], "t2m", "6w",
                 init="2020-10-01..2020-10-29")                          # every Mon/Thu init, scores averaged
cmp.table("acc"); cmp.ranking(); cmp.plot("scores.png"); cmp.plot_maps("week3.png", "t2m", 3)
```

Same thing from the shell:

```bash
weatherpre models --scale s2s                                 # what can I run? (--all adds GPU models)
weatherpre forecast graphcast z500 7d --init 2020-10-03 --plot
weatherpre compare ifs-ext,gefs,cfsv2,climatology t2m 6w --init 2020-10-01   # table + ranking + figures
```

| `lead=` | scale | what you get |
|---|---|---|
| `"48h"` · `"7d"` · `"15d"` | weather | `dims (lead, latitude, longitude)`; leads every 6 h to 48 h, 12 h to 7 d, 24 h to 15 d. `compare(..., mean="daily")` scores daily means (00/06/12/18 UTC) instead |
| `24` · `[6, 12, 24]` · `"24,48,72"` | weather | exactly these lead hours |
| `"6w"` · `"45d"` · `"2m"` · `"s2s"` | S2S | `dims (week, latitude, longitude)`, weeks 1..N, weekly means (`tp` in mm/day) |
| `"week3-4"` · `"w3"` | S2S | only those weeks |

Variables: `z500` [m], `t850` [K], `t2m` [K], `msl` [hPa], `tp` [mm, accumulated since init; mm/day for S2S] (aliases like `"precip"`, `"mslp"`, `"T2M"` work). `init`: date, `"YYYY-MM-DDTHH"`, `"latest"`, a list, or `"START..END"` for `compare`.

## 📊 Accuracy at a glance

<!-- S2S:START -->
**Weeks 1–6 against ERA5** · [8 October 2020](docs/img/s2s_2020-10_best_weekly.png) · [12 October 2020](docs/img/s2s_2020-10_scores.png)

<img src="docs/img/s2s_2020-10_scores.png" width="100%" alt="Weekly RMSE and anomaly correlation for forecasts initialized on 12 October 2020">

<details>
<summary>How the example dates were selected</summary>

Dates were selected after scoring, using R5.1’s mean weekly RMSE rank among available forecast models. The daily and weekly samples share four Mondays. The 12 and 19 October starts tied on weekly rank, and daily rank broke the tie. The 8 October example uses the same weekly criterion across all nine starts.

</details>

**All nine starts** · Mondays and Thursdays in October 2020. Run the hosted models with

```python
cmp = wp.compare(["canglong-r5.1", "ifs-ext", "gefs", "cfsv2", "persistence", "climatology"], "t2m,z500,tp", "6w", init="2020-10-01..2020-10-29")
```

We ran [FuXi-S2S](https://zenodo.org/records/15718402) separately with [a CUDA hindcast script](scripts/fuxi_s2s_hindcast.py). Each 00 UTC start uses ERA5 means from the preceding two days. We averaged the 51 members before scoring the six weekly means. The daily chart uses the separate medium-range FuXi archive. To redraw the plots from the published scores, run `python scripts/comparison_figures.py`.

| t2m ACC (weekly mean anomaly) | wk 1 | wk 2 | wk 3 | wk 4 | wk 5 | wk 6 |
|---|---:|---:|---:|---:|---:|---:|
| **CAS-Canglong R5.1** (200 members) | 0.88 | 0.66 | **0.51** | **0.47** | **0.50** | **0.47** |
| FuXi-S2S (51 members) | 0.87 | 0.61 | 0.44 | 0.38 | 0.41 | 0.40 |
| ECMWF extended range, bias-corrected † | **0.90** | **0.73** | 0.49 | 0.45 | **0.50** | 0.44 |
| ECMWF extended range, raw (ens. mean) | 0.84 | 0.64 | 0.41 | 0.36 | 0.41 | 0.41 |
| NOAA GEFS (ens. mean, to 35 d) | 0.77 | 0.58 | 0.42 | 0.40 | 0.44 | – |
| NOAA CFSv2 (member 1) | 0.74 | 0.45 | 0.20 | 0.22 | 0.24 | 0.17 |
| ERA5 anomaly persistence | 0.54 | 0.37 | 0.37 | 0.27 | 0.22 | 0.24 |

| t2m RMSE [K] | wk 1 | wk 2 | wk 3 | wk 4 | wk 5 | wk 6 |
|---|---:|---:|---:|---:|---:|---:|
| **CAS-Canglong R5.1** (200 members) | 0.71 | 1.35 | **1.62** | **1.74** | **1.78** | **1.91** |
| FuXi-S2S (51 members) | 0.75 | 1.57 | 1.82 | 1.96 | 1.93 | 2.01 |
| ECMWF extended range, bias-corrected † | **0.58** | **1.21** | 1.66 | 1.78 | **1.78** | 1.96 |
| ECMWF extended range, raw (ens. mean) | 0.89 | 1.41 | 1.81 | 1.95 | 1.94 | 2.04 |
| NOAA GEFS (ens. mean, to 35 d) | 1.21 | 1.59 | 1.86 | 1.97 | 2.00 | – |
| NOAA CFSv2 (member 1) | 1.31 | 2.01 | 2.52 | 2.57 | 2.65 | 2.82 |
| ERA5 anomaly persistence | 1.83 | 2.16 | 2.19 | 2.39 | 2.52 | 2.58 |
| climatology | 1.89 | 1.91 | 1.97 | 2.04 | 2.10 | 2.22 |

| z500 ACC (weekly mean anomaly) | wk 1 | wk 2 | wk 3 | wk 4 | wk 5 | wk 6 |
|---|---:|---:|---:|---:|---:|---:|
| **CAS-Canglong R5.1** (200 members) | 0.96 | 0.66 | **0.37** | **0.28** | **0.25** | **0.19** |
| FuXi-S2S (51 members) | 0.94 | 0.61 | 0.31 | 0.22 | 0.21 | 0.16 |
| ECMWF extended range, bias-corrected † | **0.98** | **0.73** | 0.29 | 0.18 | 0.17 | 0.15 |
| ECMWF extended range, raw (ens. mean) | 0.97 | **0.73** | 0.31 | 0.19 | 0.19 | **0.19** |
| NOAA GEFS (ens. mean, to 35 d) | 0.97 | 0.69 | 0.29 | 0.09 | 0.12 | – |
| NOAA CFSv2 (member 1) | 0.94 | 0.38 | 0.02 | 0.08 | 0.00 | -0.02 |
| ERA5 anomaly persistence | 0.26 | 0.08 | 0.23 | 0.03 | -0.07 | -0.05 |

| tp ACC (weekly mean anomaly) | wk 1 | wk 2 | wk 3 | wk 4 | wk 5 | wk 6 |
|---|---:|---:|---:|---:|---:|---:|
| **CAS-Canglong R5.1** (200 members) | 0.70 | 0.44 | **0.28** | **0.23** | 0.21 | 0.18 |
| FuXi-S2S (51 members) | 0.69 | 0.41 | 0.22 | 0.21 | 0.21 | 0.17 |
| ECMWF extended range, bias-corrected † | **0.75** | **0.48** | **0.28** | **0.23** | **0.23** | **0.19** |
| ECMWF extended range, raw (ens. mean) | 0.74 | 0.46 | 0.27 | 0.22 | 0.22 | **0.19** |
| NOAA GEFS (ens. mean, to 35 d) | 0.71 | 0.44 | **0.28** | 0.20 | 0.19 | – |
| NOAA CFSv2 (member 1) | 0.53 | 0.21 | 0.12 | 0.11 | 0.09 | 0.07 |
| ERA5 anomaly persistence | 0.19 | 0.12 | 0.06 | 0.08 | 0.05 | 0.07 |

R5.1 was trained and tuned on data up to 2019. † `ifs-ext` returns the raw forecast. This row removes the mean error of ECMWF's own 2000–2019 reforecasts ([`scripts/score_ifs_corrected.py`](scripts/score_ifs_corrected.py)).

**R5.1 and FuXi-S2S** · Across nine starts, R5.1 had lower RMSE in 18 of 18 variable–week pairs and higher ACC in 17. FuXi-S2S had slightly higher week-5 precipitation ACC (0.211 vs 0.208). These scores compare different ensemble sizes and include R5.1’s built-in bias correction.

* **R5.1, weeks 1–2:** behind the bias-corrected ECMWF forecast for all three variables (t2m ACC 0.88 against 0.90, then 0.66 against 0.73).
* **R5.1, weeks 3–6:** z500 ACC is higher than ECMWF's in 6 to 8 of 9 starts per week. For t2m and precipitation the two are about level. Its clear t2m lead over the *raw* ECMWF forecast is mostly bias: R5.1 has a built-in bias correction, the raw forecast has none.
* From week 3 on, even the best RMSE values are only slightly below climatology. GEFS and CFSv2 are not bias-corrected.

The nine overlapping forecasts cover a single month. R5.1 and FuXi-S2S start from ERA5, which also supplies the verification data. ECMWF and NOAA use their own analyses. Weekly RMSE is the square root of the mean squared error across starts. ACC is averaged across starts. [Mean scores](results/examples/s2s_2020-10_scores.csv) · [Every start](results/examples/s2s_2020-10_scores_per_init.csv) · [ECMWF corrected](results/examples/s2s_2020-10_scores_ifs_corrected.csv)

Both weekly score plots show the raw ECMWF forecast. The temperature map illustrates a separate start on 1 October.

<img src="docs/img/s2s_2020-10_mean_scores.png" width="100%" alt="Average weekly scores for nine starts">
<img src="docs/img/s2s_2020-10-01_week3_t2m.png" width="100%" alt="Week 3 mean 2 m temperature anomalies for 15–21 October 2020 relative to the ERA5 1990–2017 climatology">
<!-- S2S:END -->

**Days 1–15 against ERA5 at 1.5°** · Every Monday from 5 October to 14 December 2020

The plot and table below average the daily RMSE and ACC scores over all 11 starts. The featured plot at the top shows one selected forecast.

<img src="docs/img/daily_2020-10_12_scores.png" width="100%" alt="Average daily scores for eleven starts">

| RMSE | rain day 3 [mm/day] | day 10 | day 15 | t2m day 3 [K] | day 10 | day 15 | z500 day 3 [m] | day 10 | day 15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CAS-Canglong R5.1** (200 members) | 4.31 | 5.72 | 5.67 | 0.83 | 1.92 | **2.24** | 18.1 | 63.0 | 74.3 |
| IFS ENS mean | 3.93 | **5.66** | **5.66** | 0.80 | **1.78** | 2.27 | 8.1 | **53.9** | 73.0 |
| FuXi | 3.73 | 5.83 | 5.84 | 0.60 | 1.85 | 2.35 | **7.5** | 54.8 | **71.5** |
| GEFS mean | 4.30 | 5.88 | 5.85 | 1.30 | 2.04 | 2.37 | 13.7 | 59.4 | 74.1 |
| GraphCast | **3.49** | 6.12 | – | **0.57** | 2.06 | – | **7.5** | 60.6 | – |
| Pangu-Weather | – | – | – | 0.69 | 2.27 | – | 8.0 | 67.5 | – |
| IFS HRES | 4.35 | 7.00 | – | 0.83 | 2.20 | – | 8.1 | 68.6 | – |

* **Rain is where R5.1 is strongest.** From day 8 its RMSE is second only to the IFS ENS mean. Averaged over days 11–15 it beats FuXi and GEFS in all 11 starts and is level with IFS ENS (ahead in 5 of 11).
* **Temperature catches up in week 2.** For t2m, R5.1 ranks second on days 13–14 and first on day 15, by small margins.
* **R5.1 does not lead in week 1**, and its z500 and sea-level pressure errors stay behind FuXi and IFS ENS up to day 15. It is built for weeks and starts from the daily means of the two days before the start, so it does not see the 00Z analysis.

Ensemble means (R5.1, IFS ENS, GEFS) have smaller errors at long leads than single forecasts, partly because averaging smooths them. All models are averaged over 00, 06, 12 and 18 UTC (rain: 24 h totals); none is bias-corrected. The dates were fixed before scoring; FuXi's archive ends in mid-December, so the last two planned starts (21 and 28 December) are only in the per-start file, and leave these conclusions unchanged. [mean scores](results/examples/2020-10_12_daily_scores.csv) · [every start](results/examples/2020-10_12_daily_scores_per_init.csv) · [12-hourly scores of one start, 2020-10-03](results/examples/2020-10-03_quickstart_scores.csv).

More (next 48 h / week / 15 days with 7 models, the latest live cycle, maps): **[docs/EXAMPLES.md](docs/EXAMPLES.md)**.

<img src="docs/img/quickstart_z500_maps.png" width="100%" alt="Five-day forecasts of 500 hPa geopotential height initialized on 3 October 2020">

## 🗂️ Model zoo

✅ hosted = runs anywhere, no GPU (streamed from open archives) · 🟡 GPU = Earth2Studio / HF ZeroGPU, same call · ⛔ = no open route. `weatherpre models --all` prints this table.

<!-- MODELS:START (generated by scripts/gen_model_table.py, do not edit) -->
**Weather scale (≤ 15 days)**

| Model | Type | Status | Route | Grid | Lead | Hosted period | Licence |
|---|---|---|---|---|---|---|---|
| [`ifs-hres`](https://www.ecmwf.int/en/forecasts) ECMWF IFS HRES | NWP | ✅ hosted | opendata, wb2 | 0.25° / 1.5° | ≤15 d | latest ~4 d (Open Data) · 2016–2022 (WB2) | CC-BY-4.0 |
| [`aifs-single`](https://arxiv.org/abs/2406.01465) ECMWF AIFS | AI | ✅ hosted | opendata | 0.25° | ≤15 d | latest ~4 d (Open Data) | CC-BY-4.0 |
| [`aigfs`](https://registry.opendata.aws/noaa-nws-graphcastgfs-pds/) NOAA AIGFS | AI | ✅ hosted | noaa | 0.25° | ≤16 d | 2026-04-16 → now (NOAA S3) | public domain |
| [`gfs`](https://registry.opendata.aws/noaa-gfs-bdp-pds/) NOAA GFS | NWP | ✅ hosted | noaa | 0.25° | ≤16 d | 2022 → now (NOAA S3) | public domain |
| [`gefs`](https://registry.opendata.aws/noaa-gefs/) NOAA GEFS ens. mean | NWP | ✅ hosted | gefs | 0.5° | ≤35 d (00Z) | 2020-09-23 → now (NOAA S3, GEFSv12) | public domain |
| [`graphcast`](https://doi.org/10.1126/science.adi2336) GraphCast | AI | ✅ hosted | wb2, Earth2Studio `GraphCastOperational` | 1.5° (hosted) | ≤10 d | 2019-11 → 2021-01 (WB2) | weights CC-BY-NC-SA-4.0 |
| [`pangu`](https://doi.org/10.1038/s41586-023-06185-3) Pangu-Weather | AI | ✅ hosted | wb2, Earth2Studio `Pangu6` | 1.5° (hosted) | ≤10 d | 2018–2022 (WB2) | weights CC-BY-NC-SA-4.0 |
| [`fuxi`](https://doi.org/10.1038/s41612-023-00512-1) FuXi | AI | ✅ hosted | wb2, Earth2Studio `FuXi` | 1.5° (hosted) | ≤15 d | 2020 (WB2) | see upstream |
| [`gencast`](https://doi.org/10.1038/s41586-024-08252-9) GenCast (ens. mean) | AI | ✅ hosted | wb2 | 1.5° | ≤15 d, 12 h | 2020 (WB2) | weights CC-BY-NC-SA-4.0 |
| [`neuralgcm`](https://doi.org/10.1038/s41586-024-07744-y) NeuralGCM | AI | ✅ hosted | wb2 | 1.5° | ≤15 d, 12 h | 2020 (WB2) | see upstream |
| [`ifs-ens`](https://www.ecmwf.int/en/forecasts) ECMWF IFS ENS mean | NWP | ✅ hosted | wb2 | 1.5° | ≤15 d | 2018–2022 (WB2) | WB2 terms |
| [`cfsv2`](https://registry.opendata.aws/noaa-cfs/) NOAA CFSv2 | NWP | ✅ hosted | cfs | 1° | ≤9 months | 2020 → now (NOAA S3), member 1 | public domain |
| [`aurora`](https://doi.org/10.1038/s41586-025-09005-y) Aurora | AI | 🟡 GPU | hf, Earth2Studio `Aurora` | 0.25° | any (chunked) | any date (ERA5 / IFS ICs) | MIT |
| [`aurora-1.5`](https://github.com/microsoft/aurora) Aurora 1.5 | AI | 🟡 GPU | Earth2Studio `Aurora1p5_6h` | 0.25° | 6 h steps | any date | MIT |
| [`aifs2`](https://arxiv.org/abs/2509.18994) ECMWF AIFS v2 | AI | 🟡 GPU | Earth2Studio `AIFS2` | 0.25° | 6 h steps | latest (IFS ICs) | CC-BY-4.0 |
| [`aifs2-ens`](https://arxiv.org/abs/2506.10868) ECMWF AIFS-ENS v2 | AI | 🟡 GPU | Earth2Studio `AIFS2ENS` | 0.25° | 6 h steps | latest (IFS ICs) | CC-BY-4.0 |
| [`fcn3`](https://arxiv.org/abs/2507.12144) FourCastNet 3 | AI | 🟡 GPU | Earth2Studio `FCN3` | 0.25° | 6 h steps | any date | see model card |
| [`atlas`](https://huggingface.co/nvidia/atlas-era5) NVIDIA Atlas | AI | 🟡 GPU | Earth2Studio `Atlas` | 0.25° | 6 h steps | any date | see model card |
| [`ucast`](https://arxiv.org/abs/2604.09041) U-CAST | AI | 🟡 GPU | Earth2Studio `UCast` | 1.5° | 12 h steps | any date | see model card |
| [`weathernext2`](https://github.com/google-deepmind/weathernext) WeatherNext 2 (Cyclones) | AI | 🟡 GPU | Earth2Studio `WeatherNext2Cyclones` | 0.25° | 6 h steps | any date | see model card |
| [`gencast-mini`](https://github.com/google-deepmind/graphcast) GenCast mini | AI | 🟡 GPU | Earth2Studio `GenCastMini` | 1° | 12 h steps | any date | see model card |
| [`sfno`](https://arxiv.org/abs/2306.03838) SFNO | AI | 🟡 GPU | Earth2Studio `SFNO` | 0.25° | 6 h steps | any date | see model card |
| [`fengwu`](https://arxiv.org/abs/2304.02948) FengWu | AI | 🟡 GPU | Earth2Studio `FengWu` | 0.25° | 6 h steps | any date | unclear (keep private) |
| [`weathernext`](https://developers.google.com/weathernext) Google WeatherNext 2/3 (hosted) | AI | ⛔ | – | 0.25° | ≤15 d | allow-list only | experimental ToS |

**S2S scale (> 15 days, weekly means)**

| Model | Type | Status | Route | Grid | Lead | Hosted period | Licence |
|---|---|---|---|---|---|---|---|
| [`gefs`](https://registry.opendata.aws/noaa-gefs/) NOAA GEFS ens. mean | NWP | ✅ hosted | gefs | 0.5° | ≤35 d (00Z) | 2020-09-23 → now (NOAA S3, GEFSv12) | public domain |
| [`ifs-ext`](https://www.ecmwf.int/en/forecasts/documentation-and-support/extended-range) ECMWF extended range (ens. mean) | NWP | ✅ hosted | wb2-ext | 1.5° | 46 d, weekly means | 2016–2022, Mon/Thu inits (WB2) | WB2 terms |
| [`cfsv2`](https://registry.opendata.aws/noaa-cfs/) NOAA CFSv2 | NWP | ✅ hosted | cfs | 1° | ≤9 months | 2020 → now (NOAA S3), member 1 | public domain |
| [`canglong`](https://github.com/GISWLH/CAS-Canglong) CAS-Canglong (atmosphere) | AI | ✅ hosted | canglong | 1° | 6 weeks, weekly means | latest live run (canglong.earth) | see canglong.earth |
| [`canglong-r5.1`](https://huggingface.co/LonghaoWang/CAS-Canglong-R5.1) CAS-Canglong R5.1 (200 members) | AI | ✅ hosted | canglong-hf | 1.5° (0.25° with R5.1-SR) | 42 d, daily steps, weekly means | Oct 2020 hindcasts (HF); any date on a GPU with an ERA5 state | weights MIT |
| [`climatology`](https://weatherbench2.readthedocs.io) ERA5 climatology | baseline | ✅ hosted | baseline | 1.5° | any | any date (1990–2017 clim.) | Copernicus |
| [`persistence`](https://weatherbench2.readthedocs.io) ERA5 anomaly persistence | baseline | ✅ hosted | baseline | 1.5° | any | 1959 – 2023-01 (ERA5 in WB2) | Copernicus |
| [`ucast`](https://arxiv.org/abs/2604.09041) U-CAST | AI | 🟡 GPU | Earth2Studio `UCast` | 1.5° | 12 h steps | any date | see model card |
| [`fuxi-s2s`](https://doi.org/10.1038/s41467-024-50714-1) FuXi-S2S | AI | 🟡 GPU | Earth2Studio `FuXiS2S` | 1.5° | 42 d, daily | any date | CC-BY-NC-ND |
| [`dlesym`](https://arxiv.org/abs/2409.16247) DLESyM (atmos.+ocean) | AI | 🟡 GPU | Earth2Studio `DLESyMLatLon` | ~1° HEALPix | 6 h → seasonal | any date | see model card |
| [`ace2`](https://arxiv.org/abs/2411.11268) ACE2-ERA5 | AI | 🟡 GPU | Earth2Studio `ACE2ERA5` | 1° | 6 h → climate | any date (forcings) | Apache-2.0 |

**Research methods in the forecast universe** ([usage](docs/RESEARCH.md))

| Method | Role | Availability |
|---|---|---|
| [`pbc`](https://doi.org/10.1038/s41586-026-11126-x) | calibration | official author scripts; fit historical data (no universal weights) |
| [`genfocal`](https://doi.org/10.1038/s42256-026-01308-7) | downscaling | official pinned JAX/Flax and published ReFlow + EMA checkpoints |
| [`translocation`](https://doi.org/10.1126/sciadv.ady9406) | diagnostic | official pretrained GraphCast + author-referenced ERF diagnostics |
<!-- MODELS:END -->

## 🧭 How it works

```
wp.forecast(model, variable, lead, init)
   │  catalog.py: scales, routes, periods, licences          leads.py: "7d" -> weather leads | "6w" -> S2S weeks
   ▼
 resolve()  ── hosted first ──►  WeatherBench 2 (GCS zarr) · ECMWF Open Data · NOAA S3 (GFS, AIGFS, GEFS, CFSv2) · canglong.earth · HF hindcasts (CAS-Canglong)
            ── then GPU ──────►  Earth2Studio (any px model) · HF ZeroGPU Space (Aurora) · weatherpre.canglong (R5.1)
   ▼
 one schema: (lead | week, latitude, longitude), z500 / t850 / t2m / msl / tp
   ▼
 wp.compare(): regrid to the WB2 1.5° grid (or 0.25°) ─► WeatherBench-X RMSE / ACC ─► table · ranking · figures
```

Truth: ERA5 6-hourly (weather, 2018–2021), ERA5 weekly means + 1990–2017 weekly climatology (S2S, to 2023-01), IFS analysis as a proxy for recent weather cycles. Future valid times cannot be scored; for those, `compare` reports the inter-model spread.

## ⚠️ Honest limits

* Hosted archives differ: WeatherBench 2 forecasts are 1.5° and mostly 2018–2022; ECMWF Open Data keeps only ~4 days; GEFSv12 starts 2020-09-23 and reaches 35 days (00Z); CFSv2 (member 1) is not bias-corrected, so its S2S anomalies carry model climate drift (e.g. over high terrain).
* Scores of models with other native grids are computed after box-smoothing to the WB2 1.5° grid; this is fair between models but not identical to WB2's conservative regridding.
* GPU routes are tested end-to-end with Earth2Studio's `Persistence` model on CPU; the large models need a CUDA GPU and their Earth2Studio extra, and several weights are non-commercial.
* Aurora in 2020 uses ERA5 initial conditions inside its training period (a pipeline check, not out-of-sample skill).
* `canglong` serves only the latest canglong.earth run (no archive), so it cannot be scored against ERA5 yet (`canglong-r5.1` has hindcasts that can). It is not drift-corrected: for the run starting 2026-10-08, the area-mean 2 m temperature poleward of 60°N is +5 K above the ERA5 1990–2017 weekly climatology in week 1 and +14 K in week 6, while 60°S–60°N stays within ±1 K. Treat its high-latitude `wp.anomaly()` as model drift.

## 🛣️ Roadmap

- [ ] Probabilistic scores (CRPS, spread–skill) for ensembles (GEFS members, AIFS-ENS, GenCast, FCN3)
- [ ] Bias-corrected S2S anomalies from reforecasts (ECMWF / CFSv2 hindcasts)
- [ ] Point / city time series (`wp.forecast(..., at=(35.7, 139.7))`) and regional crops
- [ ] Published GPU runs (Earth2Studio) for a shared leaderboard
- [ ] Hosted docs site

Ideas and new models are welcome: [open an issue](https://github.com/GISWLH/WeatherPre/issues/new/choose) or see [CONTRIBUTING.md](CONTRIBUTING.md).

## 📚 Cite & licence

Code: Apache-2.0 ([CITATION.cff](CITATION.cff)). Data and weights keep their own terms: ECMWF Open Data CC-BY-4.0 (credit ECMWF), NOAA public domain, ERA5 / WeatherBench 2 per Copernicus and WB2 terms; non-commercial weights are never committed. Please also cite the models and [WeatherBench 2](https://doi.org/10.1029/2023MS004019) you use.

Built on [WeatherBench 2 / WeatherBench-X](https://github.com/google-research/weatherbenchX), [Earth2Studio](https://github.com/NVIDIA/earth2studio), [ecmwf-opendata](https://github.com/ecmwf/ecmwf-opendata), [microsoft-aurora](https://github.com/microsoft/aurora), NOAA Open Data Dissemination and [cartopy-robinson-lat-clip](https://github.com/GISWLH/cartopy-robinson-lat-clip). Related: [GISWLH/WeatherAI](https://github.com/GISWLH/WeatherAI) (model ports).

<!-- readme-visual-refresh:artwork-source -->
Editable artwork (Excalidraw): [header](assets/readme/header.excalidraw) · [logo](assets/logo.excalidraw)
<!-- /readme-visual-refresh:artwork-source -->

## Near-real-time verification against surface stations

In the 30 days ending **2027-01-02 06 UTC**, **241 sites in China** contributed at least one matched sample (208 WMO and 33 airport IDs). Observations come from NOAA GHCNh, supplemented by Iowa Environmental Mesonet airport METARs for recent temperature and wind. National-network membership and nationwide coverage remain unverified. [Sources, model coverage and reproduction](docs/station-models.md)

We sample 00, 06, 12 and 18 UTC cycles and interpolate each native grid bilinearly to station coordinates. Within each variable, lead and group, models share stations, origins and valid windows. Temperature and wind MAE use means over matching six-hour slots with at least 75% coverage. We combine simultaneous 10 m wind components before averaging. Reported sustained winds and instantaneous model winds differ in averaging period.

Daily and weekly rain events require **≥0.1 mm** accumulated over the window, one measurable increment. We use raw forecasts and require complete precipitation records. TS = hits / (hits + misses + false alarms), undefined for a zero denominator.

### Daily D1–D15

Consecutive 24 h windows from cycles on 2026-11-21 through 2027-01-01. Per lead, the main group has 78–472 station–origin pairs for precipitation, 269–564 for temperature and 249–544 for wind. Limited overlap puts IFS HRES D7 and D14 precipitation in a separate CSV group. The right temperature panel pairs the Aurora ZeroGPU hindcast initialized at 2026-12-31 00 UTC with other forecasts at 26 sites on each of D1 and D2.

![Daily precipitation TS, 2 m temperature MAE and 10 m wind speed MAE](results/stations/D.png)

### Weekly W1–W6

Consecutive non-overlapping seven-day windows from cycles on 2026-10-31 through 2026-12-24. The 24 sites yield 240–287 temperature and 239–273 wind pairs per lead. GEFS reaches W5 and CFSv2 reaches W6 for temperature and wind. We exclude the instantaneous CFSv2 precipitation rate from totals.

**Only four sites** contribute to the main weekly precipitation group. All 14–24 pairs per lead are wet hits, so the TS curves coincide and cannot distinguish models. Only climatology reaches W6 for rain. The extended CSV group includes five sites at W1 and W2 by excluding IFS HRES, whose shorter cycles end before W1.

![Weekly precipitation TS, 2 m temperature MAE and 10 m wind speed MAE](results/stations/W.png)

Refresh with Python 3.12 and `HF_TOKEN` in the environment. Omit `--aurora` for public archives alone.

```bash
python -m weatherpre.stations --aurora
```

[Scores CSV](results/stations/scores.csv) · [Coverage](results/stations/coverage.csv) · [Matched samples](results/stations/samples.csv) · [Station coordinates](results/stations/stations.csv) · [Cycles and gaps](results/stations/cycles.csv)

### Station verification across seven continents

Separate continental intersections within the same observation window yield
**293 stations** with at least one score. Site selection used geographic
cells and reporting availability before scoring. Station counts are unions
across variables and leads within each region. NOAA USCRN hourly gauges
supplement North American precipitation.

| Region | Paired sites | Daily | Weekly |
| --- | ---: | --- | --- |
| Africa | 32 | [D1–D15](results/continents/africa-D.png) | [W1–W6](results/continents/africa-W.png) |
| Antarctica | 23 | [D1–D15](results/continents/antarctica-D.png) | [W1–W6](results/continents/antarctica-W.png) |
| Asia | 80 | [D1–D15](results/continents/asia-D.png) | [W1–W6](results/continents/asia-W.png) |
| Europe | 36 | [D1–D15](results/continents/europe-D.png) | [W1–W6](results/continents/europe-W.png) |
| North America | 62 | [D1–D15](results/continents/north-america-D.png) | [W1–W6](results/continents/north-america-W.png) |
| Oceania | 36 | [D1–D15](results/continents/oceania-D.png) | [W1–W6](results/continents/oceania-W.png) |
| South America | 24 | [D1–D15](results/continents/south-america-D.png) | [W1–W6](results/continents/south-america-W.png) |

The main weekly rain groups at W1 and W2 each use one site in Africa, one in
Antarctica and 18 in North America. W6 rain has only climatology. The coverage
CSV records separate groups for some shorter or sparsely archived products.

The published **Canglong R5.1** hindcasts are from 2020 and use ERA5 inputs
released after nominal initialization. The live 200-member **R5.1-SR** mean
was published at 15:34 UTC on December 29, 2026, after W1 had started. The
archive holds W2–W6 temperature and precipitation forecasts matched to 327
sites. No full week beginning after publication was verifiable at the
cutoff. The first such window, W2, ends at 00 UTC on January 7, 2027.

```bash
python -m weatherpre.stations --continents --aurora --archive-r51-sr
```

[Scores](results/continents/scores.csv) · [Coverage](results/continents/coverage.csv) · [Matched samples](results/continents/samples.csv) · [Sites](results/continents/stations.csv) · [R5.1-SR release log](results/continents/r51-sr.csv) · [Station forecasts](results/continents/r51-sr-stations.csv)
