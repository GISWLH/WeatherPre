# Changelog

## 0.4.5 (2027-01-01)

* Added FuXi-S2S scores for nine October 2020 starts and a CUDA script to rerun the hindcasts.
* The two featured plots use one date selected by R5.1's six-week RMSE rank. The nine-start weekly
  and eleven-start daily averages remain available. Run `python scripts/comparison_figures.py` to redraw the plots.
* `weatherpre.maps.plot_daily` now accepts a weekly score table and displays negative anomaly correlations.

## 0.4.4 (2027-01-01)

* **CAS-Canglong V6 is withdrawn**: `canglong-v6` and `weatherpre.canglong.CanglongV6` are gone. Use `canglong-r5.1`.
* The test of the official research routes no longer needs the optional `weatherai` package.

## 0.4.3 (2027-01-01)

* The README comparison figure now covers days 1-15, five variables (with precipitation) and 11 starts instead of one start, two
  variables and 7 days; FuXi and the IFS ENS mean are added (`weatherpre.maps.plot_daily`).
* `wp.compare(..., mean="daily")` scores daily precipitation totals (`tp`).
* R5.1 daily means of 13 Monday starts, 2020-10-05 to 2020-12-28, 15 days each, are on Hugging Face.

## 0.4.2 (2027-01-01)

* CAS-Canglong V6 is no longer part of the comparisons, figures, READMEs or model list. `canglong-v6` still runs by name.

## 0.4.1 (2027-01-01)

* `wp.compare(..., mean="daily")` (CLI: `--mean daily`) scores **daily means** (00/06/12/18 UTC) for horizons of 1 to 15 days, so
  that daily-step models can be compared with 6-hourly ones.
* **CAS-Canglong R5.1 is in the README comparison figure**, which now shows daily means for days 1-7. Its daily forecast
  from 2020-10-03 is on Hugging Face; other dates: `CanglongR51.forecast_daily` on a GPU.
* R5.1 has its own colour (black); the old one was too close to Pangu-Weather.

## 0.4.0 (2026-12-31)

* **CAS-Canglong R5.1** (and V6, withdrawn in 0.4.4) is part of WeatherPre: inference code in `weatherpre.canglong`
  (`CanglongR51`), weights on Hugging Face ([R5.1](https://huggingface.co/LonghaoWang/CAS-Canglong-R5.1)). R5.1 includes the texture model T7b and the
  **R5.1-SR super-resolution** (1.5° → 0.25°, 41 fields, cell means conserved). Install with `pip install "weatherpre[canglong]"`.
* New hosted models `canglong-v6` and `canglong-r5.1`: October 2020 hindcasts, no GPU needed. Both are in the S2S comparison.
* The S2S comparison now also lists the ECMWF extended range **after bias correction with its own 2000-2019 reforecasts**
  (`scripts/score_ifs_corrected.py`). The `ifs-ext` route itself still returns the raw forecast.
* GPUs without native bf16 (such as the T4) run both models in float32.

* Hosted S2S model **`canglong`** (aliases `cas-canglong`, `canglong-s2s`): weekly means for weeks 1–6 of the latest
  CAS-Canglong atmospheric run published on [canglong.earth](https://canglong.earth) (z500, t850, t2m, msl, tp at 1°).
  Latest run only; not drift-corrected (see Honest limits). Offline tests in `tests/test_canglong_offline.py`.

## 0.3.0 (2026-10-05)

**Two scales, one call.** Leads up to 15 days are *weather* (instantaneous fields at lead hours); beyond 15 days are
*S2S* (weekly means, week k = days 7(k-1)..7k after init).

* New simple API: `wp.forecast(model, variable, lead, init=...)` and `wp.compare(models, variable, lead, init=...)`
  returning a `Comparison` (`.table()`, `.ranking()`, `.plot()`, `.plot_maps()`, `.summary()`); `init="A..B"` averages
  scores over several inits. Old keyword calls (`lead_days=`, `lead_hours=`, `preset=`, `init=` as 2nd positional) still work.
* Lead strings: `48h`, `7d`, `15d`, `6w`, `45d`, `week3-4`, `w3`, `24,48,72`.
* Model catalog (`weatherpre/catalog.py`) drives routing, `weatherpre models`, and the README table.
* New hosted models: **NOAA GEFSv12** ensemble mean (0.5°, 35 d, 2020-09 → now), **NOAA CFSv2** (9 months, 2020 → now),
  **ECMWF extended range** ensemble mean (WeatherBench 2, 2016–2022), and S2S baselines **climatology** / **persistence**.
* S2S verification: weekly means vs ERA5 weekly means, RMSE + ACC (1990–2017 climatology), WeatherBench-X.
* Earth2Studio route rewritten and tested end-to-end (CPU, `Persistence`): AIFS v2, AIFS-ENS v2, Aurora 1.5,
  FourCastNet 3, Atlas, U-CAST, WeatherNext 2, GenCast-mini, SFNO, FengWu, FuXi-S2S, DLESyM, ACE2, plus any
  `"e2s:<ClassName>"`.
* New CLI: `weatherpre forecast MODEL [VAR] [LEAD]`, `weatherpre compare MODELS [VAR] [LEAD]`, `weatherpre models --scale s2s`.
  The old `compare --models ...` command is now `compare-wb2`.
* Fixed: interpreter crash at exit when eccodes was imported before PROJ.
* Tests (offline + opt-in live data), GitHub Actions CI, CONTRIBUTING, CITATION.

## 0.2.0
One-call `forecast()`, horizon comparison, publication-style maps, Aurora on HF ZeroGPU.
