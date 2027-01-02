<!-- readme-visual-refresh:banner -->
![WeatherPre：30 个 AI / 数值模式，一次调用，统一的 xarray.Dataset，对 ERA5 评分（手绘头图）](assets/readme/header.svg)
<!-- /readme-visual-refresh:banner -->

**2026-10-19 预报宇宙更新：** [PBC、GenFocal、灰天鹅 ERF](docs/RESEARCH.md) 已纳入研究目录。`wp.load_research(...)` 默认使用作者官方代码与公开权重，`lite=True` 才加载独立实验实现；PBC 无通用预训练权重，使用官方历史数据拟合流程。

<div align="center">

# <img src="assets/logo.svg" width="44" align="absmiddle" alt=""> WeatherPre

**一行预报，一行对比。**<br>
天气尺度（≤ 15 天）与次季节–季节尺度（S2S，> 15 天）预报：30 个 AI / 数值模式（GraphCast、AIFS、Aurora、FourCastNet 3、GEFS、ECMWF 延伸期、CFSv2 …）+ 2 个基准，统一用 WeatherBench-X 对 ERA5 评分。

[English](README.md) · [中文](README_zh.md) · [示例](docs/EXAMPLES.md) · [调研](docs/SURVEY.md) · [GPU 路线](docs/GPU.md) · [贡献指南](CONTRIBUTING.md)

<img src="docs/img/quickstart_scores.png" width="100%" alt="2020 年 10 月 12 日起报的七个模型逐日 RMSE 和距平相关">

[第 1–6 周](docs/img/s2s_2020-10_scores.png) · [11 次起报的逐日平均评分](docs/img/daily_2020-10_12_scores.png) · [9 次起报的逐周平均评分](docs/img/s2s_2020-10_mean_scores.png)

</div>

```python
import weatherpre as wp

ds  = wp.forecast("graphcast", "z500", "7d", init="2020-10-03")            # 模型、变量、预报期 -> xarray
cmp = wp.compare(["canglong-r5.1", "fuxi", "ifs-ens", "gefs"], "t2m,tp", "15d",
                 init="2020-10-12", mean="daily")                           # 与上图同一天，选取部分模型和变量
cmp.ranking()                                                               # 对 ERA5 评分并排名
```

## ✨ 特点

* **输入 模型 × 变量 × 预报期，直接得到结果**：不用处理 GRIB、插值或各家 API，所有模型输出同名同单位的 `xarray.Dataset`。
* **两种尺度，一个接口**：`"48h"`、`"7d"`、`"15d"` → **天气尺度**（逐预报时效场）；`"6w"`、`"45d"`、`"week3-4"` → **S2S 尺度**（周平均与距平）。
* **内置精度对比**：`wp.compare(...)` 把所有模型放到同一网格，用 [WeatherBench-X](https://github.com/google-research/weatherbenchX) 计算面积加权 RMSE 与 ACC（过去用 ERA5，最近的循环用 IFS 分析场代替），可对多个起报时刻平均、自动排名和出图。
* **15 个模型 + 2 个基准无需 GPU**：直接读取 WeatherBench 2、ECMWF Open Data、NOAA 开放数据桶中的现成预报。GPU 模型（AIFS v2、Aurora 1.5、FourCastNet 3、Atlas、U-CAST、WeatherNext 2、FuXi-S2S …）通过 [NVIDIA Earth2Studio](https://github.com/NVIDIA/earth2studio) 或 HF ZeroGPU，**调用方式完全相同**。
* **不重复造轮子**：第三方模型的每条路线都封装官方产品或上游库；只有我们自己的 CAS-Canglong R5.1 网络放在本仓库（`weatherpre.canglong`）。

## 🚀 安装

```bash
pip install "weatherpre @ git+https://github.com/GISWLH/WeatherPre"      # Python >= 3.11
pip install "weatherpre[gpu] @ git+https://github.com/GISWLH/WeatherPre" "earth2studio[fcn3]"   # 可选：GPU 模型
pip install "weatherpre[canglong] @ git+https://github.com/GISWLH/WeatherPre"                    # 可选：自己运行 CAS-Canglong R5.1
```

## ⚡ 快速开始

```python
# 天气尺度（≤ 15 天）
ds = wp.forecast("aifs", "t2m", "15d")                                   # 最新一轮 ECMWF AIFS，0.25°
ds = wp.forecast("gefs", ["z500", "tp"], "48h", init="2020-10-03")       # NOAA GEFS 集合平均
ds = wp.forecast("e2s:FCN3", "t2m", "7d", init="2020-10-03")             # 任意 Earth2Studio 模型（GPU）

# S2S 尺度（> 15 天）：周平均，第 k 周 = 起报后第 7(k-1)..7k 天
s = wp.forecast("ifs-ext", "t2m", "6w", init="2020-10-01")               # ECMWF 延伸期，第 1–6 周
s = wp.forecast("cfsv2", "tp", "week3-4")                                # 最新 CFSv2，第 3–4 周
s = wp.forecast("canglong", "t2m", "6w")                                 # canglong.earth 上最新的 CAS-Canglong，第 1–6 周
s = wp.forecast("canglong-r5.1", "t2m", "6w", init="2020-10-01")         # CAS-Canglong R5.1：已发布的回报
wp.anomaly(s)                                                            # 相对 ERA5 1990–2017 周气候态的距平

# 精度对比（可对多个起报时刻平均）
cmp = wp.compare(["ifs-ext", "gefs", "cfsv2", "persistence", "climatology"], "t2m", "6w",
                 init="2020-10-01..2020-10-29")
cmp.table("acc"); cmp.ranking(); cmp.plot("scores.png"); cmp.plot_maps("week3.png", "t2m", 3)
```

```bash
weatherpre models --scale s2s
weatherpre forecast graphcast z500 7d --init 2020-10-03 --plot
weatherpre compare ifs-ext,gefs,cfsv2,climatology t2m 6w --init 2020-10-01
```

变量：`z500` [m]、`t850` [K]、`t2m` [K]、`msl` [hPa]、`tp` [mm，自起报累计；S2S 为 mm/day]。

## 📊 精度示例

<!-- S2S:START -->
**第 1–6 周的周平均预报与 ERA5 对比** · [2020 年 10 月 8 日](docs/img/s2s_2020-10_best_weekly.png) · [2020 年 10 月 12 日](docs/img/s2s_2020-10_scores.png)

<img src="docs/img/s2s_2020-10_scores.png" width="100%" alt="2020 年 10 月 12 日起报的逐周 RMSE 和距平相关">

<details>
<summary>示例起报日的选择方法</summary>

评分后，按 R5.1 在各时效可用预报模型中的周 RMSE 平均名次选择日期。逐日和逐周样本共有 4 个周一，其中 10 月 12 日与 19 日周平均名次相同，再按逐日平均名次选出 12 日。10 月 8 日的示例按相同的周评分标准从全部 9 次起报中选出。

</details>

**全部 9 次起报** · 2020 年 10 月每周一和周四。可直接读取的预报用以下命令计算。

```python
cmp = wp.compare(["canglong-r5.1", "ifs-ext", "gefs", "cfsv2", "persistence", "climatology"], "t2m,z500,tp", "6w", init="2020-10-01..2020-10-29")
```

[FuXi-S2S](https://zenodo.org/records/15718402) 由 [ONNX 回报脚本](scripts/fuxi_s2s_hindcast.py) 单独运行。每次 00 UTC 起报使用前两天的 ERA5 日平均场，先对 51 个成员取集合平均，再对 6 周的周平均场评分。逐日图使用另一套中期 FuXi 存档。用 `python scripts/comparison_figures.py` 可直接从公开分数重画这些图。

| t2m ACC（周平均距平） | 第1周 | 第2周 | 第3周 | 第4周 | 第5周 | 第6周 |
|---|---:|---:|---:|---:|---:|---:|
| **CAS-Canglong R5.1**（200 成员） | 0.88 | 0.66 | **0.51** | **0.47** | **0.50** | **0.47** |
| FuXi-S2S（51 成员） | 0.87 | 0.61 | 0.44 | 0.38 | 0.41 | 0.40 |
| ECMWF 延伸期，偏差订正 † | **0.90** | **0.73** | 0.49 | 0.45 | **0.50** | 0.44 |
| ECMWF 延伸期，原始（集合平均） | 0.84 | 0.64 | 0.41 | 0.36 | 0.41 | 0.41 |
| NOAA GEFS（集合平均，至 35 天） | 0.77 | 0.58 | 0.42 | 0.40 | 0.44 | – |
| NOAA CFSv2（成员 1） | 0.74 | 0.45 | 0.20 | 0.22 | 0.24 | 0.17 |
| ERA5 距平持续 | 0.54 | 0.37 | 0.37 | 0.27 | 0.22 | 0.24 |

| t2m RMSE [K] | 第1周 | 第2周 | 第3周 | 第4周 | 第5周 | 第6周 |
|---|---:|---:|---:|---:|---:|---:|
| **CAS-Canglong R5.1**（200 成员） | 0.71 | 1.35 | **1.62** | **1.74** | **1.78** | **1.91** |
| FuXi-S2S（51 成员） | 0.75 | 1.57 | 1.82 | 1.96 | 1.93 | 2.01 |
| ECMWF 延伸期，偏差订正 † | **0.58** | **1.21** | 1.66 | 1.78 | **1.78** | 1.96 |
| ECMWF 延伸期，原始（集合平均） | 0.89 | 1.41 | 1.81 | 1.95 | 1.94 | 2.04 |
| NOAA GEFS（集合平均，至 35 天） | 1.21 | 1.59 | 1.86 | 1.97 | 2.00 | – |
| NOAA CFSv2（成员 1） | 1.31 | 2.01 | 2.52 | 2.57 | 2.65 | 2.82 |
| ERA5 距平持续 | 1.83 | 2.16 | 2.19 | 2.39 | 2.52 | 2.58 |
| 气候态 | 1.89 | 1.91 | 1.97 | 2.04 | 2.10 | 2.22 |

| z500 ACC（周平均距平） | 第1周 | 第2周 | 第3周 | 第4周 | 第5周 | 第6周 |
|---|---:|---:|---:|---:|---:|---:|
| **CAS-Canglong R5.1**（200 成员） | 0.96 | 0.66 | **0.37** | **0.28** | **0.25** | **0.19** |
| FuXi-S2S（51 成员） | 0.94 | 0.61 | 0.31 | 0.22 | 0.21 | 0.16 |
| ECMWF 延伸期，偏差订正 † | **0.98** | **0.73** | 0.29 | 0.18 | 0.17 | 0.15 |
| ECMWF 延伸期，原始（集合平均） | 0.97 | **0.73** | 0.31 | 0.19 | 0.19 | **0.19** |
| NOAA GEFS（集合平均，至 35 天） | 0.97 | 0.69 | 0.29 | 0.09 | 0.12 | – |
| NOAA CFSv2（成员 1） | 0.94 | 0.38 | 0.02 | 0.08 | 0.00 | -0.02 |
| ERA5 距平持续 | 0.26 | 0.08 | 0.23 | 0.03 | -0.07 | -0.05 |

| tp ACC（周平均距平） | 第1周 | 第2周 | 第3周 | 第4周 | 第5周 | 第6周 |
|---|---:|---:|---:|---:|---:|---:|
| **CAS-Canglong R5.1**（200 成员） | 0.70 | 0.44 | **0.28** | **0.23** | 0.21 | 0.18 |
| FuXi-S2S（51 成员） | 0.69 | 0.41 | 0.22 | 0.21 | 0.21 | 0.17 |
| ECMWF 延伸期，偏差订正 † | **0.75** | **0.48** | **0.28** | **0.23** | **0.23** | **0.19** |
| ECMWF 延伸期，原始（集合平均） | 0.74 | 0.46 | 0.27 | 0.22 | 0.22 | **0.19** |
| NOAA GEFS（集合平均，至 35 天） | 0.71 | 0.44 | **0.28** | 0.20 | 0.19 | – |
| NOAA CFSv2（成员 1） | 0.53 | 0.21 | 0.12 | 0.11 | 0.09 | 0.07 |
| ERA5 距平持续 | 0.19 | 0.12 | 0.06 | 0.08 | 0.05 | 0.07 |

R5.1 的训练和调整只用到 2019 年为止的数据。† `ifs-ext` 返回原始预报；这一行扣除了 ECMWF 自身 2000–2019 年回报的平均误差（[`scripts/score_ifs_corrected.py`](scripts/score_ifs_corrected.py)）。

**R5.1 与 FuXi-S2S** · 汇总 9 次起报后，3 个变量、6 周共 18 项中，R5.1 的 RMSE 全部更低，ACC 有 17 项更高。FuXi-S2S 的第 5 周降水 ACC 略高（0.211 对 0.208）。两者集合规模不同，R5.1 的结果包含模型自带的偏差订正。

* **R5.1 第 1–2 周**：三个变量都落后于订正后的 ECMWF（t2m ACC 第 1 周 0.88 对 0.90，第 2 周 0.66 对 0.73）。
* **R5.1 第 3–6 周**：z500 ACC 每周在 9 次起报中有 6–8 次高于 ECMWF；t2m 和降水与之大致相当。R5.1 的 t2m 明显优于*原始* ECMWF，主要来自偏差：R5.1 自带偏差订正，原始预报没有。
* 第 3 周起，最好的 RMSE 也只略低于气候态。GEFS 和 CFSv2 未做偏差订正。

9 次预报的时段相互重叠，起报日期只覆盖一个月。R5.1 与 FuXi-S2S 均从 ERA5 起报，又用 ERA5 验证。ECMWF 和 NOAA 从各自的分析场起报。周尺度 RMSE 先对各次起报的均方误差取平均，再开方。ACC 直接平均。[平均分数](results/examples/s2s_2020-10_scores.csv) · [逐次起报](results/examples/s2s_2020-10_scores_per_init.csv) · [ECMWF 订正](results/examples/s2s_2020-10_scores_ifs_corrected.csv)

两张周评分图均采用未订正的 ECMWF 预报。下方的气温地图单独展示 10 月 1 日起报的例子。

<img src="docs/img/s2s_2020-10_mean_scores.png" width="100%" alt="9 次起报的周平均预报评分">
<img src="docs/img/s2s_2020-10-01_week3_t2m.png" width="100%" alt="2020 年 10 月 15–21 日第 3 周的 2 米气温相对 ERA5 1990–2017 年气候态的距平">
<!-- S2S:END -->

**第 1–15 天的日平均预报与 ERA5 对比，1.5° 网格** · 2020 年 10 月 5 日至 12 月 14 日每周一

下图和表格按天分别平均全部 11 次起报的 RMSE 和 ACC。页首图展示单次选出的预报。

<img src="docs/img/daily_2020-10_12_scores.png" width="100%" alt="11 次起报的逐日预报平均评分">

| RMSE | 降水 第 3 天 [mm/day] | 第 10 天 | 第 15 天 | t2m 第 3 天 [K] | 第 10 天 | 第 15 天 | z500 第 3 天 [m] | 第 10 天 | 第 15 天 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CAS-Canglong R5.1**（200 成员） | 4.31 | 5.72 | 5.67 | 0.83 | 1.92 | **2.24** | 18.1 | 63.0 | 74.3 |
| IFS ENS 平均 | 3.93 | **5.66** | **5.66** | 0.80 | **1.78** | 2.27 | 8.1 | **53.9** | 73.0 |
| FuXi | 3.73 | 5.83 | 5.84 | 0.60 | 1.85 | 2.35 | **7.5** | 54.8 | **71.5** |
| GEFS 平均 | 4.30 | 5.88 | 5.85 | 1.30 | 2.04 | 2.37 | 13.7 | 59.4 | 74.1 |
| GraphCast | **3.49** | 6.12 | – | **0.57** | 2.06 | – | **7.5** | 60.6 | – |
| Pangu-Weather | – | – | – | 0.69 | 2.27 | – | 8.0 | 67.5 | – |
| IFS HRES | 4.35 | 7.00 | – | 0.83 | 2.20 | – | 8.1 | 68.6 | – |

* **降水是 R5.1 最强的一项。** 从第 8 天起，RMSE 仅次于 IFS ENS 平均。按第 11–15 天平均，11 次起报全部好于 FuXi 和 GEFS，与 IFS ENS 持平（11 次中 5 次领先）。
* **气温在第二周追上来。** t2m 在第 13–14 天排第二，第 15 天排第一，领先幅度不大。
* **第一周 R5.1 并不领先**；z500 和海平面气压到第 15 天仍落后于 FuXi 和 IFS ENS。它面向周尺度，从起报前两天的日平均场起报，没有用到 00Z 分析场。

集合平均（R5.1、IFS ENS、GEFS）在较长时效的误差小于单次预报，部分原因是平均带来的平滑。所有模型都取 00、06、12、18 UTC 的平均（降水为 24 小时总量），都未做偏差订正。起报日在评分之前就已确定；FuXi 存档到 12 月中旬为止，所以原计划的最后两次起报（12 月 21 日和 28 日）只列在逐次分数文件中，加上它们结论不变。[平均分数](results/examples/2020-10_12_daily_scores.csv) · [每个起报日](results/examples/2020-10_12_daily_scores_per_init.csv) · [2020-10-03 单次起报的 12 小时分数](results/examples/2020-10-03_quickstart_scores.csv)。

更多（2020-10-03 起报的未来 48 小时 / 一周 / 15 天、最新实时循环）：[docs/EXAMPLES.md](docs/EXAMPLES.md)。

<img src="docs/img/quickstart_z500_maps.png" width="100%" alt="2020 年 10 月 3 日起报的第 5 天 500 hPa 位势高度预报">

## 🗂️ 模型列表

✅ hosted = 无需 GPU · 🟡 GPU = Earth2Studio / HF ZeroGPU · ⛔ = 无开放途径。`weatherpre models --all` 打印同一张表。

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

## ⚠️ 局限

* 各存档覆盖不同：WeatherBench 2 预报为 1.5°、多为 2018–2022；ECMWF Open Data 仅保留约 4 天；GEFSv12 自 2020-09-23 起、00Z 可到 35 天；CFSv2（成员 1）未做偏差订正，S2S 距平含模式气候漂移（如高原地区）。
* 其他原生网格的模型先平滑到 WB2 1.5° 网格再评分，模型间公平，但与 WB2 的守恒插值不完全相同。
* GPU 路线已用 Earth2Studio 的 `Persistence` 模型在 CPU 上端到端测试；大模型需要 CUDA GPU，部分权重为非商用许可。
* `canglong` 只提供 canglong.earth 上最新的一次运行（无存档），暂时无法对 ERA5 评分（`canglong-r5.1` 有可评分的回报）；且未做漂移订正：2026-10-08 起报的一次运行中，60°N 以北面积平均 2 m 气温比 ERA5 1990–2017 周气候态第 1 周高 5 K、第 6 周高 14 K，而 60°S–60°N 保持在 ±1 K 以内。其高纬 `wp.anomaly()` 应视为模式漂移。

## 📚 引用与许可

代码 Apache-2.0（[CITATION.cff](CITATION.cff)）。数据与权重遵循各自条款：ECMWF Open Data CC-BY-4.0、NOAA 公有领域、ERA5 / WeatherBench 2 按 Copernicus 与 WB2 条款。

<!-- readme-visual-refresh:artwork-source -->
可编辑的 Excalidraw 原图：[头图](assets/readme/header.excalidraw) · [Logo](assets/logo.excalidraw)
<!-- /readme-visual-refresh:artwork-source -->

## 近实时真实气象站检验

截至 **2027-01-02 06 UTC**，最近 30 天有 **241 个中国站点**进入至少一项配对（208 个 WMO 编号、33 个机场编号）。实况来自 NOAA GHCNh，最近几天的气温和风速由 Iowa Environmental Mesonet 存档的机场 METAR 补充。国家站身份和全国覆盖率尚未核实。[来源、模型覆盖与复现方法](docs/station-models.md)

按 UTC 抽取 00、06、12、18 时起报，在原生网格上双线性插值到站。每个要素、时效和组内使用相同的站点、起报与有效窗。气温和风速按共同的六小时时次取均值，至少报齐 75%，再计算 MAE。先合成同一时刻的 10 米风速再平均，站报风的平均时长与模式瞬时风有差异。

日、周均以累计 **≥0.1 mm** 判雨，取可测的一个 0.1 mm 增量。保留原始预报，降水须报齐 100%。TS = 命中 /（命中 + 漏报 + 空报），分母为零记缺测。

### 日尺度 D1–D15

2026-11-21 至 2027-01-01 起报，每 24 小时一段。主组各时效的站点–起报配对数为降水 78–472、气温 269–564、风速 249–544。IFS HRES 的 D7、D14 降水交集较小，单列在 CSV。气温右图为 ZeroGPU 上 Aurora 的独立配对，2026-12-31 00 UTC 起报，D1、D2 各 26 站。

![逐日降水 TS、2 米气温 MAE 和 10 米风速 MAE](results/stations/D.png)

### 周尺度 W1–W6

2026-10-31 至 2026-12-24 起报，按连续、不重叠的 7 天分段。气温和风速各有 24 站，每周分别为 240–287、239–273 对。GEFS 到 W5，CFSv2 的气温和风速到 W6，瞬时降水率未计入累计量。

**周降水主组仅 4 站**，每周 14–24 对，全部有雨且均命中，TS 曲线重合，无法区分模型。W6 降水仅有气候态。CSV 中的扩展组去掉部分起报不足一周的 IFS HRES，W1、W2 可配到 5 站。

![逐周降水 TS、2 米气温 MAE 和 10 米风速 MAE](results/stations/W.png)

用 Python 3.12 和环境变量 `HF_TOKEN` 更新（只读公开存档可省略 `--aurora`）。

```bash
python -m weatherpre.stations --aurora
```

[评分 CSV](results/stations/scores.csv) · [样本覆盖](results/stations/coverage.csv) · [逐次配对](results/stations/samples.csv) · [站点坐标](results/stations/stations.csv) · [起报与缺档](results/stations/cycles.csv)

### 七大洲站点检验

同一观测窗口按洲独立配对，共 **293 站**进入至少一项评分。站点按地理格网和报文可用性选取，未使用模型误差筛站。表中站数统计各洲全部要素和时效的并集。北美洲用 NOAA USCRN 逐时实测补充降水。

| 大洲 | 配对站 | 日尺度 | 周尺度 |
| --- | ---: | --- | --- |
| 非洲 | 32 | [D1–D15](results/continents/africa-D.png) | [W1–W6](results/continents/africa-W.png) |
| 南极洲 | 23 | [D1–D15](results/continents/antarctica-D.png) | [W1–W6](results/continents/antarctica-W.png) |
| 亚洲 | 80 | [D1–D15](results/continents/asia-D.png) | [W1–W6](results/continents/asia-W.png) |
| 欧洲 | 36 | [D1–D15](results/continents/europe-D.png) | [W1–W6](results/continents/europe-W.png) |
| 北美洲 | 62 | [D1–D15](results/continents/north-america-D.png) | [W1–W6](results/continents/north-america-W.png) |
| 大洋洲 | 36 | [D1–D15](results/continents/oceania-D.png) | [W1–W6](results/continents/oceania-W.png) |
| 南美洲 | 24 | [D1–D15](results/continents/south-america-D.png) | [W1–W6](results/continents/south-america-W.png) |

周降水 W1、W2 主组在非洲和南极洲各仅 1 站，北美洲有 18 站。W6 降水只剩气候态。部分较短或缺档的资料在独立组配对，详见覆盖表。

**Canglong R5.1** 的公开历史回报始于 2020 年，使用名义起报后才发布的 ERA5。线上 **R5.1-SR** 版本的 200 成员均值于 2026-12-29 15:34 UTC 发布，当时 W1 已开始。已归档 W2–W6 的 327 站气温和降水预报。当前没有发布后才开始、且实况已完整覆盖的周窗口，最早待检验窗口 W2 于 2027-01-07 00 UTC 结束。

```bash
python -m weatherpre.stations --continents --aurora --archive-r51-sr
```

[评分](results/continents/scores.csv) · [覆盖](results/continents/coverage.csv) · [配对样本](results/continents/samples.csv) · [站点](results/continents/stations.csv) · [R5.1-SR 发布记录](results/continents/r51-sr.csv) · [站点预报](results/continents/r51-sr-stations.csv)
