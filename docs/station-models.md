# Station verification coverage · 站点检验模型覆盖

Inventory from [catalog](../weatherpre/catalog.py), [registry](../weatherpre/registry.py)
and [adapters](../weatherpre/adapters). T = 2 m temperature, V = 10 m u/v, P = accumulated
precipitation. Fields refer to the indicated product, including extra fields read directly
from the same GRIBs. 4× = 00/06/12/18 UTC. Maxima are product limits before the D15/W6
cap. A step size alone gives no verified maximum. See the [actual matched samples](../results/stations/coverage.csv).

## Daily · 日尺度

|Model|Fields|Cycles|Horizon|History and execution|
|---|---|---|---|---|
|gfs, aigfs|T V P|4×|16 d|NOAA operational S3, from 2022 / April 2026 respectively|
|ifs-hres|T V P|4×|15 d, 6 d at 06/18|ECMWF Open Data on GCS, also WB2 HRES 2016–22|
|aifs-single|T V P|4×|15 d|ECMWF Open Data on GCS, including 06/18|
|gefs|T V P|4×|35 d at 00, 16 d otherwise|NOAA GEFSv12 archive from Sep 2020, geavg|
|cfsv2|T V|4×|9 months|NOAA archive from 2020, member 01. PRATE marked instantaneous|
|climatology|T V P|4×|unlimited|WB2 1990–2019 hourly climatology sampled every 6 h|
|aurora|T|4× subject to IFS availability|6 h steps|ZeroGPU finetuned hindcast, rolling IFS window, cache locally|
|graphcast / pangu|T V P / T V|00/12|10 d|WB2 2019–21 / 2018–22|
|fuxi / gencast / ifs-ens|T V P|WB2 stored cycles|15 d|WB2 2020 / 2020 / 2018–22, latter two ensemble means|
|neuralgcm / neuralgcm-ens|—|WB2 stored cycles|15 d|WB2 2020 has no target surface fields|
|canglong-r5.1|T P|fixed dates|15 d hosted, 42 d locally|14 HF hindcasts Oct–Dec 2020, 200 members|
|weathernext|unverified|restricted|15 d|allow-list|

## Weekly · 周尺度

|Model|Fields|Cycles|Full weeks|History and execution|
|---|---|---|---|---|
|gfs, aigfs, aifs-single|T V P|4×|2|Same archives as daily, aggregate six-hour fields|
|ifs-hres|T V P|00/12|2|06/18 end before W1|
|gefs|T V P|4×|5 at 00, 2 otherwise|NOAA geavg, no control substitution|
|cfsv2|T V|4×|≥6|NOAA member 01|
|climatology|T V P|4×|≥6|Same 6 h baseline as daily to align all cycles|
|persistence|T P|00|≥6|WB2 previous-week ERA5 anomaly ends Jan 2023|
|ifs-ext|T P|Mon/Thu 00|6|WB2 2016–22 weekly ensemble means labelled by window start|
|canglong|T P|release dependent|6|Latest release only. Dec 24–30 W1, Dec 31–Jan 6 W2. [Published Dec 29](https://canglong.earth/forecast-releases/canglong-20261224-20270203-20261229T153100Z/manifest.json) using delayed ERA5T through Dec 23, unavailable at nominal Dec 24 origin|
|canglong-r5.1|T P|fixed dates|6|9 HF starts in Oct 2020, reruns require timely initial states|
|graphcast, pangu / fuxi, gencast, ifs-ens|daily fields above|stored cycles|1 / 2|Historical only|
|aurora|T|IFS cycles|unverified|Requires 28 steps per week and cached runs|

## GPU and research routes · 推理接口与缺口

The [Space](https://huggingface.co/spaces/LonghaoWang/weatherai-graphcast-smoke)
at a6d3bbe exposes /weatherpre_aurora with IFS or older WB2 initial states,
8 × 6 h per 120 s GPU call. Its /research_gpu has no input arguments.
The following Earth2Studio routes need CUDA, individual extras, checkpoints and
model-specific initial conditions. The current Space lacks a dated forecast endpoint
for them. The adapter selects T and/or P at runtime from output_coords and omits
V. Fields, peak memory and maximum feasible rollout are unverified here.

|Daily / weekly candidates|Step or range|Initialization and history|
|---|---|---|
|aifs2, aifs2-ens, AIFSENS|6 h / model dependent|IFS, no dated v2 rollout archive wired|
|aurora-1.5, fcn3, atlas, weathernext2, sfno, fengwu|6 h|on demand, GFS or historical ARCO|
|ucast, gencast-mini|12 h|on demand, GFS or historical ARCO|
|fuxi-s2s|1 d to 42 d|on demand, requires daily inputs|
|dlesym, ace2|6 h to seasonal or longer|coupled states / forcings required|
|GraphCastSmall, GraphCastOperational, Pangu6/24, FuXi, WeatherNext2CyclonesMini|model dependent|alternate GPU routes, no recent hosted runs in registry|

ARCO reanalysis published after initialization cannot supply time-safe inputs here.
PBC calibrates, GenFocal downscales and translocation diagnoses an existing forecast.

## Reproduction · 复现

Use Python 3.12 from the repository root with the project and HF extra installed.
The first download uses several GB. The update reuses local GRIB messages, station
slices and Aurora output under `data/station`. Re-run after an interruption.

```sh
python -m pip install -e '.[hf]' 'xarray<2026' 'zarr<3'
python -m weatherpre.stations --aurora
```

Supply `HF_TOKEN` through the environment for a new GPU run. Omit `--aurora` for
public archives alone. Add `--as-of 2027-01-02T06Z` for the first observation ceiling.
This bounds valid time, including when files are subsequently revised. Exact replay
depends on preserving the local data and the two-day Aurora cache after the IFS
inputs expire. The optional `--output` selects a different result directory.

### Continent panels · 分洲抽样

```sh
python -m weatherpre.stations --continents --aurora --archive-r51-sr --as-of 2027-01-02T06Z
```

Omit `--as-of` for a rolling update. The [fixed panel](../weatherpre/stations/panel.py)
contains 340 GHCNh IDs selected before scoring from the 2026 inventory.
Within each region, keep one site per occupied 10° × 10° cell among the
countries sampled, using annual files above 400,000 bytes. Prioritize IDs
with M in position three, then larger files and ascending ID. The regions
follow reporting countries, splitting Russia at 60°E, assigning sites south
of 60°S to Antarctica and low-latitude US Pacific islands to Oceania.
The sample favors frequent reports. Coverage varies with element, lead and
region. All intersections and scores are recomputed within each continent.
The sampling weights do not represent land area or population.

IEM fills recent reports for ICAO IDs in this panel. North America had no
usable 24 h precipitation reports in the sampled GHCNh files. The fixed
supplement adds 19 USCRN gauges, including one overlapping WBAN identifier.
Each right-closed 24 h sum requires 24 distinct hourly P_CALC values ≥0 mm.
Missing or negative entries invalidate the sum. [NOAA hourly documentation](https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/README.txt)

The continental weekly schedule uses the daily calendar below, excluding
the extra 72 h, and adds the first complete rain week in each region
regardless of amount. This bounds downloads where gauges supply four
rolling totals per day. Only 00 UTC cycles are retained beyond W2.
The [regional results](../results/continents) use the same CSV fields as the
China run with a continent column on scores, samples, sites and coverage.
The shared cycle log applies to all regions. Gaps in the plots include
zero-denominator TS and leads without eligible observations.

### CAS-Canglong R5.1 and R5.1-SR · 起报与发布

The 1.5° R5.1 historical forecasts use ERA5 daily means through the day
before nominal initialization. The published dates fall outside the current
verification period and the ERA5 inputs were released after nominal origin.
[Hindcast dates](https://huggingface.co/LonghaoWang/CAS-Canglong-R5.1/blob/main/hindcast/index.json) · [Model and inputs](https://huggingface.co/LonghaoWang/CAS-Canglong-R5.1)

`--archive-r51-sr` saves the latest 1° R5.1-SR weekly temperature and
precipitation from canglong.earth in `data/station/canglong` on each run.
Preserve this directory across updates to retain superseded releases.
The [release inventory](../results/continents/r51-sr.csv) records the
publication instant and the exclusive UTC end of each native week.
The December 24 run used delayed ERA5T for December 22–23. It was published
December 29, after W1 began. Only weeks beginning at or after publication
enter the [station forecast table](../results/continents/r51-sr-stations.csv).

The [separate as-issued scores](../results/continents/r51-sr-scores.csv)
require the full week inside the observation period. Use all 28 temperature
reports at 00/06/12/18 UTC on the seven calendar dates because a native
weekly mean cannot be resampled to missing slots. Sum seven complete daily
rain amounts ending at 00 UTC and multiply the forecast rate in mm/day by
seven. The 200-member mean includes the product's native corrections.
Weekly wind components cannot provide a mean of instantaneous wind speeds.
Lead labels refer to the product's nominal start. These scores are separate
from the nominal-cycle comparison. There were zero eligible weeks at the
first cutoff, with W2 ending January 7 at 00 UTC.

### Station reports · 实况

- NOAA NCEI GHCNh v1.1 China files (CH), including WMO identifiers (CHM) and
  ICAO identifiers (CHI). These are reported site measurements. National-network
  membership and completeness of the national inventory are unknown. The source
  supplies time, coordinates, element-level QC and measurement flags. [Documentation](https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcnh_DOCUMENTATION.pdf) · [CC0 and attribution](https://registry.opendata.aws/noaa-ghcnh/)
- Iowa Environmental Mesonet (IEM) routine Chinese airport METARs supplement
  temperature and sustained wind after the last GHCNh timestamp. The last three
  days are queried, using UTC, °C and knots × 1852/3600. IEM reports receive local
  checks only. [Archive](https://mesonet.agron.iastate.edu/request/download.phtml) · [Public domain](https://mesonet.agron.iastate.edu/disclaimer.php)
- Retain exact six-hour UTC times, blank or good (1) GHCNh flags, T in
  [−90, 60] °C, V in [0, 100] m/s, P in [0, 2000] mm. Discard stations moving
  over 0.05° in either coordinate. Collapse exact site and time duplicates,
  prefer a WMO ID for equal coordinates and drop conflicting elements.
  The cutoff is the last slot with at least one station reporting all four
  slots of T or V in the preceding 24 h. Each element has its own coverage.
- Four or 28 right-end samples approximate a day or week. Require 3/4 or 21/28
  T or V observations and forecasts at every retained time. Wind is speed,
  excluding gusts. Interpolate simultaneous forecast components first, then
  compute their norm before temporal averaging. Station winds are reported
  sustained values, forecast winds are instantaneous. Exact averaging duration,
  exposure and sensor heights at individual sites are unverified. These are
  nominal 2 m and 10 m comparisons, with no elevation adjustment.
- Use reported 24 h precipitation ending at the window boundary or seven
  consecutive daily boundaries. Accept unflagged amounts and measured traces
  (T, below resolution, counted as dry). Require every observed and forecast
  bucket. A daily or weekly total ≥0.1 mm means at least one measurable
  0.1 mm increment over the entire window. Apply this to both sides without
  filtering drizzle. Pool hits, misses and false alarms over station–origin
  pairs. TS = hits / (hits + misses + false alarms), undefined for zero
  denominator. MAE weights each pair equally.

### Forecast provenance and sampling · 预报来源与配对

The operational products use the producing centres' original initializations.
The [cycle log](../results/stations/cycles.csv) records product, nominal UTC
origin, GRIB generating process ID, requested and recovered steps, and gaps.
Process IDs identify the archived product, with exact executable revisions
unavailable. GFS, AIGFS, ECMWF IFS and AIFS use single forecasts. GEFS uses
the published mean fields (speed of mean wind), CFSv2 uses member 01.
Credit ECMWF Open Data (CC BY 4.0) and NOAA Open Data Dissemination.
The WB2 ERA5 1990–2019 climatology baseline uses day of year and UTC hour.
The Aurora finetuned hindcast uses IFS step-zero fields at t−6 h and t, then
eight autoregressive steps. Forecast inputs end at the origin. No later
analysis or station measurement drives a rollout. Operational cycle labels
refer to nominal analysis times, with dissemination latency.

Interpolate to reported coordinates bilinearly on each native grid. Convert
K to °C, m of water to mm and kg/m² to mm. Use native six-hour APCP buckets
or difference consecutive since-origin totals. Reject negative differences,
missing boundaries and unsupported intervals. Do not integrate instantaneous
CFSv2 PRATE. All windows are (start, end] UTC. Dn ends at +24n h and Wn
at +168n h. The earliest origin considered is 35 days before the 30-day
valid interval, allowing complete W6 verification.

To bound downloads, sample 00 UTC every third date and a rotating 06/12/18
every fifth date for daily windows, plus all recent cycles within 72 h.
Weekly windows use the same third-date 00 UTC schedule plus ends with seven
complete reports at any station, independent of amount (00 only beyond W2).
The calendar uses Python date ordinals. Overlapping valid periods across
origins and nearby stations yield correlated samples.

Within each scale, variable and lead, take the intersection by station,
origin and valid window. If it retains fewer than half the pairs of the
widest operational model, split off the sparsest product against climatology
until the remaining intersection meets that threshold or only one product
remains. For weekly rain, if excluding IFS HRES recovers additional stations,
the extended group recomputes the common sample for the remaining products.
IFS HRES ends before W1 on 06/18 cycles. The two-day Aurora group includes
other models complete on its pairs.
The figures show the main group and Aurora separately. Read scores within
groups only. The [sample log](../results/stations/samples.csv) lists exact
paired station IDs and times, [site table](../results/stations/stations.csv)
gives coordinates, and [coverage](../results/stations/coverage.csv) includes
eligible observed pairs before intersection (candidates).
