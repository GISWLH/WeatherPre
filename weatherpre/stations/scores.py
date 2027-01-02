"""Aggregate native station reports and collocated forecasts on the same UTC slots."""

from collections import defaultdict

import numpy as np
import pandas as pd

from .archives import MODELS, horizon

THRESHOLDS = {"D": 0.1, "W": 0.1}  # mm, at least one measurable increment
BASE = "climatology"


def aggregate(values, var, observed=None):
    """Time × station -> station. Require all rainfall buckets and 75% of T/V slots."""
    if var == "P":
        return values.sum(axis=0)
    available = np.isfinite(observed if observed is not None else values)
    count = available.sum(axis=0)
    total = np.where(available, values, 0).sum(axis=0)
    return total / np.where(count >= 0.75 * len(values), count, np.nan)


def score(obs, pred, threshold=None):
    if threshold is None:
        return {"score": np.mean(np.abs(pred - obs))}
    yes, forecast = obs >= threshold, pred >= threshold
    hits = np.count_nonzero(yes & forecast)
    misses = np.count_nonzero(yes & ~forecast)
    false = np.count_nonzero(~yes & forecast)
    denominator = hits + misses + false
    return dict(score=hits / denominator if denominator else np.nan, threshold_mm=threshold, hits=hits, misses=misses, false_alarms=false)


def windows(plan, sites, obs, forecasts, climate):
    """One row per (station, origin, valid window), one column per model."""
    reports = {var: obs[var].unstack("STATION").reindex(columns=sites.index) for var in "TVP"}
    missing = np.full(len(sites), np.nan)
    groups = defaultdict(list)
    for init, scale, lead, start, end in plan:
        times = pd.date_range(start, end, freq="6h", inclusive="right")
        hours = (times - init) // pd.Timedelta(hours=1)
        models = {BASE: [climate[t] for t in times]}
        for name in (*MODELS, "aurora"):
            steps = forecasts.get((name, init), {})
            limit = 48 if name == "aurora" else horizon(name, init)
            if steps and hours[-1] <= limit:
                models[name] = [steps.get(h, {}) for h in hours]
        for var in reports:
            # GHCNh amounts end at the timestamp and span the preceding 24 hours.
            slots = times[3::4] if var == "P" else times
            raw = reports[var].reindex(slots).to_numpy()
            observed = aggregate(raw, var)
            keep = np.isfinite(observed)
            if not keep.any():
                continue
            frame = pd.DataFrame(dict(station=sites.index[keep], init=init, start=start, end=end, obs=observed[keep]))
            for name, steps in models.items():
                values = np.stack([step.get(var, missing) for step in steps])
                frame[name] = aggregate(values, var, raw)[keep]
            groups[scale, lead, var].append(frame)
    return {key: pd.concat(frames, ignore_index=True) for key, frames in groups.items()}


def common(frame, weekly_rain=False):
    """Keep a common main cohort. Pair scarce forecasts separately with the baseline."""
    models = [name for name in MODELS if name in frame and frame[name].notna().any()]
    main = [BASE, *models]
    extra = []
    target = max((frame[name].count() for name in models), default=0) / 2
    while len(main) > 2 and len(frame.dropna(subset=main)) < target:
        sparse = min(main[1:], key=lambda name: frame[name].count())
        main.remove(sparse)
        extra.append(sparse)
    paired = frame.dropna(subset=main)
    yield "main", main, paired
    # IFS at 06/18 ends at +144 h. Preserve stations reporting complete weeks
    # only at these hours in a second intersection of longer-range products.
    if weekly_rain and "ifs-hres" in main:
        longer = [name for name in main if name != "ifs-hres"]
        extended = frame.dropna(subset=longer)
        if set(extended.station) - set(paired.station):
            yield "extended", longer, extended
    for name in extra:
        yield name, [BASE, name], frame.dropna(subset=[BASE, name])
    if "aurora" in frame and frame.aurora.notna().any():
        paired = frame.dropna(subset=["aurora", BASE])
        members = [name for name in main if paired[name].notna().all()]
        yield "aurora", [*members, "aurora"], paired


def tables(groups):
    rows, coverage, samples = [], [], []
    for (scale, lead, var), frame in sorted(groups.items()):
        for group, models, paired in common(frame, weekly_rain=scale == "W" and var == "P"):
            if paired.empty:
                continue
            key = dict(scale=scale, lead=lead, variable=var, group=group)
            counts = dict(pairs=len(paired), stations=paired.station.nunique(), origins=paired.init.nunique())
            coverage.append(
                dict(
                    **key,
                    **counts,
                    candidates=len(frame),
                    models=" ".join(models),
                    init_first=paired.init.min(),
                    init_last=paired.init.max(),
                    valid_start=paired.start.min(),
                    valid_end=paired.end.max(),
                )
            )
            for (init, start, end), sub in paired.groupby(["init", "start", "end"]):
                samples.append(dict(**key, init=init, start=start, end=end, stations=" ".join(sub.station)))
            for name in models:
                threshold = THRESHOLDS[scale] if var == "P" else None
                result = score(paired.obs.to_numpy(), paired[name].to_numpy(), threshold)
                rows.append(dict(**key, model=name, metric={"T": "MAE_C", "V": "MAE_m_s", "P": "TS"}[var], **counts, **result))
    return {"scores": pd.DataFrame(rows), "coverage": pd.DataFrame(coverage), "samples": pd.DataFrame(samples)}


def by_continent(groups, sites):
    """Recompute intersections inside each region, never pool regional scores."""
    regional = defaultdict(dict)
    for key, frame in groups.items():
        for label, sub in frame.groupby(frame.station.map(sites.continent)):
            regional[label][key] = sub
    combined = defaultdict(list)
    for label, subset in sorted(regional.items()):
        for name, data in tables(subset).items():
            data.insert(0, "continent", label)
            combined[name].append(data)
    return {name: pd.concat(parts, ignore_index=True) for name, parts in combined.items()}
