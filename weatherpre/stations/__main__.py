"""Refresh the rolling station comparison from the repository root."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .archives import download, required, window_plan
from .fields import aurora, cached_fields, climatology
from .observations import complete_rain_weeks, observations
from .plots import plot
from .scores import tables, windows


def update(now, days, include_aurora, output):
    sites, obs, cutoff = observations(now, days)
    plan = list(window_plan(cutoff, days, complete_rain_weeks(obs)))
    print(f"{len(sites)} candidate sites, cutoff {cutoff} UTC")
    cycles = required(plan)
    download(cycles)
    climate = climatology(plan, sites)
    forecasts, inventory = {}, []
    for (model, init), hours in cycles.items():
        steps, process = cached_fields(model, init, hours, sites)
        forecasts[model, init] = steps
        inventory.append(
            dict(
                model=model,
                init=init,
                process=process,
                requested=len(hours),
                available=len(steps),
                missing_hours=" ".join(map(str, sorted(hours - steps.keys()))),
            )
        )
    if include_aurora:
        init = (cutoff - pd.Timedelta(days=2)).normalize()
        steps = aurora(init, sites)
        forecasts["aurora", init] = steps
        inventory.append(dict(model="aurora", init=init, process="finetuned", requested=8, available=len(steps)))
    results = tables(windows(plan, sites, obs, forecasts, climate))
    results["cycles"] = pd.DataFrame(inventory)
    used = set(" ".join(results["samples"].stations).split())
    results["stations"] = sites.loc[sorted(used)].reset_index()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        for name, frame in results.items():
            frame.to_csv(staging / f"{name}.csv", index=False, float_format="%.9g", date_format="%Y-%m-%dT%HZ")
        for scale in ("D", "W"):
            plot(staging, scale)
        for path in staging.iterdir():
            path.replace(output / path.name)
    print(f"{len(used)} matched sites, results in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", help="UTC observation ceiling, e.g. 2027-01-02T06Z")
    parser.add_argument("--days", type=int, default=30, help="valid-window history (minimum 10 days)")
    parser.add_argument("--aurora", action="store_true", help="include the latest two-day HF ZeroGPU hindcast")
    parser.add_argument("--output", type=Path, default=Path("results/stations"))
    args = parser.parse_args()
    if args.days < 10:
        parser.error("the three-day sampling schedule needs at least 10 days to cover every week")
    now = pd.to_datetime(args.as_of, utc=True) if args.as_of else pd.Timestamp.now("UTC")
    update(now.tz_localize(None).floor("6h"), args.days, args.aurora, args.output)
