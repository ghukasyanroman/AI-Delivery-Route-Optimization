"""Run with python -m experiments.run. The default produces the complete benchmark."""

import argparse
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.experiments import BENCHMARK_SETTINGS, MASTER_SEED, map_suite, paired_summary, run_experiments, summarize
from src.search import STEEPEST


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--master-seed", type=int, default=MASTER_SEED)
    parser.add_argument("--budget", type=int, default=BENCHMARK_SETTINGS.budget)
    parser.add_argument("--neighborhood", choices=("2-opt", "Swap"), default=BENCHMARK_SETTINGS.operator)
    parser.add_argument("--quick", action="store_true", help="One map per size, two trials and at most 2,000 evaluations.")
    parser.add_argument("--plots", action="store_true", help="Save an offline interactive HTML report.")
    args = parser.parse_args()
    settings = replace(BENCHMARK_SETTINGS, operator=args.neighborhood, budget=args.budget)
    maps, trials = map_suite(args.master_seed), 10
    if args.quick:
        if args.output == Path("data"):
            parser.error("--quick requires a separate --output directory so it cannot replace the full results by default.")
        maps, trials = maps[::6], 2
        settings = replace(settings, budget=min(settings.budget, 2_000))
    started = perf_counter()
    results = run_experiments(
        maps, trials, settings, trial_master=args.master_seed + 1,
        on_map_done=lambda map_id: print(f"Completed map {map_id}", flush=True),
    )
    summary = summarize(results)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "benchmark.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    paired_summary(results, STEEPEST).to_csv(args.output / "paired_vs_steepest.csv", index=False)
    metadata = {
        "map_master_seed": args.master_seed, "trial_master_seed": args.master_seed + 1,
        "maps": len(maps), "trials_per_map": trials, "rows": len(results),
        "settings": asdict(settings), "timing": "One warm-up per method and map, followed by separate timed runs.",
        "python": platform.python_version(), "pandas": pd.__version__, "platform": platform.platform(),
        "elapsed_seconds": round(perf_counter() - started, 2),
    }
    (args.output / "methodology.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if args.plots:
        from src.visualization import benchmark_html
        (args.output / "benchmark_charts.html").write_text(benchmark_html(summary), encoding="utf-8")
    print(f"Wrote {len(results):,} measured runs to {args.output}.")


if __name__ == "__main__":
    main()
