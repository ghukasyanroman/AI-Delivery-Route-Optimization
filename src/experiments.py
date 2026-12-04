"""Pairing, repeated trials and aggregation shared by the CLI and Streamlit."""

import json
from dataclasses import dataclass, replace
from random import Random
from typing import Callable, Iterable

import pandas as pd

from .held_karp import EXACT_LIMIT, held_karp
from .initialization import initial_tour
from .maps import random_map
from .metrics import gap_pct, improvement_pct, optimal_hit
from .search import ALGORITHMS, ANNEALING, RESTART, Settings, run_search
from .tsp import Instance, distance_matrix

SIZES = (10, 25, 50, 100, 200)
MASTER_SEED = 246346
BENCHMARK_SETTINGS = Settings(budget=80_000, temperature=28, cooling=0.9998, minimum_temperature=0.02)
SUMMARY_METRICS = {
    "final_distance": "Final distance",
    "improvement_pct": "Improvement (%)",
    "runtime_ms": "Runtime (ms)",
    "neighbor_evaluations": "Neighbor evaluations",
    "optimality_gap_pct": "Gap to optimum (%)",
    "optimal_hit_rate_pct": "Optimal-hit rate (%)",
}


@dataclass(frozen=True, slots=True)
class ExperimentMap:
    id: str
    seed: int | None
    instance: Instance


def map_suite(master: int = MASTER_SEED) -> tuple[ExperimentMap, ...]:
    rng = Random(master)
    maps = []
    for size in SIZES:
        for index in range(1, 7):
            seed = rng.getrandbits(32)
            maps.append(ExperimentMap(f"{size}-{index:02}", seed, random_map(size, seed)))
    return tuple(maps)


def algorithm_parameters(settings: Settings, method: str) -> dict:
    values = {"budget": settings.budget, "search_seed": settings.seed}
    if method == RESTART:
        values.update(restarts=settings.restarts, variant=settings.restart_variant)
    elif method == ANNEALING:
        values.update(
            temperature=settings.temperature, cooling=settings.cooling,
            minimum_temperature=settings.minimum_temperature,
        )
    return values


def run_experiments(
    maps: Iterable[ExperimentMap],
    trials: int,
    settings: Settings = BENCHMARK_SETTINGS,
    *,
    methods: tuple[str, ...] = ALGORITHMS,
    trial_master: int = MASTER_SEED + 1,
    separate_timing: bool = True,
    on_map_done: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    if not 1 <= trials <= 100 or not methods or len(set(methods)) != len(methods):
        raise ValueError("Choose 1–100 trials and distinct search methods.")
    if any(method not in ALGORITHMS for method in methods):
        raise ValueError("Choose supported search methods.")
    rng = Random(trial_master)
    rows = []
    for item in maps:
        instance = item.instance
        size = len(instance.points)
        matrix = distance_matrix(instance)
        optimum = held_karp(instance, matrix).distance if size <= EXACT_LIMIT else None
        seeds = [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(trials)]
        first_seed, first_search_seed = seeds[0]
        warmup = initial_tour(instance, matrix, "Random", first_seed)
        for method in methods:
            run_search(instance, warmup, method, replace(settings, seed=first_search_seed), matrix=matrix)
        for trial, (initial_seed, search_seed) in enumerate(seeds, 1):
            start = initial_tour(instance, matrix, "Random", initial_seed)
            parameters = replace(settings, seed=search_seed)
            # Rotate execution order to distribute position effects among methods.
            offset = (trial - 1) % len(methods)
            ordered = methods[offset:] + methods[:offset]
            results = {
                method: run_search(instance, start, method, parameters, matrix=matrix)
                for method in ordered
            }
            timing = {
                method: run_search(instance, start, method, parameters, matrix=matrix)
                for method in ordered
            } if separate_timing else results
            for method in methods:
                result, measured = results[method], timing[method]
                if (result.tour, result.evaluations) != (measured.tour, measured.evaluations):
                    raise RuntimeError("The quality and timing runs produced different search results.")
                rows.append({
                    "map_id": item.id, "map_seed": item.seed, "map_size": size, "trial": trial,
                    "trial_seed": initial_seed, "search_seed": search_seed, "algorithm": method,
                    "neighborhood": settings.operator, "initialization": "Random",
                    "starting_tour": json.dumps(start, separators=(",", ":")),
                    "final_tour": json.dumps(result.tour, separators=(",", ":")),
                    "starting_distance": result.starting_distance, "final_distance": result.distance,
                    "improvement_pct": improvement_pct(result.starting_distance, result.distance),
                    "runtime_ms": measured.runtime_ms, "neighbor_evaluations": result.evaluations,
                    "accepted_moves": result.accepted, "accepted_worse_moves": result.accepted_worse,
                    "rejected_moves": result.rejected, "optimal_distance": optimum,
                    "optimality_gap_pct": gap_pct(result.distance, optimum),
                    "optimal_hit": optimal_hit(result.distance, optimum),
                    "termination_reason": result.termination,
                    "algorithm_parameters": json.dumps(algorithm_parameters(parameters, method), sort_keys=True),
                })
        if on_map_done:
            on_map_done(item.id)
    if not rows:
        raise ValueError("Add at least one experiment map.")
    return pd.DataFrame(rows).astype({"map_seed": "Int64", "optimal_hit": "boolean"})


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    keys = ["map_size", "algorithm"]
    groups = results.groupby(keys, sort=True)
    stats = []
    for metric in SUMMARY_METRICS:
        if metric == "optimal_hit_rate_pct":
            values = results.assign(hit=results["optimal_hit"].astype("boolean").astype("Float64") * 100)
            count_and_rate = values.groupby(keys, sort=True)["hit"].agg(["count", "mean"]).reset_index()
            stats.append(count_and_rate.assign(metric=metric, std=None, min=None, max=None))
        else:
            aggregate = groups[metric].agg(["count", "mean", "std", "min", "max"]).reset_index()
            stats.append(aggregate.assign(metric=metric))
    measurements = {"mean": "Float64", "std": "Float64", "min": "Float64", "max": "Float64"}
    return pd.concat([table.astype(measurements) for table in stats], ignore_index=True)[
        [*keys, "metric", "count", "mean", "std", "min", "max"]
    ]


def paired_summary(results: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Compare final distances within each exact map/trial pair before averaging."""
    paired = results.pivot(index=["map_size", "map_id", "trial"], columns="algorithm", values="final_distance")
    differences = paired.drop(columns=reference).subtract(paired[reference], axis=0)
    differences.columns.name = "algorithm"
    return (
        differences.stack().rename("distance_difference").reset_index()
        .groupby(["map_size", "algorithm"])["distance_difference"]
        .agg(["count", "mean", "std", "min", "max"]).reset_index()
    )
