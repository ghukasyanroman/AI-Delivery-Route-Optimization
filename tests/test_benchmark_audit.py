"""Check the shipped observations against the protocol without importing the application."""

import csv
import json
from itertools import pairwise, permutations
from math import ceil, dist, fsum, isclose, isfinite, log
from pathlib import Path
from random import Random
from statistics import mean, stdev

import pytest


DATA = Path(__file__).resolve().parents[1] / "data"
SIZES = (10, 25, 50, 100, 200)
METHODS = ("Steepest HC", "First-choice HC", "Random-restart HC", "Simulated Annealing")
METRICS = ("final_distance", "improvement_pct", "runtime_ms", "neighbor_evaluations",
           "optimality_gap_pct", "optimal_hit_rate_pct")


def read_rows(filename):
    with (DATA / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def closed_length(edges, order):
    return fsum(edges[a][b] for a, b in pairwise((0, *order, 0)))


def check_route_metrics(row, edges, start, optimum):
    saved_start = json.loads(row["starting_tour"])
    assert all(type(i) is int for i in saved_start) and saved_start == start
    final = json.loads(row["final_tour"])
    assert all(type(i) is int for i in final) and sorted(final) == list(range(1, len(edges)))
    starting, length = closed_length(edges, start), closed_length(edges, final)
    assert float(row["starting_distance"]) == pytest.approx(starting, abs=1e-9)
    assert float(row["final_distance"]) == pytest.approx(length, abs=1e-9)
    improvement = 100 * (starting - length) / starting
    assert float(row["improvement_pct"]) == pytest.approx(improvement, abs=1e-10)
    if optimum is None:
        assert row["optimal_distance"] == row["optimality_gap_pct"] == row["optimal_hit"] == ""
    else:
        gap = 100 * (length - optimum) / optimum
        assert float(row["optimal_distance"]) == pytest.approx(optimum, abs=1e-9)
        assert float(row["optimality_gap_pct"]) == pytest.approx(gap, abs=1e-10)
        assert row["optimal_hit"] == str(isclose(length, optimum, rel_tol=1e-9, abs_tol=1e-8))


def check_effort(row, search_seed):
    params = {"budget": 80000, "search_seed": search_seed}
    evaluated, accepted = int(row["neighbor_evaluations"]), int(row["accepted_moves"])
    runtime = float(row["runtime_ms"])
    assert isfinite(runtime) and runtime > 0
    assert 0 <= accepted <= evaluated <= 80000
    if row["algorithm"] == "Simulated Annealing":
        params.update(temperature=28, cooling=0.9998, minimum_temperature=0.02)
        assert evaluated == ceil(log(0.02 / 28) / log(0.9998))
        assert accepted + float(row["rejected_moves"]) == evaluated
        assert 0 <= float(row["accepted_worse_moves"]) <= accepted
        reason = "Minimum temperature reached"
    else:
        assert row["accepted_worse_moves"] == row["rejected_moves"] == ""
        reason = "Local minimum"
        if row["algorithm"] == "Random-restart HC":
            params.update(restarts=3, variant="Steepest HC")
            reason = "Configured searches completed"
        if evaluated == 80000:
            reason = "Evaluation budget reached"
    assert row["termination_reason"] == reason
    assert json.loads(row["algorithm_parameters"]) == params


def test_raw_seeded_maps_tours_distances_and_exact_references():
    raw = read_rows("benchmark.csv")
    rows = {(r["map_id"], int(r["trial"]), r["algorithm"]): r for r in raw}
    assert len(raw) == len(rows) == 1200
    meta = json.loads((DATA / "methodology.json").read_text())
    assert (meta["maps"], meta["trials_per_map"], meta["rows"]) == (30, 10, 1200)
    assert (meta["map_master_seed"], meta["trial_master_seed"]) == (246346, 246347)
    assert meta["settings"] == dict(operator="2-opt", budget=80000, seed=11, restarts=3,
                                    restart_variant=METHODS[0], temperature=28, cooling=0.9998,
                                    minimum_temperature=0.02)
    map_rng, trial_rng = Random(246346), Random(246347)
    distinct_maps = set()
    for size in SIZES:
        stops = list(range(1, size))
        for number in range(1, 7):
            map_id = f"{size}-{number:02}"
            map_seed = map_rng.getrandbits(32)
            rng = Random(map_seed)
            points = tuple((round(5 + 90 * rng.random(), 2), round(5 + 90 * rng.random(), 2))
                           for _ in range(size))
            distinct_maps.add(points)
            edges = [[dist(a, b) for b in points] for a in points]
            optimum = None
            if size == 10:
                # Every symmetric closed tour has one orientation with first stop < last.
                optimum = min(closed_length(edges, route) for route in permutations(stops)
                              if route[0] < route[-1])
            starts = set()
            for trial in range(1, 11):
                initial_seed, search_seed = trial_rng.getrandbits(32), trial_rng.getrandbits(32)
                start = stops.copy()
                Random(initial_seed).shuffle(start)
                starts.add(tuple(start))
                for method in METHODS:
                    r = rows[map_id, trial, method]
                    assert (int(r["map_size"]), int(r["map_seed"])) == (size, map_seed)
                    assert (int(r["trial_seed"]), int(r["search_seed"])) == (initial_seed, search_seed)
                    assert (r["neighborhood"], r["initialization"]) == ("2-opt", "Random")
                    check_route_metrics(r, edges, start, optimum)
                    check_effort(r, search_seed)
            assert len(starts) == 10, map_id
    assert len(distinct_maps) == 30


def check_statistics(row, values, rate=False):
    assert int(row["count"]) == len(values)
    if values:
        assert float(row["mean"]) == pytest.approx(mean(values), rel=1e-10, abs=1e-10)
    else:
        assert row["mean"] == ""
    for name, statistic in (("std", stdev), ("min", min), ("max", max)):
        if values and not rate:
            assert float(row[name]) == pytest.approx(statistic(values), rel=1e-10, abs=1e-10)
        else:
            assert row[name] == ""


def test_all_summary_statistics_and_within_trial_differences():
    raw = read_rows("benchmark.csv")
    summary = read_rows("summary.csv")
    paired = read_rows("paired_vs_steepest.csv")
    summaries = {(int(r["map_size"]), r["algorithm"], r["metric"]): r for r in summary}
    differences = {(int(r["map_size"]), r["algorithm"]): r for r in paired}
    assert len(summary) == len(summaries) == 120
    assert len(paired) == len(differences) == 15
    baseline = {(r["map_id"], r["trial"]): float(r["final_distance"])
                for r in raw if r["algorithm"] == METHODS[0]}
    for size in SIZES:
        for method in METHODS:
            group = [r for r in raw if int(r["map_size"]) == size and r["algorithm"] == method]
            for metric in METRICS:
                rate = metric == "optimal_hit_rate_pct"
                if rate:
                    values = [100 * (r["optimal_hit"] == "True") for r in group if r["optimal_hit"]]
                else:
                    values = [float(r[metric]) for r in group if r[metric]]
                check_statistics(summaries[size, method, metric], values, rate)
            if method != METHODS[0]:
                values = [float(r["final_distance"]) - baseline[r["map_id"], r["trial"]] for r in group]
                check_statistics(differences[size, method], values)
