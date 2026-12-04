"""Metrics and statistical pairing, including the delivered benchmark."""

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from src import experiments
from src.experiments import BENCHMARK_SETTINGS, SIZES, map_suite, paired_summary, run_experiments, summarize
from src.metrics import gap_pct, hit_rate, improvement_pct, optimal_hit
from src.search import ALGORITHMS, ANNEALING, STEEPEST, Settings


def test_formulas_and_unavailable_metrics():
    assert improvement_pct(40, 30) == 25
    assert improvement_pct(0, 0) == 0
    assert gap_pct(110, 100) == 10
    assert gap_pct(100, None) is None
    assert gap_pct(0, 0) == 0
    assert gap_pct(1, 0) is None
    assert optimal_hit(100 + 1e-9, 100)
    assert optimal_hit(100.1, 100) is False
    assert optimal_hit(1, None) is None
    assert hit_rate([True, False, None, True, False]) == 50
    assert hit_rate([None]) is None


def test_positive_optimum_gap_is_independent_of_hit_tolerance():
    # A square of side 1e-9, traversed around the perimeter or with a crossing.
    optimum = 4e-9
    crossing = (2 + 2 * 2**0.5) * 1e-9
    assert optimal_hit(crossing, optimum)
    assert gap_pct(crossing, optimum) == pytest.approx(20.71067811865475)
    assert gap_pct(1e-10, 0.0) is None


def test_report_repeats_exact_start_and_seed_with_unavailable_large_metrics():
    maps = map_suite()
    assert maps == map_suite() and maps != map_suite(3)
    assert {size: sum(len(row.instance.points) == size for row in maps) for size in SIZES} == dict.fromkeys(SIZES, 6)
    sample = [maps[0], maps[-1]]
    settings = Settings(budget=140)
    a = run_experiments(sample, 3, settings)
    b = run_experiments(sample, 3, settings)
    pd.testing.assert_frame_equal(a.drop(columns="runtime_ms"), b.drop(columns="runtime_ms"))
    assert len(a) == 2 * 3 * 4
    assert a.groupby(["map_id", "trial"]).starting_tour.nunique().eq(1).all()
    assert a.groupby("map_id").starting_tour.nunique().eq(3).all()
    assert a.neighbor_evaluations.le(settings.budget).all()
    assert a.loc[a.map_size.eq(200), ["optimal_distance", "optimality_gap_pct", "optimal_hit"]].isna().all().all()
    assert a.loc[a.map_size.eq(10), "optimal_hit"].notna().all()
    assert a.loc[a.algorithm.ne(ANNEALING), "accepted_worse_moves"].isna().all()
    assert len(paired_summary(a, STEEPEST)) == 2 * 3


def test_recorded_timing_uses_second_trace_free_pass_after_warmup(monkeypatch):
    calls = []
    real_search = experiments.run_search

    def observed(instance, start, method, settings, trace="Off", **kwargs):
        assert trace == "Off"
        result = real_search(instance, start, method, settings, trace, **kwargs)
        calls.append((method, start, settings.seed))
        return replace(result, runtime_ms=float(len(calls)))

    monkeypatch.setattr(experiments, "run_search", observed)
    methods = (STEEPEST, ANNEALING)
    results = run_experiments(map_suite()[:1], 2, Settings(budget=10), methods=methods)
    assert calls[:2] == calls[2:4] == calls[4:6]  # warm-up, quality, timing
    assert calls[6:8] == calls[8:10]
    assert [c[0] for c in calls] == [*methods, *methods, *methods, *methods[::-1], *methods[::-1]]
    assert list(results.runtime_ms) == [5, 6, 10, 9]  # rows retain method order across trials


def test_full_benchmark_contains_1200_genuine_paired_rows():
    path = Path(__file__).resolve().parents[1] / "data"
    results = pd.read_csv(path / "benchmark.csv")
    meta = json.loads((path / "methodology.json").read_text())
    assert len(results) == meta["rows"] == 1200
    assert results.groupby("map_size").map_id.nunique().to_dict() == dict.fromkeys(SIZES, 6)
    assert results.groupby("map_id").trial.nunique().eq(10).all()
    assert results.groupby(["map_id", "trial"]).algorithm.nunique().eq(len(ALGORITHMS)).all()
    assert results.groupby(["map_id", "trial"]).starting_tour.nunique().eq(1).all()
    assert results.neighbor_evaluations.le(BENCHMARK_SETTINGS.budget).all()
    assert results.loc[results.map_size.gt(12), "optimality_gap_pct"].isna().all()
    assert results.loc[results.map_size.eq(10), "optimality_gap_pct"].notna().all()
    assert results.improvement_pct.ge(0).all()
    aggregate = summarize(results)
    shipped = pd.read_csv(path / "summary.csv")
    assert aggregate.shape == shipped.shape
    pd.testing.assert_series_equal(aggregate["mean"].astype(float), shipped["mean"], check_names=False)
    exact = aggregate[aggregate.metric.eq("optimal_hit_rate_pct")]
    assert exact.loc[exact.map_size.eq(10), "count"].eq(60).all()
    assert exact.loc[exact.map_size.ne(10), "mean"].isna().all()
