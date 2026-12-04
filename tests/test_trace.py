"""Cover trace accuracy, adaptive sampling and memory limits independently of the UI."""

from dataclasses import replace
from itertools import pairwise

import pytest

from src import search
from src.demo_scenarios import LOCAL_START, TRAP
from src.initialization import initial_tour
from src.maps import random_map
from src.search import (
    ALGORITHMS, ANNEALING, FIRST, NO_NEIGHBORS, RESTART, STEEPEST, Settings, run_search, trace_frame_limit,
)
from src.tsp import Instance, distance_matrix, tour_length


@pytest.mark.parametrize("method", ALGORITHMS)
@pytest.mark.parametrize("operator", ("Swap", "2-opt"))
def test_short_trajectory_keeps_detail_as_budget_increases(method, operator):
    settings = Settings(operator=operator, budget=220, seed=40, cooling=.94, temperature=12, restarts=1)
    reference = run_search(TRAP, LOCAL_START, method, settings, "Detailed")
    assert reference.evaluations < settings.budget and reference.trace_complete
    for budget in (2_200, 22_000, 80_000):
        result = run_search(TRAP, LOCAL_START, method, replace(settings, budget=budget), "Detailed")
        assert replace(result, runtime_ms=0) == replace(reference, runtime_ms=0)


@pytest.mark.parametrize("method,variant", [
    (STEEPEST, STEEPEST), (FIRST, FIRST), (RESTART, STEEPEST), (RESTART, FIRST), (ANNEALING, STEEPEST),
])
@pytest.mark.parametrize("operator,scorer", (("Swap", "swap_delta"), ("2-opt", "two_opt_delta")))
def test_complete_trace_matches_scored_candidates_and_sampled_is_a_subsequence(monkeypatch, method, variant, operator, scorer):
    instance = random_map(21, 30)
    matrix = distance_matrix(instance)
    start = initial_tour(instance, matrix, "Random", 19)
    settings = Settings(operator=operator, budget=900, restart_variant=variant, cooling=.9998)
    actual = []
    score = getattr(search, scorer)

    def observe(matrix, depot, route, move):
        delta = score(matrix, depot, route, move)
        actual.append((route, move, delta))
        return delta

    monkeypatch.setattr(search, scorer, observe)
    complete = run_search(instance, start, method, settings, "Detailed", matrix=matrix)
    assert complete.trace_complete is True
    assert len(actual) == 2 * complete.evaluations
    assert actual[:complete.evaluations] == actual[complete.evaluations:]
    full_scan = method == STEEPEST or (method == RESTART and variant == STEEPEST)
    proposals = [
        f for f in complete.frames if f.move is not None and not (full_scan and f.event == "Accepted shorter")
    ]
    assert [f.evaluation for f in proposals] == list(range(1, complete.evaluations + 1))
    assert [(f.before or f.current, f.move, f.delta) for f in proposals] == actual[:complete.evaluations]
    if full_scan:
        for previous, decision in pairwise(complete.frames):
            if decision.event in ("Accepted shorter", "Local minimum"):
                assert previous.event == "Inspected" and previous.evaluation == decision.evaluation
                assert previous.current == (decision.before or decision.current)

    sampled = run_search(instance, start, method, settings, "Sampled", matrix=matrix)
    off = run_search(instance, start, method, settings, "Off", matrix=matrix)
    assert off.frames == () and off.stride is None and off.trace_complete is None and off.decision_window is None
    for result in (sampled, complete):
        assert replace(result, runtime_ms=off.runtime_ms, frames=(), stride=None, trace_complete=None,
                       decision_window=None) == off
    event_order = iter(complete.frames)
    for kept in sampled.frames:
        assert kept in event_order
    assert sampled.trace_complete == (sampled.frames == complete.frames)
    if complete.evaluations > 250:
        assert len(sampled.frames) < len(complete.frames)


@pytest.mark.parametrize("mode", ("Sampled", "Detailed"))
def test_long_runs_keep_boundaries_and_decisions_within_the_route_size_cap(mode):
    instance = random_map(200, 22)
    matrix = distance_matrix(instance)
    start = initial_tour(instance, matrix, "Random", 19)
    settings = Settings(budget=80_000, restarts=20, temperature=28, cooling=.9998, minimum_temperature=.02)
    for method in ALGORITHMS:
        result = run_search(instance, start, method, settings, mode, matrix=matrix)
        frames = result.frames
        assert result.trace_complete is False
        assert len(frames) <= trace_frame_limit(mode, len(start))
        assert (frames[0].event, frames[0].evaluation, frames[0].current) == ("Start", 0, start)
        assert (frames[-1].event, frames[-1].evaluation, frames[-1].current, frames[-1].best) == (
            "Stop", result.evaluations, result.final_current, result.tour,
        )
        assert all(a.evaluation <= b.evaluation and a.best_distance >= b.best_distance for a, b in pairwise(frames))
        assert all(f.best_distance == tour_length(matrix, instance.depot, f.best) for f in frames)
        assert len({(f.evaluation, f.event, f.restart) for f in frames}) == len(frames)
        proposals = [f for f in frames if f.move is not None]
        assert proposals[0].evaluation == 1 and proposals[-1].evaluation == result.evaluations
        thirds = {min(2, (f.evaluation - 1) * 3 // result.evaluations) for f in proposals}
        assert thirds == {0, 1, 2}
        if method == RESTART:
            assert [(f.restart, f.evaluation) for f in frames if f.event == "Restart"] == [
                (r.index, r.first_evaluation) for r in result.restarts[1:]
            ]
            assert [(f.restart, f.evaluation) for f in frames if f.event == "Search ended"] == [
                (r.index, r.first_evaluation + r.evaluations) for r in result.restarts
            ]
        if method == ANNEALING:
            assert {"Accepted shorter", "Accepted longer", "Rejected"} <= {f.event for f in proposals}
            assert any(a.event == "Accepted longer" and b.event == "Accepted shorter" and a.current == b.before
                       for a, b in pairwise(proposals))
            assert all(a.temperature > b.temperature for a, b in pairwise(proposals))


@pytest.mark.parametrize("method", ALGORITHMS)
def test_empty_and_single_evaluation_traces(method):
    no_neighbors = Instance(((0, 0),))
    for instance, budget in ((no_neighbors, 80_000), (TRAP, 0), (TRAP, 1)):
        for mode in ("Sampled", "Detailed"):
            result = run_search(instance, instance.stops, method, Settings(budget=budget), mode)
            assert result.trace_complete is True
            expected = 0 if instance == no_neighbors else budget
            assert result.evaluations == expected
            assert [f.evaluation for f in result.frames if f.move is not None] == list(range(1, expected + 1))
            assert result.frames[0].event == "Start" and result.frames[-1].event == "Stop"
            if instance == no_neighbors:
                assert result.termination == NO_NEIGHBORS


def test_sampled_equal_cost_decisions_are_retained():
    instance = Instance(((0, 0),) * 5)
    settings = Settings(budget=80_000, cooling=.9999)
    result = run_search(instance, instance.stops, ANNEALING, settings, "Sampled")
    assert not result.trace_complete
    assert len(result.frames) <= trace_frame_limit("Sampled", len(instance.stops))
    decisions = result.frames[1:-1]
    assert {f.event for f in decisions} == {"Accepted equal"}
    assert decisions[0].evaluation == 1 and decisions[-1].evaluation == result.evaluations


def test_large_map_can_keep_every_candidate_when_annealing_cools_early():
    instance = random_map(200, 22)
    result = run_search(instance, instance.stops, ANNEALING,
                        Settings(budget=80_000, cooling=.94), "Detailed")
    assert 0 < result.evaluations < 220
    assert result.trace_complete is True and result.stride == 1
    assert result.decision_window is None
    assert len(result.frames) == result.evaluations + 2
    assert trace_frame_limit("Sampled", 199) == 512
    assert trace_frame_limit("Detailed", 199) == 1_724


def test_sampling_metadata_matches_recorder(monkeypatch):
    instance = random_map(21, 30)
    captured = []

    class RecordingRecorder(search.TraceRecorder):
        def __init__(self, mode, timed):
            super().__init__(mode, timed)
            captured.append(self)

    monkeypatch.setattr(search, "TraceRecorder", RecordingRecorder)
    for mode in ("Sampled", "Detailed"):
        result = run_search(instance, instance.stops, ANNEALING, Settings(budget=3_200, cooling=.9998), mode)
        recorder = captured[-1]
        assert not result.trace_complete and result.stride == recorder.stride > 1
        assert result.decision_window == recorder.window_size > 1
