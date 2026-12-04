"""Behavior, replay fidelity and teaching scenarios."""

from dataclasses import replace
from itertools import pairwise
from math import dist, exp, fsum, isfinite
from random import Random

import pytest

from src import search
from src.demo_scenarios import SCENARIOS
from src.held_karp import held_karp
from src.initialization import initial_tour
from src.maps import BASIC, random_map
from src.neighborhoods import apply_move, moves, randomized, two_opt_delta
from src.search import ALGORITHMS, ANNEALING, BUDGET, FIRST, LOCAL, RESTART, STEEPEST, Settings, run_search, trace_frame_limit
from src.simulated_annealing import COOLED, acceptance_probability
from src.tsp import Instance, distance_matrix, tour_length
from src.visualization import route_figure


@pytest.mark.parametrize("method", [STEEPEST, FIRST])
def test_hill_climbing_is_monotonic_and_locally_minimal(method):
    matrix = distance_matrix(BASIC)
    start = initial_tour(BASIC, matrix, "Random", 23)
    settings = Settings(budget=490)
    result = run_search(BASIC, start, method, settings, "Detailed", matrix=matrix)
    assert result.termination == LOCAL
    assert result.distance < result.starting_distance
    accepted = [frame.current_distance for frame in result.frames if frame.event == "Accepted shorter"]
    assert len(accepted) == result.accepted
    assert all(after < before for before, after in zip([result.starting_distance, *accepted], accepted))
    assert all(two_opt_delta(matrix, BASIC.depot, result.tour, move) >= -1e-9
               for move in moves(len(start), "2-opt"))


def test_first_choice_takes_the_first_improvement_steepest_scans_all():
    matrix = distance_matrix(BASIC)
    start = initial_tour(BASIC, matrix, "Random", 23)
    unique = moves(len(start), "2-opt")
    settings = Settings(budget=320, seed=11)
    first = run_search(BASIC, start, FIRST, settings, "Detailed", matrix=matrix)
    steepest = run_search(BASIC, start, STEEPEST, settings, "Detailed", matrix=matrix)
    scores = [(move, two_opt_delta(matrix, BASIC.depot, start, move))
              for move in randomized(unique, Random(settings.seed))]
    location, (move, delta) = next((i, scored) for i, scored in enumerate(scores, 1) if scored[1] < -1e-9)
    action = next(f for f in first.frames if f.before is not None)
    assert action.move == move and action.evaluation == location
    assert action.delta == pytest.approx(delta)
    action = next(f for f in steepest.frames if f.before is not None)
    assert action.evaluation == len(unique)
    assert action.delta == pytest.approx(min(score for _, score in scores))
    assert action.delta < delta


@pytest.mark.parametrize("method", [STEEPEST, FIRST])
def test_hc_decisions_against_full_coordinate_scores(method, monkeypatch):
    instance = Instance(BASIC.points, depot=3)
    start = (6, 2, 4, 0, 5, 1, 7)
    examined = []
    score_delta = search.two_opt_delta

    def observe(matrix, depot, tour, move):
        i, j = move
        neighbor = tour[:i] + tuple(reversed(tour[i:j + 1])) + tour[j + 1:]
        examined.append(neighbor)
        return score_delta(matrix, depot, tour, move)

    def length(tour):
        return fsum(dist(instance.points[a], instance.points[b]) for a, b in pairwise((3, *tour, 3)))

    monkeypatch.setattr(search, "two_opt_delta", observe)
    result = run_search(instance, start, method, Settings(budget=480), "Detailed")
    assert result.termination == LOCAL
    # Both timed and traced executions must inspect the same candidates in order.
    assert examined[:result.evaluations] == examined[result.evaluations:]
    offset, current = 0, start
    for frame in result.frames:
        if frame.event not in ("Accepted shorter", "Local minimum"):
            continue
        scan = examined[offset:frame.evaluation]
        assert len(scan) == len(set(scan))
        full_scan = len(instance.points) * (len(instance.points) - 3) // 2
        if frame.event == "Local minimum":
            assert len(scan) == full_scan and all(length(n) >= length(current) - 1e-9 for n in scan)
        elif method == STEEPEST:
            assert len(scan) == full_scan and length(frame.current) < length(current)
            assert length(frame.current) == pytest.approx(min(map(length, scan)), abs=1e-9)
        else:
            assert frame.current == scan[-1] and length(frame.current) < length(current)
            assert all(length(n) >= length(current) - 1e-9 for n in scan[:-1])
        offset, current = frame.evaluation, frame.current
    assert offset == result.evaluations and current == result.tour


def test_steepest_budget_cannot_accept_during_partial_scan():
    start = initial_tour(BASIC, distance_matrix(BASIC), "Random", 23)
    result = run_search(BASIC, start, STEEPEST, Settings(budget=3), "Detailed")
    assert result.evaluations == 3 and result.accepted == 0 and result.tour == start
    assert result.termination == BUDGET


def test_trace_cost_excluded_from_reported_milliseconds(monkeypatch):
    # Two counter readings per pass. The replay deliberately takes much longer.
    readings = iter([1.0, 1.125, 2.0, 12.0])
    monkeypatch.setattr(search, "perf_counter", lambda: next(readings))
    result = run_search(BASIC, BASIC.stops, ANNEALING, Settings(budget=4), "Detailed")
    assert result.runtime_ms == 125 and result.frames


@pytest.mark.parametrize("variant", [STEEPEST, FIRST])
def test_restarts_respect_total_budget_and_keep_the_best(variant):
    start = initial_tour(BASIC, distance_matrix(BASIC), "Random", 23)
    settings = Settings(budget=400, restarts=3, restart_variant=variant)
    result = run_search(BASIC, start, RESTART, settings, "Detailed")
    assert result.frames[0].current == start
    assert len(result.restarts) == 4
    assert result.evaluations == sum(run.evaluations for run in result.restarts) <= settings.budget
    assert result.accepted == sum(run.accepted for run in result.restarts)
    assert result.distance == min(run.final_distance for run in result.restarts)
    assert result.restarts[result.best_run].final_distance == result.distance
    for frame in (f for f in result.frames if f.event == "Restart"):
        previous = result.frames[result.frames.index(frame) - 1]
        assert frame.current not in (previous.current, previous.current[::-1])
        assert frame.evaluation == previous.evaluation


def test_annealing_acceptance_equal_worse_and_temperature():
    assert acceptance_probability(-10, 1) == acceptance_probability(0, 1) == 1
    assert acceptance_probability(8, 4) == pytest.approx(exp(-2))
    assert acceptance_probability(8, 2) < acceptance_probability(8, 4)
    instance = Instance(((0, 0),) * 5)
    result = run_search(instance, instance.stops, ANNEALING, Settings(budget=10), "Detailed")
    assert result.accepted == 10 and result.accepted_worse == 0 and result.rejected == 0
    assert [f.event for f in result.frames[1:-1]] == ["Accepted equal"] * 10
    assert run_search(instance, instance.stops, ANNEALING, Settings(cooling=0.1)).termination == COOLED


def test_annealing_replay_matches_acceptance_and_geometric_cooling():
    matrix = distance_matrix(BASIC)
    settings = Settings(budget=220, seed=25, temperature=40, cooling=.988)
    start = initial_tour(BASIC, matrix, "Random", 23)
    first = run_search(BASIC, start, ANNEALING, settings, "Detailed", matrix=matrix)
    second = run_search(BASIC, start, ANNEALING, settings, "Detailed", matrix=matrix)
    assert replace(first, runtime_ms=0) == replace(second, runtime_ms=0)
    assert first.accepted_worse > 0 and first.rejected > 0
    assert first.evaluations == first.accepted + first.rejected
    prior = first.frames[0]
    for step in first.frames[1:-1]:
        assert step.temperature == pytest.approx(settings.temperature * settings.cooling ** (step.evaluation - 1))
        if step.event == "Rejected":
            assert step.current == prior.current and step.draw >= step.probability
        else:
            assert step.current == apply_move(prior.current, step.move, settings.operator)
            assert step.current_distance - prior.current_distance == pytest.approx(step.delta)
        if step.event == "Accepted longer":
            assert step.delta > 0 and step.draw < step.probability
        assert step.best_distance <= prior.best_distance
        prior = step
    assert first.distance == min(step.current_distance for step in first.frames)
    assert first.distance < first.final_current_distance


@pytest.mark.parametrize("size", [5, 10, 12, 25, 100, 200])
def test_supported_sizes_and_bounded_trace(size):
    instance = random_map(size, 22)
    matrix = distance_matrix(instance)
    start = initial_tour(instance, matrix, "Random", 19)
    settings = Settings(budget=max(800, size * 220), cooling=0.999, operator="Swap")
    for method in ALGORITHMS:
        result = run_search(instance, start, method, settings, "Detailed", matrix=matrix)
        instance.validate_tour(result.tour)
        assert result.distance == pytest.approx(tour_length(matrix, instance.depot, result.tour))
        assert result.evaluations <= settings.budget
        assert result.starting_distance >= result.distance
        assert isfinite(result.runtime_ms) and result.runtime_ms >= 0
        assert len(result.frames) <= trace_frame_limit("Detailed", len(start))
        assert result.frames[0].event == "Start" and result.frames[-1].event == "Stop"


def test_all_demo_scenarios_and_map_closure():
    verified = []
    for scenario in SCENARIOS.values():
        instance = scenario.instance
        matrix = distance_matrix(instance)
        start = scenario.fixed_start or initial_tour(instance, matrix, "Random", scenario.initial_seed)
        results = {
            method: run_search(instance, start, method, scenario.settings, "Detailed", matrix=matrix)
            for method in scenario.methods
        }
        assert all(result.initial == start for result in results.values())
        for result in results.values():
            instance.validate_tour(result.tour)
        traced = route_figure(instance, start)
        assert (traced.data[0].x[0], traced.data[0].y[0]) == (traced.data[0].x[-1], traced.data[0].y[-1])
        verified.append(results)
    a, b, c, d = verified
    assert all(r.distance < r.starting_distance for r in a.values())
    assert b[STEEPEST].termination == LOCAL and b[RESTART].distance < b[STEEPEST].distance
    assert c[STEEPEST].termination == LOCAL and c[STEEPEST].accepted == 0
    anneal = c[ANNEALING]
    assert next(f.evaluation for f in anneal.frames if f.event == "Accepted longer") == 2
    assert next(f.evaluation for f in anneal.frames if f.best_distance < anneal.starting_distance) == 3
    assert anneal.distance == pytest.approx(held_karp(SCENARIOS[next(k for k in SCENARIOS if k.startswith("C"))].instance).distance)
    assert len(d) == 4 and len({r.evaluations for r in d.values()}) > 1
