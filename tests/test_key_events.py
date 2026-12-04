"""Check key-event selection against real complete and sampled searches."""

from bisect import bisect_left
from itertools import pairwise

import pytest

from src.initialization import initial_tour
from src.maps import random_map
from src.search import ANNEALING, FIRST, RESTART, STEEPEST, Settings, run_search
from src.tsp import Instance, distance_matrix
from src.ui.decisions import adjacent_key_events, decision, key_event_indices


@pytest.mark.parametrize("method,events", [
    (STEEPEST, {"Accepted shorter", "Local minimum"}),
    (FIRST, {"Accepted shorter", "Local minimum"}),
    (RESTART, {"Accepted shorter", "Local minimum", "Restart", "Search ended"}),
    (ANNEALING, {"Accepted shorter", "Accepted longer"}),
])
@pytest.mark.parametrize("mode", ("Detailed", "Sampled"))
def test_key_events_in_recorded_order(method, events, mode):
    instance = random_map(21, 30)
    matrix = distance_matrix(instance)
    start = initial_tour(instance, matrix, "Random", 19)
    settings = Settings(budget=900, cooling=.9998, restart_variant=FIRST)
    result = run_search(instance, start, method, settings, mode, matrix=matrix)
    assert result.trace_complete == (mode == "Detailed")

    ordinary_keys = events | {"Start", "Stop"}
    expected = [i for i, f in enumerate(result.frames) if f.event in ordinary_keys]
    if method == ANNEALING:
        first_rejection = next(i for i, f in enumerate(result.frames) if f.event == "Rejected")
        expected.insert(bisect_left(expected, first_rejection), first_rejection)
        assert any(result.frames[i].event == "Accepted longer" and result.frames[i].delta > 0 for i in expected)
    else:
        assert any(f.event == "Inspected" for f in result.frames)
    if method == RESTART:
        assert {result.frames[i].event for i in expected} >= {"Restart", "Search ended"}

    indices = key_event_indices(result)
    assert indices == tuple(expected)
    assert indices[0] == 0 and indices[-1] == len(result.frames) - 1
    for index in range(len(result.frames)):
        assert adjacent_key_events(indices, index) == (
            next((i for i in reversed(expected) if i < index), None),
            next((i for i in expected if i > index), None),
        )


def test_short_traces_and_equal_cost_moves():
    instance = Instance(((0, 0),) * 5)
    for budget in (0, 1):
        result = run_search(instance, instance.stops, ANNEALING, Settings(budget=budget), "Detailed")
        assert [frame.event for frame in result.frames[1:-1]] == ["Accepted equal"] * budget
        assert key_event_indices(result) == (0, budget + 1)
        assert adjacent_key_events(key_event_indices(result), 0) == (None, budget + 1)
        assert adjacent_key_events(key_event_indices(result), budget + 1) == (0, None)
    off = run_search(instance, instance.stops, ANNEALING, Settings(), "Off")
    assert adjacent_key_events(key_event_indices(off), 0) == (None, None)


def test_best_so_far_label_follows_the_recorded_transition():
    instance = random_map(21, 30)
    matrix = distance_matrix(instance)
    start = initial_tour(instance, matrix, "Random", 19)
    settings = Settings(budget=900, cooling=.9998, restart_variant=FIRST)
    result = run_search(instance, start, ANNEALING, settings, "Sampled", matrix=matrix)
    new_best = next(f for f in result.frames if f.event == "Accepted shorter" and f.current is f.best)
    after_omitted_best = next(
        f for previous, f in pairwise(result.frames)
        if f.event == "Accepted shorter" and f.best_distance < previous.best_distance and f.current is not f.best
    )
    assert "sets a new best-so-far" in decision(new_best, result, settings)[2]
    assert "sets a new best-so-far" not in decision(after_omitted_best, result, settings)[2]
