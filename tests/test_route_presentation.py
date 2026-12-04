"""Regression checks for stop identities, recorded decisions and map overlays."""

from dataclasses import replace
from string import ascii_uppercase

import pytest

from src.demo_scenarios import LOCAL_START, TRAP, SCENARIOS
from src.maps import export_map, import_map, random_map, remove_location
from src.search import ANNEALING, BUDGET, FIRST, RESTART, STEEPEST, run_search
from src.tsp import Instance, distance_matrix, tour_length
from src.ui.decisions import candidate_for, decision
from src.visualization import route_figure, stop_name


def test_stop_names_at_maximum_size_and_route_specific_order():
    base = random_map(200, 17)
    instance = Instance(base.points, depot=27)
    stops = instance.stops
    alphabet = list(ascii_uppercase) + [a + b for a in ascii_uppercase for b in ascii_uppercase]
    names = alphabet[:199]
    assert len(set(names)) == 199 and names[-1] == "GQ"
    assert [stop_name(instance, i) for i in stops] == names

    starting, returned = stops, stops[::-1]
    for tour in (None, starting, returned):
        figure = route_figure(instance, tour)
        delivery, depot = figure.data[-2:]
        expected = names if tour is None else [f"{name} ({tour.index(i) + 1})" for i, name in zip(stops, names)]
        assert list(delivery.text) == expected
        assert list(depot.text) == ["Depot"]
    hidden = route_figure(instance, returned, labels="Labels hidden")
    delivery, depot = hidden.data[-2:]
    assert delivery.mode == "markers" and delivery.customdata[0] == "Stop A · Visit 199"
    assert depot.mode == "markers+text"
    assert list(route_figure(instance, returned, labels="Stop names only").data[-2].text) == names


@pytest.mark.parametrize("extension", ("json", "csv"))
def test_editing_names_and_existing_map_format(extension):
    original = random_map(5, 17)
    moved = Instance(original.points[:2] + ((70, 80),) + original.points[3:])
    assert [stop_name(moved, i) for i in moved.stops] == ["A", "B", "C", "D"]
    changed_depot = Instance(moved.points, depot=2)
    assert [stop_name(changed_depot, i) for i in range(5)] == ["A", "B", "Depot", "C", "D"]
    removed = remove_location(changed_depot, 1)
    assert [stop_name(removed, i) for i in range(4)] == ["A", "Depot", "B", "C"]
    imported = import_map(export_map(removed, extension).encode("utf-8"), extension)
    assert imported == removed and imported.points[imported.depot] == (70, 80)
    assert imported.stops == (0, 2, 3)


@pytest.mark.parametrize("operator", ("Swap", "2-opt"))
@pytest.mark.parametrize("trace", ("Detailed", "Sampled"))
def test_candidates_reconstructed_from_each_recorded_frame(operator, trace):
    settings = replace(SCENARIOS["C · A longer move helps"].settings, operator=operator,
                       budget=2_000, temperature=40, cooling=.998)
    matrix = distance_matrix(TRAP)
    hc = run_search(TRAP, LOCAL_START, STEEPEST, settings, trace)
    sa = run_search(TRAP, LOCAL_START, ANNEALING, settings, trace)
    seen = set()
    skipped_change = False
    for result in (hc, sa):
        for previous, frame in zip(result.frames, result.frames[1:]):
            candidate = candidate_for(frame, TRAP, matrix, operator)
            assert frame.best_distance == tour_length(matrix, TRAP.depot, frame.best)
            assert frame.best_distance <= previous.best_distance
            if frame.move is None:
                assert candidate is None
                continue
            seen.add(frame.event)
            actual_before = frame.before if frame.before is not None else frame.current
            i, j = frame.move
            expected = list(actual_before)
            if operator == "Swap":
                expected[i], expected[j] = expected[j], expected[i]
                assert candidate.affected == (actual_before[i], actual_before[j])
                assert "Exchange stops" in candidate.description
            else:
                expected[i:j + 1] = reversed(expected[i:j + 1])
                assert candidate.affected == actual_before[i:j + 1]
                assert "including both stops" in candidate.description
            for position in (i, j):
                assert f"{stop_name(TRAP, actual_before[position])} (position {position + 1})" in candidate.description
            assert candidate.before == actual_before and candidate.tour == tuple(expected)
            assert candidate.distance - candidate.before_distance == pytest.approx(frame.delta, abs=1e-10)
            if frame.before is None:
                assert frame.current == candidate.before != candidate.tour
                assert frame.current_distance == candidate.before_distance
                if frame.evaluation > previous.evaluation + 1 and previous.current != frame.current:
                    skipped_change = True
            else:
                assert frame.current == candidate.tour
                assert frame.current_distance == candidate.distance
    assert {"Inspected", "Rejected", "Accepted shorter", "Accepted longer"} <= seen
    if trace == "Sampled":
        assert not sa.trace_complete and skipped_change


@pytest.mark.parametrize("operator", ("Swap", "2-opt"))
def test_edge_overlays_preserve_current_route_and_mark_affected_stops(operator):
    scenario = SCENARIOS["C · A longer move helps"]
    settings = replace(scenario.settings, operator=operator)
    result = run_search(TRAP, LOCAL_START, ANNEALING, settings, "Detailed")
    for frame in (next(f for f in result.frames if f.event == event) for event in ("Rejected", "Accepted longer")):
        candidate = candidate_for(frame, TRAP, distance_matrix(TRAP), operator)
        proposed = frame.before is None
        figure = route_figure(TRAP, frame.current, proposed=candidate.tour if proposed else None,
                              before=frame.before, affected=candidate.affected, worse=not proposed)
        route, removed, added, marked, delivery, _ = figure.data
        assert tuple(zip(route.x, route.y)) == TRAP.route_points(frame.current)
        assert removed.name == ("Proposed removal" if proposed else "Removed by acceptance")
        assert added.name == ("Proposed addition" if proposed else "Added by acceptance")
        assert removed.line.dash == "dash" and removed.line.color != added.line.color
        assert tuple(zip(marked.x, marked.y)) == tuple(TRAP.points[i] for i in candidate.affected)
        assert list(delivery.text) == [f"{stop_name(TRAP, i)} ({frame.current.index(i) + 1})" for i in TRAP.stops]

        old_edges = {frozenset(pair) for pair in zip(TRAP.closed(candidate.before), TRAP.closed(candidate.before)[1:])}
        new_edges = {frozenset(pair) for pair in zip(TRAP.closed(candidate.tour), TRAP.closed(candidate.tour)[1:])}
        for trace, edges in ((removed, old_edges - new_edges), (added, new_edges - old_edges)):
            coordinates = tuple(zip(trace.x, trace.y))
            plotted = {frozenset(coordinates[i:i + 2]) for i in range(0, len(coordinates), 3)}
            assert plotted == {frozenset(TRAP.points[i] for i in edge) for edge in edges}


def test_hill_climbing_explanations_follow_the_active_method_and_boundaries():
    settings = replace(SCENARIOS["B · A local minimum"].settings, restart_variant=FIRST)
    result = run_search(TRAP, LOCAL_START, RESTART, settings, "Detailed")
    for frame in (next(f for f in result.frames if f.event == event)
                  for event in ("Inspected", "Accepted shorter", "Restart", "Local minimum")):
        label, _, explanation = decision(frame, result, settings)
        if frame.event in ("Inspected", "Accepted shorter"):
            assert "First-choice Hill Climbing" in explanation
        elif frame.event == "Restart":
            assert label == "Restarted search" and "best-so-far distance carries" in explanation
        else:
            assert label == "Local minimum reached"
    settings = replace(settings, budget=1)
    result = run_search(TRAP, LOCAL_START, STEEPEST, settings, "Detailed")
    assert decision(result.frames[-1], result, settings)[0] == BUDGET
