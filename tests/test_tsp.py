"""Model, move math, map exchange and exact-reference tests."""

import itertools
from math import dist, fsum
from random import Random

import pytest

from src.held_karp import held_karp
from src.initialization import initial_tour
from src.maps import BASIC, MAX_MAP_BYTES, export_map, import_map, random_map, remove_location
from src.neighborhoods import apply_move, moves, neighbors, randomized, swap_delta, two_opt_delta
from src.tsp import Instance, distance_matrix, euclidean, tour_length


def test_square_and_return_edge_with_nonzero_depot():
    instance = Instance(((0, 0), (1, 0), (1, 1), (0, 1)), depot=2)
    tour = (3, 0, 1)
    assert euclidean((0, 0), (3, 4)) == 5
    assert tour_length(distance_matrix(instance), instance.depot, tour) == 4
    assert instance.closed(tour) == (2, 3, 0, 1, 2)
    assert instance.route_points(tour)[0] == instance.route_points(tour)[-1] == (1, 1)


@pytest.mark.parametrize("tour", [(1, 1, 3), (0, 1, 2), (1, 2), (1, 2, 9), (True, 2, 3), (1.0, 2, 3)])
def test_invalid_permutation(tour):
    with pytest.raises(ValueError):
        Instance(((0, 0),) * 4).validate_tour(tour)


def test_duplicate_coordinates_remain_distinct_visits():
    instance = Instance(((0, 0), (0, 0), (3, 4), (3, 4), (0, 0)))
    matrix = distance_matrix(instance)
    tour = initial_tour(instance, matrix, "Nearest Neighbor", 0)
    assert tour == (1, 4, 2, 3)
    assert tour_length(matrix, instance.depot, tour) == 10
    assert held_karp(instance).distance == 10


def test_start_strategies_and_ties():
    instance = Instance(((0, 1), (1, 0), (0, 0), (2, 0), (3, 1)), depot=2)
    matrix = distance_matrix(instance)
    assert initial_tour(instance, matrix, "Nearest Neighbor", 22) == (0, 1, 3, 4)
    start = initial_tour(instance, matrix, "Random", 17)
    assert start == initial_tour(instance, matrix, "Random", 17)
    instance.validate_tour(start)


def test_specific_moves_and_return_constraints():
    tour = (1, 2, 3, 4, 5)
    assert apply_move(tour, (1, 4), "Swap") == (1, 5, 3, 4, 2)
    assert apply_move(tour, (0, 3), "2-opt") == (4, 3, 2, 1, 5)
    assert not moves(1, "Swap")
    assert not moves(2, "Swap")
    assert not moves(2, "2-opt")


@pytest.mark.parametrize("operator,delta", [("Swap", swap_delta), ("2-opt", two_opt_delta)])
@pytest.mark.parametrize("size", [3, 4, 5, 6, 12, 200])
def test_neighbors_unique_and_delta_matches_full_recalculation(operator, delta, size):
    generated = random_map(max(5, size), 19)
    instance = Instance(generated.points[:size], depot=size - 1)
    matrix = distance_matrix(instance)
    start = initial_tour(instance, matrix, "Random", 2)
    distance = tour_length(matrix, instance.depot, start)
    moveset = moves(len(start), operator)
    assert set(randomized(moveset, Random(1))) == set(moveset)
    assert len(tuple(randomized(moveset, Random(1)))) == len(moveset)
    # At 200 locations test a distributed sample plus depot-adjacent moves.
    sample = moveset if size < 200 else (*moveset[::199], moveset[-1])
    canonical = set()
    for item in sample:
        tour = apply_move(start, item, operator)
        instance.validate_tour(tour)
        candidate = min(tour, tour[::-1])
        assert candidate != min(start, start[::-1])
        assert candidate not in canonical
        canonical.add(candidate)
        applied = tour_length(matrix, instance.depot, tour) - distance
        assert delta(matrix, instance.depot, start, item) == pytest.approx(applied, abs=1e-9)
    if size < 200:
        assert len(list(neighbors(start, operator))) == len(moveset)


@pytest.mark.parametrize("size,depot", [(1, 0), (2, 1), (3, 0), (5, 3), (7, 1), (8, 4)])
def test_held_karp_matches_brute_force(size, depot):
    instance = Instance(random_map(max(size, 5), 1).points[:size], depot)
    matrix = distance_matrix(instance)
    result = held_karp(instance, matrix)
    expected = min(tour_length(matrix, depot, order) for order in itertools.permutations(instance.stops))
    instance.validate_tour(result.tour)
    assert result.distance == pytest.approx(expected, abs=1e-10)


def test_held_karp_upper_limit():
    instance = random_map(12, 98)
    exact = held_karp(instance)
    instance.validate_tour(exact.tour)
    with pytest.raises(ValueError, match="12"):
        held_karp(random_map(13, 98))


@pytest.mark.parametrize("size", [4, 5, 6, 7])
@pytest.mark.parametrize("operator", ["Swap", "2-opt"])
def test_move_set_equals_independent_cycle_definition(size, operator):
    instance = Instance(BASIC.points[:size], depot=2)
    start = tuple(reversed(instance.stops))

    def edges(tour):
        return {tuple(sorted(edge)) for edge in itertools.pairwise((2, *tour, 2))}

    def length(tour):
        return fsum(dist(instance.points[a], instance.points[b]) for a, b in edges(tour))

    original = edges(start)
    expected = set()
    for candidate in itertools.permutations(start):
        if edges(candidate) == original:
            continue
        if operator == "Swap":
            reachable = sum(a != b for a, b in zip(start, candidate)) == 2
        else:
            reachable = len(original - edges(candidate)) == 2
        if reachable:
            expected.add(min(candidate, candidate[::-1]))

    delta = two_opt_delta if operator == "2-opt" else swap_delta
    matrix = distance_matrix(instance)
    generated = []
    for move in moves(len(start), operator):
        candidate = apply_move(start, move, operator)
        generated.append(min(candidate, candidate[::-1]))
        assert delta(matrix, 2, start, move) == pytest.approx(length(candidate) - length(start), abs=1e-10)
    assert len(generated) == len(expected) and set(generated) == expected


@pytest.mark.parametrize("extension", ["json", "csv"])
def test_map_exchange_preserves_custom_depot_duplicates_and_empty(extension):
    cases = (BASIC, Instance(((3, 4), (3, 4), (-10, 100)), 2), Instance(()))
    for instance in cases:
        saved = export_map(instance, extension).encode()
        assert import_map(saved, extension) == instance


@pytest.mark.parametrize("payload,ext", [
    (b"{}", "json"), (b'{"version": 1, "points": [[0,1],[2,3]],"depot":2}', "json"),
    (b'{"version":1,"points":[[NaN,0]],"depot":0}', "json"),
    (b'{"version":1,"points":[[true,0]],"depot":0}', "json"),
    (b"x,y,depot\n0,0,0\n", "csv"), (b"x,y,depot\n0,0,1,extra", "csv"),
    (b"x,y,depot\n0,0,1\n1,2,1", "csv"), (b"x,y,depot\ninf,0,1", "csv"),
    pytest.param(b"x" * (MAX_MAP_BYTES + 1), "csv", id="oversized"), (b"\xff\xfe", "json")
])
def test_invalid_upload(payload, ext):
    with pytest.raises(ValueError):
        import_map(payload, ext)


def test_remove_point_remaps_depot():
    instance = Instance(BASIC.points, 4)
    assert remove_location(instance, 0).depot == 3
    assert remove_location(instance, 4).depot == 0
    assert remove_location(Instance(((1, 1),)), 0) == Instance(())
