"""Unique symmetric moves and constant-time changes in round-trip length."""

from functools import lru_cache
from itertools import combinations
from random import Random
from typing import Iterator, Literal, TypeAlias

from .tsp import Matrix, Tour

Operator: TypeAlias = Literal["Swap", "2-opt"]
Move: TypeAlias = tuple[int, int]


@lru_cache(maxsize=16)
def moves(size: int, operator: Operator) -> tuple[Move, ...]:
    if operator == "2-opt":
        return tuple(move for move in combinations(range(size), 2) if move != (0, size - 1))
    if operator != "Swap":
        raise ValueError(f"Unknown neighborhood: {operator}")
    pairs = tuple(combinations(range(size), 2))
    if size > 5:
        return pairs
    # Two swaps can differ only by reversal on short tours. Keep one representative.
    baseline = tuple(range(size))
    seen = {baseline}
    unique = []
    for pair in pairs:
        neighbor = apply_move(baseline, pair, operator)
        canonical = min(neighbor, neighbor[::-1])
        if canonical not in seen:
            unique.append(pair)
            seen.add(canonical)
    return tuple(unique)


def randomized(moveset: tuple[Move, ...], rng: Random) -> Iterator[Move]:
    """Lazy Fisher–Yates, so first-choice pays for only the prefix it inspects."""
    indices: dict[int, int] = {}
    for last in range(len(moveset) - 1, -1, -1):
        selected = rng.randrange(last + 1)
        index = indices.get(selected, selected)
        tail = indices.pop(last, last)
        if selected != last:
            indices[selected] = tail
        yield moveset[index]


def apply_move(tour: Tour, move: Move, operator: Operator) -> Tour:
    i, j = move
    if operator == "2-opt":
        return tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
    if operator != "Swap":
        raise ValueError(f"Unknown neighborhood: {operator}")
    new = list(tour)
    new[i], new[j] = new[j], new[i]
    return tuple(new)


def neighbors(tour: Tour, operator: Operator) -> Iterator[Tour]:
    for move in moves(len(tour), operator):
        yield apply_move(tour, move, operator)


def two_opt_delta(matrix: Matrix, depot: int, tour: Tour, move: Move) -> float:
    i, j = move
    left = tour[i - 1] if i else depot
    right = tour[j + 1] if j + 1 < len(tour) else depot
    a, b = tour[i], tour[j]
    return (matrix[left][b] - matrix[left][a]) + (matrix[a][right] - matrix[b][right])


def swap_delta(matrix: Matrix, depot: int, tour: Tour, move: Move) -> float:
    i, j = move
    left = tour[i - 1] if i else depot
    right = tour[j + 1] if j + 1 < len(tour) else depot
    a, b = tour[i], tour[j]
    outer = (matrix[left][b] - matrix[left][a]) + (matrix[a][right] - matrix[b][right])
    if j == i + 1:
        return outer
    after_a, before_b = tour[i + 1], tour[j - 1]
    return outer + (matrix[b][after_a] - matrix[a][after_a]) + (matrix[before_b][a] - matrix[before_b][b])
