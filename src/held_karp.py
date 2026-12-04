"""Exact subset dynamic programming, limited to 12 locations including the depot."""

from dataclasses import dataclass

from .tsp import Instance, Matrix, Tour, distance_matrix, tour_length

EXACT_LIMIT = 12


@dataclass(frozen=True, slots=True)
class ExactResult:
    tour: Tour
    distance: float


def held_karp(instance: Instance, matrix: Matrix | None = None) -> ExactResult:
    if not 1 <= len(instance.points) <= EXACT_LIMIT or instance.depot is None:
        raise ValueError("Held–Karp requires 1–12 total locations, including the depot.")
    stops, depot = instance.stops, instance.depot
    if not stops:
        return ExactResult((), 0.0)
    if matrix is None:
        matrix = distance_matrix(instance)
    dp: dict[tuple[int, int], tuple[float, int]] = {}
    full = (1 << len(stops)) - 1
    for mask in range(1, full + 1):
        for j, end in enumerate(stops):
            bit = 1 << j
            if not mask & bit:
                continue
            previous = mask ^ bit
            dp[mask, j] = (
                min(
                    (dp[previous, i][0] + matrix[stop][end], i)
                    for i, stop in enumerate(stops) if previous & (1 << i)
                )
                if previous
                else (matrix[depot][end], -1)
            )
    _, j = min((dp[full, i][0] + matrix[stop][depot], i) for i, stop in enumerate(stops))
    mask, backward = full, []
    while j != -1:
        backward.append(stops[j])
        predecessor = dp[mask, j][1]
        mask ^= 1 << j
        j = predecessor
    tour = tuple(reversed(backward))
    return ExactResult(tour, tour_length(matrix, depot, tour))
