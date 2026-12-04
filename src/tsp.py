"""Symmetric Euclidean TSP with a fixed depot and positional location IDs."""

from dataclasses import dataclass
from math import fsum, hypot, isfinite
from numbers import Integral, Real
from typing import TypeAlias

Point: TypeAlias = tuple[float, float]
Tour: TypeAlias = tuple[int, ...]
Matrix: TypeAlias = tuple[tuple[float, ...], ...]
MAX_LOCATIONS = 200
MIN_LOCATIONS = 5
COORD_LIMIT = 1_000_000
MOVE_TOL = 1e-9


def point(x: Real, y: Real) -> Point:
    if any(isinstance(v, bool) or not isinstance(v, Real) or abs(v) > COORD_LIMIT for v in (x, y)):
        raise ValueError("Coordinates must be numbers between −1,000,000 and 1,000,000.")
    if not (isfinite(x) and isfinite(y)):
        raise ValueError("Coordinates must be finite.")
    return float(x), float(y)


@dataclass(frozen=True, slots=True)
class Instance:
    points: tuple[Point, ...]
    depot: int | None = 0

    def __post_init__(self) -> None:
        if len(self.points) > MAX_LOCATIONS:
            raise ValueError("A map can have at most 200 locations.")
        normalized = []
        for location in self.points:
            if not isinstance(location, (tuple, list)) or len(location) != 2:
                raise ValueError("Each location must contain an x and a y coordinate.")
            normalized.append(point(*location))
        object.__setattr__(self, "points", tuple(normalized))
        if not self.points:
            object.__setattr__(self, "depot", None)
        elif (
            isinstance(self.depot, bool)
            or not isinstance(self.depot, Integral)
            or not 0 <= self.depot < len(self.points)
        ):
            raise ValueError("The depot must identify one location on the map.")

    @property
    def stops(self) -> Tour:
        return tuple(i for i in range(len(self.points)) if i != self.depot)

    def validate_tour(self, tour: Tour) -> None:
        if self.depot is None or len(tour) != len(self.points) - 1:
            raise ValueError("A tour must include every delivery stop exactly once.")
        if any(isinstance(i, bool) or not isinstance(i, Integral) for i in tour):
            raise ValueError("Tour entries must be integer location IDs.")
        if set(tour) != set(self.stops):
            raise ValueError("A tour must include every delivery stop exactly once and exclude the depot.")

    def closed(self, tour: Tour) -> Tour:
        self.validate_tour(tour)
        return (self.depot, *tour, self.depot)

    def route_points(self, tour: Tour) -> tuple[Point, ...]:
        return tuple(self.points[i] for i in self.closed(tour))


def euclidean(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def distance_matrix(instance: Instance) -> Matrix:
    return tuple(tuple(euclidean(a, b) for b in instance.points) for a in instance.points)


def tour_length(matrix: Matrix, depot: int, tour: Tour) -> float:
    """Sum the closed tour. Public search entry points validate the permutation."""
    if not tour:
        return 0.0
    return fsum((
        matrix[depot][tour[0]],
        *(matrix[a][b] for a, b in zip(tour, tour[1:])),
        matrix[tour[-1]][depot],
    ))
