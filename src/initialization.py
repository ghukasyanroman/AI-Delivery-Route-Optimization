"""Starting tours that can be shared across algorithms."""

from random import Random

from .tsp import Instance, Matrix, Tour


def initial_tour(instance: Instance, matrix: Matrix, method: str, seed: int) -> Tour:
    if instance.depot is None:
        raise ValueError("Add a depot before generating a tour.")
    if method == "Random":
        stops = list(instance.stops)
        Random(seed).shuffle(stops)
        return tuple(stops)
    if method != "Nearest Neighbor":
        raise ValueError(f"Unknown initialization: {method}")
    remaining = set(instance.stops)
    current = instance.depot
    stops = []
    while remaining:
        current = min(remaining, key=lambda i: (matrix[current][i], i))
        stops.append(current)
        remaining.remove(current)
    return tuple(stops)
