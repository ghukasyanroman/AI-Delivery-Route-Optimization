"""Simulated annealing with a geometric schedule and best-found return."""

from math import exp

from .search import BUDGET, NO_NEIGHBORS, SearchState, move_tolerance
from .tsp import MOVE_TOL

COOLED = "Minimum temperature reached"


def acceptance_probability(delta: float, temperature: float, tolerance: float = MOVE_TOL) -> float:
    """Shorter and numerically equal-cost moves are always accepted."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive.")
    return 1.0 if delta <= tolerance else exp(-delta / temperature)


def anneal(state: SearchState) -> str:
    if not state.moves:
        return NO_NEIGHBORS
    matrix, depot, evaluate = state.matrix, state.depot, state.evaluate
    settings = state.settings
    temperature = settings.temperature
    while state.evaluations < settings.budget and temperature > settings.minimum_temperature:
        move = state.rng.choice(state.moves)
        delta = evaluate(matrix, depot, state.current, move)
        tolerance = move_tolerance(state.distance)
        probability = acceptance_probability(delta, temperature, tolerance)
        draw = state.rng.random() if delta > tolerance else None
        state.evaluations += 1
        state.iteration += 1
        before = None
        if draw is None or draw < probability:
            before = state.accept(move)
            if delta > tolerance:
                state.worse += 1
                event, reason = "Accepted longer", "The random draw was below the acceptance probability."
            elif delta < -tolerance:
                event, reason = "Accepted shorter", "Shorter routes are always accepted."
            else:
                event, reason = "Accepted equal", "Equal-cost moves are always accepted."
        else:
            event, reason = "Rejected", "The random draw was at or above the acceptance probability."
        if state.trace is not None:
            state.record(
                event, reason, move=move, delta=delta, temperature=temperature,
                probability=probability, draw=draw, before=before, evaluated=True,
            )
        temperature *= settings.cooling
    return BUDGET if state.evaluations == settings.budget else COOLED
