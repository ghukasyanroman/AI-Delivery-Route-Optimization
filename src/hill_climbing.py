"""Steepest, first-choice and budgeted random-restart hill climbing."""

from random import Random

from .neighborhoods import randomized
from .search import BUDGET, FIRST, LOCAL, NO_NEIGHBORS, RestartRun, SearchState, move_tolerance
from .tsp import tour_length

RESTART_LIMIT = "Configured searches completed"


def climb(state: SearchState, *, first: bool, limit: int) -> str:
    if not state.moves:
        return NO_NEIGHBORS
    matrix, depot, evaluate = state.matrix, state.depot, state.evaluate
    while state.evaluations < limit:
        state.iteration += 1
        baseline = state.evaluations
        tolerance = move_tolerance(state.distance)
        sequence = randomized(state.moves, state.rng) if first else state.moves
        best_move, best_delta = None, 0.0
        total = len(state.moves)
        for move in sequence:
            if state.evaluations == limit:
                return BUDGET
            state.evaluations += 1
            delta = evaluate(matrix, depot, state.current, move)
            improves = delta < -tolerance
            if delta < -tolerance and (best_move is None or delta < best_delta - tolerance):
                best_move, best_delta = move, delta
            if first and improves:
                break
            if state.trace is not None:
                if improves:
                    reason = "This candidate is shorter. Steepest HC continues scanning before deciding."
                else:
                    reason = "This candidate does not strictly shorten the current tour."
                state.record("Inspected", reason, move=move, delta=delta, evaluated=True,
                             category="Improving candidate" if improves else None)
        if best_move is None:
            state.record(
                "Local minimum",
                f"Checked all {total:,} distinct neighbors. None strictly shortened the current tour.",
            )
            return LOCAL
        inspected = state.evaluations - baseline
        before = state.accept(best_move)
        if state.trace is not None:
            reason = (
                f"Accepted the first shorter route after checking {inspected:,} of {total:,} neighbors."
                if first
                else f"Checked all {total:,} neighbors and accepted the best improving move."
            )
            state.record("Accepted shorter", reason, move=best_move, delta=best_delta, before=before, evaluated=first)
    return BUDGET


def steepest(state: SearchState) -> str:
    return climb(state, first=False, limit=state.settings.budget)


def first_choice(state: SearchState) -> str:
    return climb(state, first=True, limit=state.settings.budget)


def random_restart(state: SearchState) -> str:
    settings = state.settings
    if not state.moves:
        return NO_NEIGHBORS
    count = settings.restarts + 1
    for index in range(count):
        remaining = settings.budget - state.evaluations
        if remaining == 0:
            return BUDGET
        state.restart = index
        restart_seed = None
        if index:
            restart_seed = state.rng.getrandbits(64)
            route = list(state.start)
            Random(restart_seed).shuffle(route)
            if tuple(route) == state.current or tuple(route[::-1]) == state.current:
                route = route[1:] + route[:1]
            state.current = tuple(route)
            state.distance = tour_length(state.matrix, state.depot, state.current)
            state.consider_best()
            state.record("Restart", f"Search {index + 1} began from a newly generated tour.")
        offset, accepted_before = state.evaluations, state.accepted
        starting_distance = state.distance
        # Share remaining evaluations across remaining searches and carry unused evaluations forward.
        allowance = max(1, remaining // (count - index))
        reason = climb(state, first=settings.restart_variant == FIRST, limit=offset + allowance)
        if reason == BUDGET and offset + allowance < settings.budget:
            reason = "Per-search evaluation allocation reached"
        state.restart_runs.append(
            RestartRun(
                index, restart_seed, offset, state.evaluations - offset, state.accepted - accepted_before,
                starting_distance, state.distance, reason,
            )
        )
        state.record("Search ended", f"Search {index + 1} ended. {reason}.")
    return BUDGET if state.evaluations == settings.budget else RESTART_LIMIT
