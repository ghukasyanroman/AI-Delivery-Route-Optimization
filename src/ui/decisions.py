"""Interpret recorded search frames for playback."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from ..neighborhoods import Operator, apply_move
from ..search import ANNEALING, BUDGET, FIRST, RESTART, STEEPEST, Frame, Result, Settings, move_tolerance
from ..tsp import Instance, Matrix, Tour, tour_length
from ..visualization import stop_name

EVENT_LABELS = {
    "Start": ("Search started", "blue"),
    "Inspected": ("Candidate inspected", "blue"),
    "Accepted shorter": ("Improving move accepted", "green"),
    "Accepted longer": ("Worse move accepted", "orange"),
    "Accepted equal": ("Equal-cost move accepted", "green"),
    "Rejected": ("Move rejected", "red"),
    "Local minimum": ("Local minimum reached", "gray"),
    "Restart": ("Restarted search", "violet"),
    "Search ended": ("Restart run ended", "gray"),
    "Stop": ("Search completed", "gray"),
}
KEY_EVENTS = {
    STEEPEST: {"Local minimum"},
    FIRST: {"Local minimum"},
    RESTART: {"Local minimum", "Restart", "Search ended"},
    ANNEALING: {"Accepted longer"},
}


def key_event_indices(result: Result) -> tuple[int, ...]:
    """Index retained key events, including one representative annealing rejection."""
    events = {"Start", "Stop", "Accepted shorter"} | KEY_EVENTS[result.algorithm]
    if result.algorithm == ANNEALING:
        events.add("Rejected")
    indices = []
    for index, frame in enumerate(result.frames):
        if frame.event in events:
            indices.append(index)
            if frame.event == "Rejected":
                events.remove("Rejected")
    return tuple(indices)


def adjacent_key_events(indices: tuple[int, ...], index: int) -> tuple[int | None, int | None]:
    """Find the strictly earlier and later key events for any retained frame."""
    before = bisect_left(indices, index)
    after = bisect_right(indices, index)
    return indices[before - 1] if before else None, indices[after] if after < len(indices) else None


@dataclass(frozen=True, slots=True)
class Candidate:
    before: Tour
    tour: Tour
    affected: Tour
    before_distance: float
    distance: float
    description: str


def candidate_for(frame: Frame, instance: Instance, matrix: Matrix, operator: Operator) -> Candidate | None:
    if frame.move is None:
        return None
    # Sampled playback can skip accepts. Each frame supplies its own baseline.
    before = frame.before if frame.before is not None else frame.current
    tour = apply_move(before, frame.move, operator)
    i, j = frame.move
    a, b = stop_name(instance, before[i]), stop_name(instance, before[j])
    if operator == "Swap":
        description = f"Exchange stops {a} (position {i + 1}) and {b} (position {j + 1})."
        affected = (before[i], before[j])
    else:
        description = f"Reverse the section from {a} (position {i + 1}) to {b} (position {j + 1}), including both stops."
        affected = before[i:j + 1]
    return Candidate(before, tour, affected, tour_length(matrix, instance.depot, before),
                     tour_length(matrix, instance.depot, tour), description)


def decision(frame: Frame, result: Result, settings: Settings) -> tuple[str, str, str]:
    label, color = EVENT_LABELS[frame.event]
    reason = frame.reason
    hill_climber = settings.restart_variant if result.algorithm == RESTART else result.algorithm
    if frame.event == "Inspected":
        if hill_climber != FIRST:
            reason = ("This candidate shortens the route." if frame.delta < -move_tolerance(frame.current_distance)
                      else "This candidate offers no strict improvement.")
            reason += " Steepest Hill Climbing decides after checking the full neighborhood."
        else:
            reason = "First-choice Hill Climbing keeps looking because this candidate offers no strict improvement."
    elif frame.event == "Accepted shorter" and hill_climber == FIRST:
        reason += " First-choice Hill Climbing moves as soon as it finds an improvement, saving the remaining evaluations."
    elif frame.event == "Restart":
        reason += " The new starting route can be longer. The best-so-far distance carries across searches."
    elif frame.event == "Stop" and result.termination == BUDGET:
        label, color = BUDGET, "orange"
        reason = "The search used its evaluation allowance and returns the shortest route it found."
    elif frame.event == "Local minimum":
        reason += " A different route may still be shorter."
    # The recorder identifies a new best by the tour reference set at the
    # transition itself. An earlier improvement may be absent from a sampled trace.
    if (frame.before is not None or frame.event == "Restart") and frame.current is frame.best:
        reason += " This route sets a new best-so-far distance."
    return label, color, reason
