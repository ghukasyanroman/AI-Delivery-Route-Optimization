"""Shared configuration, runtime measurement and bounded search snapshots."""

from dataclasses import dataclass
from math import ceil, isfinite, ulp
from random import Random
from time import perf_counter
from typing import Literal

from .neighborhoods import Move, Operator, apply_move, moves, swap_delta, two_opt_delta
from .tsp import MOVE_TOL, Instance, Matrix, Tour, distance_matrix, tour_length

STEEPEST = "Steepest HC"
FIRST = "First-choice HC"
RESTART = "Random-restart HC"
ANNEALING = "Simulated Annealing"
ALGORITHMS = (STEEPEST, FIRST, RESTART, ANNEALING)
BUDGET = "Evaluation budget reached"
LOCAL = "Local minimum"
NO_NEIGHBORS = "No distinct neighbors"
TraceMode = Literal["Off", "Sampled", "Detailed"]
TRACE_FRAME_CAPS = {"Sampled": 512, "Detailed": 2_560}
TRACE_REGULAR_TARGETS = {"Sampled": 250, "Detailed": 2_000}
TRACE_BYTES_PER_METHOD = 6 * 1024 * 1024
TRACE_BOUNDARIES = frozenset(("Start", "Local minimum", "Restart", "Search ended", "Stop"))


@dataclass(frozen=True, slots=True)
class Settings:
    operator: Operator = "2-opt"
    budget: int = 800
    seed: int = 11
    restarts: int = 3
    restart_variant: str = STEEPEST
    temperature: float = 25.0
    cooling: float = 0.985
    minimum_temperature: float = 0.05

    def __post_init__(self) -> None:
        if self.operator not in ("Swap", "2-opt") or not 0 <= self.budget <= 1_000_000:
            raise ValueError("Choose a supported neighborhood and a budget from 0 to 1,000,000.")
        if not 0 <= self.restarts <= 20 or self.restart_variant not in (STEEPEST, FIRST):
            raise ValueError("Choose a hill-climbing variant and 0–20 additional restarts.")
        if not (
            isfinite(self.temperature)
            and 0 < self.minimum_temperature <= self.temperature
            and 0 < self.cooling < 1
        ):
            raise ValueError("Use positive temperatures with Tmin ≤ T0 and 0 < α < 1.")


@dataclass(frozen=True, slots=True)
class Frame:
    algorithm: str
    evaluation: int
    iteration: int
    current: Tour
    current_distance: float
    best: Tour
    best_distance: float
    event: str
    reason: str
    move: Move | None = None
    delta: float | None = None
    temperature: float | None = None
    probability: float | None = None
    draw: float | None = None
    restart: int | None = None
    before: Tour | None = None


@dataclass(frozen=True, slots=True)
class RestartRun:
    index: int
    seed: int | None
    first_evaluation: int
    evaluations: int
    accepted: int
    starting_distance: float
    final_distance: float
    reason: str


@dataclass(frozen=True, slots=True)
class Result:
    algorithm: str
    initial: Tour
    starting_distance: float
    tour: Tour
    distance: float
    final_current: Tour
    final_current_distance: float
    runtime_ms: float
    evaluations: int
    accepted: int
    accepted_worse: int | None
    rejected: int | None
    termination: str
    frames: tuple[Frame, ...]
    stride: int | None
    restarts: tuple[RestartRun, ...]
    best_run: int | None
    trace_complete: bool | None
    decision_window: int | None = None


def trace_frame_limit(mode: TraceMode, stops: int) -> int:
    # Budget for two distinct tour tuples per frame, plus the frame and its metadata.
    estimated_bytes = 384 + 2 * (40 + 8 * stops)
    if mode == "Off":
        return 0
    return min(TRACE_FRAME_CAPS[mode], TRACE_BYTES_PER_METHOD // estimated_bytes)


class TraceRecorder:
    """Select real events in order using bounded slots across the measured effort."""

    def __init__(self, mode: TraceMode, timed: "SearchState") -> None:
        self.frames: list[Frame] = []
        self.complete = True
        self.evaluations = timed.evaluations
        settings = timed.settings
        limit = trace_frame_limit(mode, len(timed.start))
        restarting = timed.algorithm == RESTART
        searches = len(timed.restart_runs) if restarting else 1
        boundaries = 2 + searches + (2 * searches if restarting else 0)
        steepest = timed.algorithm == STEEPEST or (restarting and settings.restart_variant == STEEPEST)
        scan_decisions = timed.accepted if steepest else 0
        full_limit = limit - boundaries - scan_decisions
        if mode == "Sampled":
            full_limit = min(full_limit, TRACE_REGULAR_TARGETS[mode])
        self.stride = 1
        self.window_size = 1
        self.window = -1
        self.categories: set[str] = set()
        self.retained_worse = False
        if self.evaluations > full_limit:
            # Reserve both ends, then split remaining slots between periodic candidates
            # and one of each kind of decision per time window.
            available = limit - boundaries - 2
            regular = min(TRACE_REGULAR_TARGETS[mode], available * 3 // 4)
            category_count = 6 if timed.algorithm == ANNEALING else 4
            windows = (available - regular) // category_count
            self.stride = max(2, ceil(self.evaluations / regular))
            self.window_size = ceil(self.evaluations / windows)

    def keep(self, evaluation: int, event: str, category: str, *, evaluated: bool, accepted: bool) -> bool:
        if self.stride == 1 or event in TRACE_BOUNDARIES:
            return True
        window = (evaluation - 1) // self.window_size
        if window != self.window:
            self.window = window
            self.categories.clear()
        if event == "Accepted shorter" and self.retained_worse:
            category = "Improved after a longer move"
        periodic = evaluated and (evaluation in (1, self.evaluations) or evaluation % self.stride == 0)
        keep = periodic or category not in self.categories
        if keep:
            self.categories.add(category)
        else:
            self.complete = False
        if accepted:
            self.retained_worse = keep and event == "Accepted longer"
        return keep


def move_tolerance(distance: float) -> float:
    return max(MOVE_TOL, 8 * ulp(distance))


class SearchState:
    """Private mutable state owned by one execution."""

    def __init__(
        self, algorithm: str, matrix: Matrix, depot: int, start: Tour, settings: Settings,
        trace: TraceRecorder | None,
    ) -> None:
        self.algorithm = algorithm
        self.matrix = matrix
        self.depot = depot
        self.settings = settings
        self.rng = Random(settings.seed)
        self.moves = moves(len(start), settings.operator)
        self.evaluate = two_opt_delta if settings.operator == "2-opt" else swap_delta
        self.start = self.current = self.best = start
        self.starting_distance = self.distance = self.best_distance = tour_length(matrix, depot, start)
        self.evaluations = self.iteration = self.accepted = self.worse = 0
        self.restart: int | None = None
        self.best_run: int | None = None
        self.restart_runs: list[RestartRun] = []
        self.trace = trace

    def accept(self, move: Move) -> Tour:
        before = self.current
        self.current = apply_move(before, move, self.settings.operator)
        self.distance = tour_length(self.matrix, self.depot, self.current)
        self.accepted += 1
        self.consider_best()
        return before

    def consider_best(self) -> None:
        if self.distance < self.best_distance:
            self.best, self.best_distance = self.current, self.distance
            self.best_run = self.restart

    def record(
        self, event: str, reason: str, *, evaluated: bool = False, category: str | None = None,
        before: Tour | None = None, **details,
    ) -> None:
        if self.trace is None:
            return
        if before is not None and self.current is self.best:
            category = "New best"
        if self.trace.keep(self.evaluations, event, category or event, evaluated=evaluated, accepted=before is not None):
            self.trace.frames.append(
                Frame(
                    self.algorithm, self.evaluations, self.iteration, self.current, self.distance,
                    self.best, self.best_distance, event, reason, restart=self.restart, before=before, **details,
                )
            )


def run_search(
    instance: Instance, start: Tour, algorithm: str, settings: Settings,
    trace: TraceMode = "Off", *, matrix: Matrix | None = None
) -> Result:
    """Search a validated shared start. Traced runs use a separate timing pass."""
    from .hill_climbing import first_choice, random_restart, steepest
    from .simulated_annealing import anneal

    algorithms = {STEEPEST: steepest, FIRST: first_choice, RESTART: random_restart, ANNEALING: anneal}
    if algorithm not in algorithms:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    instance.validate_tour(start)
    if matrix is None:
        matrix = distance_matrix(instance)
    depot = instance.depot
    if depot is None:
        raise ValueError("Search requires a depot.")

    def execute(recorder: TraceRecorder | None) -> tuple[SearchState, str, float]:
        started = perf_counter()
        state = SearchState(algorithm, matrix, depot, start, settings, recorder)
        if algorithm == RESTART:
            state.restart = state.best_run = 0
        starting_temperature = settings.temperature if algorithm == ANNEALING else None
        state.record("Start", "Search began from the shared initial tour.", temperature=starting_temperature)
        reason = algorithms[algorithm](state)
        state.record("Stop", reason + ". The best recorded tour is returned.")
        return state, reason, (perf_counter() - started) * 1000

    state, reason, runtime = execute(None)
    recorder = None
    if trace != "Off":
        recorder = TraceRecorder(trace, state)
        traced, traced_reason, _ = execute(recorder)
        if (
            state.best, state.best_distance, state.current, state.distance, state.evaluations,
            state.accepted, state.worse, reason, state.restart_runs, state.best_run,
        ) != (
            traced.best, traced.best_distance, traced.current, traced.distance, traced.evaluations,
            traced.accepted, traced.worse, traced_reason, traced.restart_runs, traced.best_run,
        ):
            raise RuntimeError("Trace and timing passes produced different results.")
    return Result(
        algorithm, start, state.starting_distance, state.best, state.best_distance, state.current,
        state.distance, runtime, state.evaluations, state.accepted,
        state.worse if algorithm == ANNEALING else None,
        state.evaluations - state.accepted if algorithm == ANNEALING else None,
        reason, tuple(recorder.frames) if recorder else (), recorder.stride if recorder else None,
        tuple(state.restart_runs), state.best_run, recorder.complete if recorder else None,
        decision_window=recorder.window_size if recorder and not recorder.complete else None,
    )
