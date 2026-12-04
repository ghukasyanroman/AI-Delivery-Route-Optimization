"""Single-session map, settings, and immutable result snapshots."""

from dataclasses import dataclass
from functools import lru_cache

import streamlit as st

from ..demo_scenarios import SCENARIOS
from ..held_karp import EXACT_LIMIT, ExactResult, held_karp
from ..initialization import initial_tour
from ..search import ALGORITHMS, Result, Settings, TraceMode, run_search
from ..tsp import Instance, Matrix, Tour, distance_matrix, tour_length

DEFAULT_SCENARIO = next(iter(SCENARIOS))
SETTINGS_KEYS = tuple(Settings.__dataclass_fields__) + ("methods", "initial_seed", "initialization", "trace")
PERSISTED_WIDGETS = (*SETTINGS_KEYS, "scenario_picker", "map_label_mode")


@dataclass(frozen=True, slots=True)
class Specification:
    instance: Instance
    start: Tour
    methods: tuple[str, ...]
    settings: Settings
    trace: TraceMode


@dataclass(frozen=True, slots=True)
class Batch:
    specification: Specification
    results: tuple[Result, ...]
    exact: ExactResult | None


@lru_cache(maxsize=12)
def matrix_for(instance: Instance) -> Matrix:
    return distance_matrix(instance)


@lru_cache(maxsize=32)
def starting_tour(instance: Instance, method: str, seed: int) -> tuple[Tour, float]:
    matrix = matrix_for(instance)
    tour = initial_tour(instance, matrix, method, seed)
    return tour, tour_length(matrix, instance.depot, tour)


def set_map(instance: Instance, name: str) -> None:
    state = st.session_state
    state.instance = instance
    state.map_name = name
    state.revision = state.get("revision", 0) + 1
    state.fixed_start = None
    state.batch = None
    state.playing = False
    state.frame_index = 0


def load_scenario(name: str) -> None:
    state = st.session_state
    scenario = SCENARIOS[name]
    set_map(scenario.instance, name)
    state.scenario_picker = name
    state.fixed_start = scenario.fixed_start
    state.fixed_seed = scenario.initial_seed
    state.initial_seed = scenario.initial_seed
    state.initialization = "Random"
    state.trace = "Detailed" if len(scenario.instance.points) <= 15 else "Sampled"
    state.methods = list(scenario.methods)
    for key in Settings.__dataclass_fields__:
        state[key] = getattr(scenario.settings, key)


def prepare_session() -> None:
    state = st.session_state
    if "instance" not in state:
        load_scenario(DEFAULT_SCENARIO)
    # Keep these settings when navigating away from the lab pages.
    for key in PERSISTED_WIDGETS:
        if key in state:
            state[key] = state[key]


def specification(instance: Instance) -> tuple[Specification, float]:
    state = st.session_state
    settings = Settings(**{key: state[key] for key in Settings.__dataclass_fields__})
    if state.fixed_start is not None and state.initialization == "Random" and state.initial_seed == state.fixed_seed:
        tour = state.fixed_start
        length = tour_length(matrix_for(instance), instance.depot, tour)
    else:
        tour, length = starting_tour(instance, state.initialization, state.initial_seed)
    methods = tuple(method for method in ALGORITHMS if method in state.methods)
    return Specification(instance, tour, methods, settings, state.trace), length


def execute(spec: Specification) -> Batch:
    matrix = matrix_for(spec.instance)
    exact = held_karp(spec.instance, matrix) if len(spec.instance.points) <= EXACT_LIMIT else None
    results = tuple(
        run_search(spec.instance, spec.start, name, spec.settings, spec.trace, matrix=matrix)
        for name in spec.methods
    )
    batch = Batch(spec, results, exact)
    st.session_state.batch = batch
    st.session_state.frame_index = 0
    st.session_state.playing = False
    return batch


def matching_batch(spec: Specification) -> Batch | None:
    previous = st.session_state.batch
    return previous if previous and previous.specification == spec else None


def invalidate_fixed_start() -> None:
    st.session_state.fixed_start = None
