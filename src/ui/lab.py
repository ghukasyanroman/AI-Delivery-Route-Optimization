"""Map building, shared search controls and side-by-side result views."""

from math import isclose

import pandas as pd
import streamlit as st

from ..demo_scenarios import EXAMPLES, SCENARIOS
from ..held_karp import EXACT_LIMIT
from ..maps import export_map, import_map, random_map, remove_location
from ..metrics import gap_pct, improvement_pct
from ..neighborhoods import moves
from ..search import ALGORITHMS, ANNEALING, FIRST, STEEPEST, Result
from ..tsp import COORD_LIMIT, MAX_LOCATIONS, MIN_LOCATIONS, Instance, Tour
from ..visualization import (
    CHART_CONFIG, COLORS, LABEL_MODES, MAP_CONFIG, STOP_LEGEND, LabelMode, comparison_bar,
    progress_figure, route_figure, stop_name,
)
from .state import Batch, Specification, execute, invalidate_fixed_start, load_scenario, matching_batch, set_map, specification


def settings_panel() -> None:
    with st.sidebar:
        st.divider()
        st.markdown("**Run settings**")
        st.multiselect("Algorithms", ALGORITHMS, key="methods")
        st.selectbox("Neighborhood", ("Swap", "2-opt"), key="operator")
        st.selectbox("Starting tour", ("Random", "Nearest Neighbor"), key="initialization",
                     on_change=invalidate_fixed_start)
        st.number_input("Evaluation budget per method", min_value=1, max_value=100_000, step=100, key="budget")
        with st.expander("Seeds, tracing and algorithm parameters"):
            st.number_input("Starting tour seed", min_value=0, max_value=2**32 - 1, key="initial_seed",
                            on_change=invalidate_fixed_start)
            st.number_input("Search seed", min_value=0, max_value=2**32 - 1, key="seed")
            st.selectbox("Trace detail", ("Detailed", "Sampled", "Off"), key="trace",
                         help="Detailed keeps every candidate and decision when the history fits the trace limits. "
                              "Sampled keeps a smaller overview and can still retain a complete short run. "
                              "Sampling depends on candidates actually scored, "
                              "even when the maximum budget is much higher. Playback also includes events "
                              "such as restarts. Off keeps the result and timing without playback.")
            st.number_input("Additional restarts", min_value=0, max_value=12, key="restarts")
            st.selectbox("Hill-climbing method per restart", (STEEPEST, FIRST), key="restart_variant")
            st.number_input("Starting temperature", min_value=0.0001, max_value=10_000.0, step=1.0,
                            format="%.4f", key="temperature")
            st.number_input("Cooling factor", min_value=0.0001, max_value=0.99999, step=0.001,
                            format="%.5f", key="cooling")
            st.number_input("Minimum temperature", min_value=0.0001, max_value=10_000.0, step=0.01,
                            format="%.4f", key="minimum_temperature")


def map_labels(instance: Instance) -> LabelMode:
    state = st.session_state
    if state.get("map_label_revision") != state.revision:
        state.map_label_mode = LABEL_MODES[0] if len(instance.points) <= 30 else LABEL_MODES[2]
        state.map_label_revision = state.revision
    return st.selectbox("Map labels", LABEL_MODES, key="map_label_mode",
                        help="Visit order is available on maps that show a route. Hover any stop for details.")


def _replace_map(instance: Instance, name: str) -> None:
    set_map(instance, name)
    st.rerun()


def _coordinates(x: float, y: float, *, key: str) -> tuple[float, float]:
    a, b = st.columns(2)
    with a:
        x = st.number_input("X coordinate", -float(COORD_LIMIT), float(COORD_LIMIT), x, key=f"{key}_x",
                            format="%.4f")
    with b:
        y = st.number_input("Y coordinate", -float(COORD_LIMIT), float(COORD_LIMIT), y, key=f"{key}_y",
                            format="%.4f")
    return x, y


def _map_tools(instance: Instance) -> None:
    generation, editor, files = st.tabs(("Generate", "Edit points", "Files"))
    with generation:
        with st.form("random_map"):
            a, b = st.columns(2)
            size = a.number_input("Locations", MIN_LOCATIONS, MAX_LOCATIONS, 25)
            seed = b.number_input("Map seed", 0, 2**32 - 1, 42)
            if st.form_submit_button("Generate map", use_container_width=True):
                _replace_map(random_map(size, seed), f"Random map · seed {seed}")
        example = st.selectbox("Example map", tuple(EXAMPLES))
        first, second = st.columns(2)
        if first.button("Reset to example", use_container_width=True):
            _replace_map(EXAMPLES[example], example)
        if second.button("Clear map", use_container_width=True, disabled=not instance.points):
            _replace_map(Instance(()), "New map")
    with editor:
        rev = st.session_state.revision
        with st.expander("Move, remove or set depot", expanded=bool(instance.points)):
            if instance.points:
                selected = st.selectbox("Location", range(len(instance.points)), key=f"location_{rev}",
                                        format_func=lambda i: stop_name(instance, i))
                x, y = instance.points[selected]
                with st.form(f"move_{rev}_{selected}"):
                    xy = _coordinates(x, y, key=f"move_{rev}_{selected}")
                    if st.form_submit_button("Save coordinates", use_container_width=True):
                        points = instance.points[:selected] + (xy,) + instance.points[selected + 1:]
                        _replace_map(Instance(points, instance.depot), "Edited map")
                a, b = st.columns(2)
                if a.button("Set as depot", disabled=selected == instance.depot, use_container_width=True):
                    _replace_map(Instance(instance.points, selected), "Edited map")
                if b.button("Remove point", use_container_width=True):
                    _replace_map(remove_location(instance, selected), "Edited map")
                st.caption("Letters follow map order, skipping the depot. Removing a point or changing the depot can reassign letters.")
            else:
                st.caption("The first location you add becomes the depot.")
        with st.expander("Add a location", expanded=not instance.points):
            with st.form(f"add_{rev}"):
                xy = _coordinates(50.0, 50.0, key=f"new_{rev}")
                if st.form_submit_button("Add point", disabled=len(instance.points) == MAX_LOCATIONS,
                                         use_container_width=True):
                    _replace_map(Instance(instance.points + (xy,), instance.depot or 0), "Edited map")
    with files:
        upload = st.file_uploader("Open a saved map", type=("json", "csv"), key=f"map_upload_{st.session_state.revision}")
        if st.button("Import map", disabled=upload is None, use_container_width=True):
            extension = upload.name.rsplit(".", 1)[-1].lower()
            try:
                loaded = import_map(upload.getvalue(), extension)
            except ValueError as exc:
                st.error(str(exc))
            else:
                _replace_map(loaded, "Imported map")
        st.caption("Export saves coordinates and the depot. CSV uses x,y,depot.")
        a, b = st.columns(2)
        a.download_button("Export JSON", export_map(instance, "json"), "delivery_map.json", "application/json",
                          use_container_width=True, on_click="ignore")
        b.download_button("Export CSV", export_map(instance, "csv"), "delivery_map.csv", "text/csv",
                          use_container_width=True, on_click="ignore")


def get_specification() -> tuple[Specification | None, float | None]:
    instance = st.session_state.instance
    if len(instance.points) < MIN_LOCATIONS:
        return None, None
    try:
        return specification(instance)
    except ValueError as exc:
        st.error(str(exc))
        return None, None


def _next_start() -> None:
    invalidate_fixed_start()
    st.session_state.initial_seed = (st.session_state.initial_seed + 1) % 2**32


def _load_selected_scenario() -> None:
    load_scenario(st.session_state.scenario_picker)


def playground() -> None:
    state = st.session_state
    with st.form("demo_scenario", border=False):
        scenario_col, action_col = st.columns([3, 1], vertical_alignment="bottom")
        scenario_col.selectbox("Demo scenario", tuple(SCENARIOS), key="scenario_picker",
                               help="Restore the map, shared start and search parameters.")
        action_col.form_submit_button("Load Demo Scenario", on_click=_load_selected_scenario,
                                      use_container_width=True)
    if state.map_name in SCENARIOS:
        st.caption(SCENARIOS[state.map_name].description)
    instance = state.instance
    ready = len(instance.points) >= MIN_LOCATIONS
    spec, length = get_specification()
    batch = _run_panel(spec, length, minimum_methods=1, compare=False) if spec else None
    with st.container(border=True):
        plot, tools = st.columns([2.35, 1], gap="large")
        with plot:
            heading, display = st.columns([1.3, 1], vertical_alignment="center")
            heading.subheader("Delivery map")
            with display:
                labels = map_labels(instance)
            st.caption(f"{state.map_name} · {len(instance.points)} locations · Cartesian coordinates")
            st.plotly_chart(
                route_figure(instance, spec.start if spec else None, labels=labels, name="Starting route", height=365),
                config=MAP_CONFIG, key="play_map", theme=None, use_container_width=True,
            )
            if instance.stops:
                st.caption(STOP_LEGEND if ready else "Letters identify delivery stops. Visit order appears once a route is shown.")
        with tools:
            st.subheader("Map builder")
            _map_tools(instance)
    if not ready:
        st.info(f"Add {MIN_LOCATIONS - len(instance.points)} more location(s) or load a preset to optimize.")
        return
    if batch:
        st.subheader("Optimization results")
        _results(batch, detailed=False)


def _run_panel(spec: Specification, length: float, minimum_methods: int, *, compare: bool) -> Batch | None:
    settings, state = spec.settings, st.session_state
    with st.container(border=True):
        a, b, c = st.columns([1.2, 1.5, 1.3], vertical_alignment="center")
        a.metric("Starting distance", f"{length:,.2f}", help="Closed round trip in coordinate units.")
        kind = "Recorded local minimum" if state.fixed_start is not None and spec.start == state.fixed_start             else state.initialization
        b.markdown(f"**{kind} start**")
        b.caption(f"{settings.operator} · {settings.budget:,} evaluations per method")
        if not compare:
            b.button("New random starting route", on_click=_next_start, disabled=state.initialization != "Random")
        if c.button("Run comparison" if compare else "Run optimization", type="primary",
                    disabled=len(spec.methods) < minimum_methods, use_container_width=True):
            with st.spinner("Evaluating tours…"):
                execute(spec)
        if len(spec.methods) < minimum_methods:
            st.caption(f"Select at least {minimum_methods} algorithm(s) in Run settings.")
        if settings.budget * len(spec.methods) > 160_000:
            st.caption("This run may take a few seconds. Trace detail is automatically bounded.")
        neighborhood_size = len(moves(len(spec.start), settings.operator))
        if STEEPEST in spec.methods and settings.budget < neighborhood_size:
            st.caption(f"Steepest HC needs {neighborhood_size:,} evaluations to finish one full scan on this map.")
        if not compare and len(spec.instance.points) > EXACT_LIMIT:
            st.caption(f"Exact optimum unavailable. Held–Karp supports up to {EXACT_LIMIT} locations, including the depot.")
    batch = matching_batch(spec)
    if batch is None and state.batch is not None:
        st.info("The settings or shared start changed. Run the current configuration to refresh the results.")
    return batch


def compare() -> None:
    spec, length = get_specification()
    if spec is None:
        if len(st.session_state.instance.points) < MIN_LOCATIONS:
            st.info("Create a map with at least five locations in Route Playground.")
        return
    st.caption(f"{st.session_state.map_name} · {len(spec.instance.points)} locations")
    batch = _run_panel(spec, length, minimum_methods=2, compare=True)
    if batch and len(batch.results) >= 2:
        _results(batch, detailed=True)


def _results(batch: Batch, *, detailed: bool) -> None:
    results, exact = batch.results, batch.exact
    optimum = exact.distance if exact else None
    base_rows = []
    for r in results:
        gap = gap_pct(r.distance, optimum)
        base_rows.append({
            "Algorithm": r.algorithm, "Start": r.starting_distance, "Final": r.distance,
            "Improvement (%)": improvement_pct(r.starting_distance, r.distance), "Runtime (ms)": r.runtime_ms,
            "Evaluations": r.evaluations, "Accepted": r.accepted,
            "Accepted worse": str(r.accepted_worse) if r.accepted_worse is not None else "N/A",
            "Rejected (SA)": str(r.rejected) if r.rejected is not None else "N/A",
            "Gap (%)": f"{gap:.3f}" if gap is not None else "N/A", "Stopped because": r.termination,
        })
    st.dataframe(
        pd.DataFrame(base_rows), hide_index=True, use_container_width=True,
        column_config={
            name: st.column_config.NumberColumn(name, format="%.3f")
            for name in ("Start", "Final", "Improvement (%)", "Runtime (ms)")
        },
    )
    st.caption("Final distance is the shortest route the method found. Accepted-worse and rejected totals apply to annealing. "
               "A gap requires an exact optimum.")
    if exact and not detailed:
        st.caption(f"Held–Karp exact optimum · {exact.distance:,.3f} coordinate units")
    if len(results) > 1:
        best = min(results, key=lambda r: r.distance)
        fastest = min(results, key=lambda r: r.runtime_ms)
        tied = [r.algorithm for r in results if isclose(r.distance, best.distance, abs_tol=1e-8, rel_tol=1e-9)]
        who = " and ".join(tied)
        st.info(
            f"On this run, {who} {'tied for the shortest route at' if len(tied) > 1 else 'returned the shortest route at'} "
            f"{best.distance:,.2f} units among the selected methods. {fastest.algorithm} had the lowest measured runtime "
            f"({fastest.runtime_ms:,.2f} ms, {fastest.evaluations:,} evaluations)."
        )
    if not detailed:
        result = results[0]
        if len(results) > 1:
            method = st.selectbox("Show returned route", tuple(r.algorithm for r in results))
            result = next(r for r in results if r.algorithm == method)
        _final_route(batch, result)
        _restart_statistics(results)
        st.caption("Open Algorithm Explorer for saved decisions, or Compare Algorithms for side-by-side charts.")
        return
    routes, progress, effort = st.tabs(("Final routes", "Search progress", "Quality and effort"))
    with routes:
        instance = batch.specification.instance
        labels = map_labels(instance)
        st.caption(STOP_LEGEND)
        st.subheader("Reference routes")
        initial_column, exact_column = st.columns(2)
        with initial_column:
            st.markdown("**Shared initial route**")
            st.caption(f"Starting distance · {results[0].starting_distance:,.3f} units")
            _route_chart(instance, batch.specification.start, "Initial route", "#586477", labels, "comparison_initial")
            st.caption("Every selected method begins here, including the first search of Random-restart HC.")
        with exact_column:
            if exact:
                st.markdown("**Exact optimal route — Held–Karp**")
                st.caption(f"Exact optimal distance · {exact.distance:,.3f} units")
                _route_chart(instance, exact.tour, "Exact optimal route", "#253141", labels, "reference_route")
                st.caption("Held–Karp independently computes the mathematically shortest round trip from the map alone. "
                           "Its distance is used to calculate the optimality gaps of Hill Climbing and Simulated Annealing.")
            else:
                st.markdown("**Exact optimum unavailable**")
                st.caption(f"This map has {len(instance.points):,} locations. Held–Karp supports up to "
                           f"{EXACT_LIMIT} total locations, including the depot.")
        st.subheader("Algorithm results")
        for offset in range(0, len(results), 2):
            for col, result in zip(st.columns(2), results[offset:offset + 2]):
                with col:
                    _final_route(batch, result, labels)
    with progress:
        if not any(r.frames for r in results):
            st.info("Set Trace detail to Sampled or Detailed and run again to see progress.")
        else:
            st.caption("Dotted lines mark restarts. Sampled traces can skip intermediate evaluations.")
            for measure in ("current_distance", "best_distance", "temperature"):
                if measure == "temperature" and ANNEALING not in batch.specification.methods:
                    continue
                st.plotly_chart(progress_figure(results, measure), config=CHART_CONFIG, theme=None,
                                use_container_width=True, key=f"compare_{measure}")
    with effort:
        for col, (metric, label) in zip(
            st.columns(3), (("distance", "Final distance"), ("runtime_ms", "Runtime (ms)"),
                            ("evaluations", "Neighbor evaluations"))
        ):
            col.plotly_chart(comparison_bar(results, metric, label), config=CHART_CONFIG, theme=None,
                             use_container_width=True, key=f"effort_{metric}")
    _restart_statistics(results)


def _final_route(batch: Batch, result: Result, labels: LabelMode | None = None) -> None:
    instance = batch.specification.instance
    if labels is None:
        labels = LABEL_MODES[0] if len(instance.points) <= 25 else LABEL_MODES[2]
    st.markdown(f"**{result.algorithm} · {result.distance:,.2f} units**")
    st.caption(result.termination)
    _route_chart(instance, result.tour, "Returned route", COLORS[result.algorithm], labels, f"final_{result.algorithm}")


def _route_chart(instance: Instance, tour: Tour, name: str, color: str, labels: LabelMode, key: str) -> None:
    st.plotly_chart(
        route_figure(instance, tour, name=name, color=color, labels=labels, height=310),
        config=MAP_CONFIG, theme=None, use_container_width=True, key=key,
    )


def _restart_statistics(results: tuple[Result, ...]) -> None:
    for result in results:
        if not result.restarts:
            continue
        with st.expander("Random-restart search statistics"):
            st.write(f"Best search: {result.best_run + 1} · Total evaluations: {result.evaluations:,} · "
                     f"Total accepted moves: {result.accepted:,}")
            st.dataframe(pd.DataFrame([
                {"Search": item.index + 1, "Seed": str(item.seed) if item.seed is not None else "Shared start",
                 "Start at evaluation": item.first_evaluation, "Evaluations": item.evaluations,
                 "Accepted": item.accepted, "Start": round(item.starting_distance, 3),
                 "Final": round(item.final_distance, 3), "Stopped because": item.reason}
                for item in result.restarts
            ]), hide_index=True, use_container_width=True)
