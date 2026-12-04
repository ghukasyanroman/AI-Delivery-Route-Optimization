"""Read saved results and run small, paired experiments on demand."""

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from ..experiments import (
    BENCHMARK_SETTINGS, SUMMARY_METRICS, ExperimentMap, paired_summary, run_experiments, summarize,
)
from ..maps import random_map
from ..search import STEEPEST
from ..tsp import MIN_LOCATIONS
from ..visualization import CHART_CONFIG, benchmark_figure, benchmark_html

DATA = Path(__file__).resolve().parents[2] / "data"


@st.cache_data(max_entries=1, show_spinner=False)
def benchmark() -> tuple[pd.DataFrame, dict]:
    return pd.read_csv(DATA / "benchmark.csv"), json.loads((DATA / "methodology.json").read_text(encoding="utf-8"))


def experiments_page() -> None:
    mode = st.radio("Experiment source", ("Full benchmark", "Repeat a small experiment"),
                    horizontal=True, key="experiment_source")
    if mode == "Full benchmark":
        try:
            results, metadata = benchmark()
        except FileNotFoundError:
            st.error("Saved results are unavailable. Generate them with python -m experiments.run.")
        else:
            a, b, c = st.columns(3)
            a.metric("Random maps", metadata["maps"])
            b.metric("Paired trials per map", metadata["trials_per_map"])
            c.metric("Recorded algorithm runs", len(results))
            settings = metadata["settings"]
            st.caption(
                f"{settings['operator']} · up to {settings['budget']:,} evaluations per method · "
                f"map seed {metadata['map_master_seed']} · trial seed {metadata['trial_master_seed']}. "
                "In each paired trial, the methods share a map and starting route. "
                "The recorded runtimes describe the machine that generated this dataset."
            )
            _report(results, "benchmark")
    else:
        _quick_experiment()
    with st.expander("Reproduce the full benchmark"):
        st.code("python -m experiments.run --output reproduced/full --plots", language="bash")
        st.markdown(
            "The runner tests six maps at each of 10, 25, 50, 100 and 200 locations. "
            "Every trial uses one seeded random starting tour for all four methods. "
            "The runner warms up each method per map and measures runtime in a separate trace-free run. "
            "Only the 10-location maps have Held–Karp optima. "
            "Compare paired differences to control for variation in map difficulty."
        )


def _quick_experiment() -> None:
    instance = st.session_state.instance
    with st.form("quick_experiment"):
        a, b, c = st.columns(3)
        source = a.selectbox("Map source", ("Current delivery map", "New seeded map"))
        size = b.selectbox("New map size", (10, 25, 50, 100, 200))
        seed = c.number_input("Experiment seed", 0, 2**32 - 1, 42)
        a, b, c = st.columns(3)
        trials = a.slider("Paired trials", 2, 5, 3)
        operator = b.selectbox("Experiment neighborhood", ("2-opt", "Swap"))
        budget = c.number_input("Per-method budget", 1, 30_000, 5_000, step=1_000)
        st.caption("Runs all four methods on one map. Larger budgets can take a few seconds.")
        submitted = st.form_submit_button("Run small experiment", type="primary")
    if submitted:
        active = instance if source == "Current delivery map" else random_map(size, seed)
        if len(active.points) < MIN_LOCATIONS:
            st.error("Choose a map containing at least five locations.")
        else:
            item = ExperimentMap("current" if source == "Current delivery map" else f"seed-{seed}",
                                 seed if source == "New seeded map" else None, active)
            with st.spinner("Running paired trials…"):
                results = run_experiments(
                    [item], trials, replace(BENCHMARK_SETTINGS, operator=operator, budget=budget),
                    trial_master=seed, separate_timing=False,
                )
            st.session_state.quick_results = results
            st.session_state.quick_map = active
    if "quick_results" in st.session_state:
        results = st.session_state.quick_results
        st.caption(f"Last completed experiment · {results['map_size'].iloc[0]} locations · "
                   f"{results['neighborhood'].iloc[0]} · {results['trial'].nunique()} trials")
        if results["map_id"].iloc[0] == "current" and instance != st.session_state.quick_map:
            st.info("These results are from the previous delivery map.")
        _report(results, "interactive")


def _report(results: pd.DataFrame, prefix: str) -> None:
    sizes = sorted(results["map_size"].unique())
    chosen_sizes = st.multiselect("Show map sizes", sizes, default=sizes, key=f"{prefix}_sizes_{sizes}")
    if not chosen_sizes:
        st.info("Select at least one map size.")
        return
    filtered = results[results["map_size"].isin(chosen_sizes)]
    summary = summarize(filtered)
    charts, tables, paired = st.tabs(("Charts", "Summary and raw results", "Paired differences"))
    with charts:
        name = st.selectbox("Metric", tuple(SUMMARY_METRICS), format_func=SUMMARY_METRICS.get, key=f"{prefix}_metric")
        if not (summary["metric"].eq(name) & summary["mean"].notna()).any():
            st.info("Exact optimum not computed for these maps. Exact gaps and optimal-hit rates are unavailable.")
        else:
            st.plotly_chart(benchmark_figure(summary, name), config=CHART_CONFIG, theme=None, use_container_width=True)
    with tables:
        pretty = summary.assign(metric=summary["metric"].map(SUMMARY_METRICS))
        st.dataframe(pretty, hide_index=True, use_container_width=True)
        st.caption("SD is the sample standard deviation. A blank statistic is unavailable or undefined.")
        with st.expander("Show raw trials"):
            st.dataframe(filtered, hide_index=True, use_container_width=True)
    with paired:
        reference = st.selectbox("Reference method", tuple(sorted(filtered.algorithm.unique())),
                                 index=tuple(sorted(filtered.algorithm.unique())).index(STEEPEST),
                                 key=f"{prefix}_reference")
        differences = paired_summary(filtered, reference)
        st.caption("Each value is method distance minus reference distance on the same map and trial. Negative values are shorter.")
        st.dataframe(differences, hide_index=True, use_container_width=True)
    a, b, c = st.columns(3)
    a.download_button("Download raw CSV", filtered.to_csv(index=False), f"{prefix}_trials.csv", "text/csv",
                      on_click="ignore", use_container_width=True)
    b.download_button("Download summary CSV", summary.to_csv(index=False), f"{prefix}_summary.csv", "text/csv",
                      on_click="ignore", use_container_width=True)
    if c.button("Prepare offline charts", key=f"{prefix}_make_html", use_container_width=True):
        c.download_button("Download chart HTML", benchmark_html(summary), f"{prefix}_charts.html", "text/html",
                          key=f"{prefix}_html", on_click="ignore", use_container_width=True)
