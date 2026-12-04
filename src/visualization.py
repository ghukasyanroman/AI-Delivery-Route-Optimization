"""Offline Plotly figures shared by Streamlit and the benchmark runner."""

from html import escape
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html

from .experiments import SUMMARY_METRICS
from .search import ANNEALING, FIRST, RESTART, STEEPEST, Frame, Result
from .tsp import Instance, Tour

INK = "#172e2e"
MUTED = "#48615d"
GRID = "#e5eeea"
TEAL = "#08786b"
EMBER = "#a74013"
PROPOSED = "#7448a8"
COLORS = {STEEPEST: TEAL, FIRST: "#2365af", RESTART: "#7448a8", ANNEALING: "#a84e15"}
MAP_CONFIG = {"displaylogo": False, "scrollZoom": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
CHART_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
LabelMode = Literal["Stop names only", "Stop names with visit order", "Labels hidden"]
LABEL_MODES = ("Stop names with visit order", "Stop names only", "Labels hidden")
STOP_LEGEND = "**A** identifies a delivery stop. **(1)** means it is visited first on the route shown."


def stop_name(instance: Instance, location: int) -> str:
    """Name delivery stops in map order, skipping the depot."""
    if location == instance.depot:
        return "Depot"
    number = location + 1 - int(instance.depot is not None and instance.depot < location)
    name = ""
    while number:
        number, letter = divmod(number - 1, 26)
        name = chr(ord("A") + letter) + name
    return name


def _figure(height: int, x: str = "", y: str = "", *, map_view: bool = False) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        template="plotly_white", height=height, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font={"family": "system-ui, sans-serif", "size": 13, "color": INK},
        margin={"t": 14, "l": 12, "r": 18, "b": 12}, legend={"orientation": "h", "y": -0.2},
        xaxis={"title": x, "gridcolor": GRID, "zeroline": False, "fixedrange": False},
        yaxis={"title": y, "gridcolor": GRID, "zeroline": False, "fixedrange": False},
        hoverlabel={"font_size": 14}, dragmode="pan" if map_view else "zoom",
    )
    return figure


def _edges(instance: Instance, tour: Tour) -> set[tuple[int, int]]:
    loop = instance.closed(tour)
    return {tuple(sorted((a, b))) for a, b in zip(loop, loop[1:])}


def _draw_edges(figure: go.Figure, instance: Instance, edges: set, name: str, color: str, dash: str) -> None:
    x, y = [], []
    for a, b in sorted(edges):
        x.extend((instance.points[a][0], instance.points[b][0], None))
        y.extend((instance.points[a][1], instance.points[b][1], None))
    if x:
        figure.add_scatter(x=x, y=y, mode="lines", line={"color": color, "dash": dash, "width": 3},
                           name=name, hoverinfo="skip")


def route_figure(
    instance: Instance,
    tour: Tour | None = None,
    *,
    name: str = "Route",
    color: str = TEAL,
    labels: LabelMode = "Stop names with visit order",
    before: Tour | None = None,
    proposed: Tour | None = None,
    affected: Tour = (),
    worse: bool = False,
    height: int = 400,
) -> go.Figure:
    fig = _figure(height, "X coordinate", "Y coordinate", map_view=True)
    if tour is not None:
        x, y = zip(*instance.route_points(tour))
        comparing_move = before is not None or proposed is not None
        fig.add_scatter(x=x, y=y, mode="lines", line={"color": color, "width": 2.5},
                        name=name, hoverinfo="skip", opacity=0.38 if comparing_move else 0.82)
        if proposed is not None:
            original, updated = _edges(instance, tour), _edges(instance, proposed)
            _draw_edges(fig, instance, original - updated, "Proposed removal", "#64748b", "dash")
            _draw_edges(fig, instance, updated - original, "Proposed addition", PROPOSED, "solid")
        elif before is not None:
            original, updated = _edges(instance, before), _edges(instance, tour)
            _draw_edges(fig, instance, original - updated, "Removed by acceptance", "#64748b", "dash")
            _draw_edges(fig, instance, updated - original, "Added by acceptance", EMBER if worse else TEAL, "solid")
    if affected:
        x, y = zip(*(instance.points[i] for i in affected))
        fig.add_scatter(x=x, y=y, mode="markers", name="Affected stops", hoverinfo="skip",
                        marker={"symbol": "circle-open", "size": 17,
                                "color": PROPOSED if proposed is not None else EMBER if worse else TEAL,
                                "line": {"width": 2}})
    visit = {stop: i for i, stop in enumerate(tour or (), start=1)}
    stops = instance.stops
    if stops:
        x, y = zip(*(instance.points[i] for i in stops))
        names = [stop_name(instance, i) for i in stops]
        visible = labels != "Labels hidden"
        fig.add_scatter(
            x=x, y=y, mode="markers+text" if visible else "markers", name="Delivery stops",
            marker={"color": "#284741", "size": 9 if visible else 6, "line": {"color": "white", "width": 1}},
            text=[f"{letter} ({visit[i]})" if labels == "Stop names with visit order" and i in visit else letter
                  for i, letter in zip(stops, names)],
            textposition="top center",
            customdata=[f"Stop {letter}" + (f" · Visit {visit[i]}" if i in visit else "")
                        for i, letter in zip(stops, names)],
            hovertemplate="%{customdata}<br>X %{x:.2f} · Y %{y:.2f}<extra></extra>",
        )
    if instance.depot is not None:
        x, y = instance.points[instance.depot]
        fig.add_scatter(
            x=[x], y=[y], mode="markers+text", text=["Depot"],
            textposition="top center", name="Depot",
            marker={"color": EMBER, "size": 15, "symbol": "diamond", "line": {"color": "white", "width": 1.5}},
            hovertemplate="Depot<br>X %{x:.2f} · Y %{y:.2f}<extra></extra>",
        )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    if instance.points:
        xs, ys = zip(*instance.points)
        padding = max(2, (max(max(xs) - min(xs), max(ys) - min(ys))) * 0.12)
        fig.update_xaxes(range=(min(xs) - padding, max(xs) + padding))
        fig.update_yaxes(range=(min(ys) - padding, max(ys) + padding))
    fig.update_layout(uirevision=(instance.points, instance.depot).__repr__())
    return fig


def progress_figure(results: tuple[Result, ...], measure: str, frame: Frame | None = None) -> go.Figure:
    names = {"current_distance": "Current distance", "best_distance": "Best-so-far distance", "temperature": "Temperature"}
    fig = _figure(350, "Neighbor evaluations", names[measure])
    for result in results:
        frames = [item for item in result.frames if getattr(item, measure) is not None]
        if not frames:
            continue
        color = COLORS[result.algorithm]
        fig.add_scatter(
            x=[item.evaluation for item in frames], y=[getattr(item, measure) for item in frames],
            mode="lines+markers" if len(frames) < 3 else "lines",
            line={"color": color, "width": 2.5, "shape": "linear" if measure == "temperature" else "hv"},
            name=result.algorithm, hovertemplate="%{x:,} evaluations<br>%{y:.4g}<extra>%{fullData.name}</extra>",
        )
        if measure != "temperature":
            for item in frames:
                if item.event == "Restart":
                    fig.add_vline(x=item.evaluation, line_dash="dot", line_color=color, opacity=0.45)
    if frame is not None:
        fig.add_vline(x=frame.evaluation, line_color="#5c6d69", line_dash="dash")
    fig.update_xaxes(rangemode="tozero")
    return fig


def comparison_bar(results: tuple[Result, ...], metric: str, label: str) -> go.Figure:
    fig = _figure(320, y=label)
    fig.add_bar(
        x=[result.algorithm for result in results], y=[getattr(result, metric) for result in results],
        marker_color=[COLORS[result.algorithm] for result in results],
        hovertemplate="%{x}<br>%{y:,.3f}<extra></extra>",
    )
    fig.update_yaxes(rangemode="tozero")
    return fig


def benchmark_figure(summary: pd.DataFrame, metric: str) -> go.Figure:
    fig = _figure(360, "Total locations (including depot)", SUMMARY_METRICS[metric])
    selected = summary.loc[(summary["metric"] == metric) & summary["mean"].notna()]
    for method, group in selected.groupby("algorithm", sort=False):
        fig.add_bar(x=group["map_size"].astype(str), y=group["mean"], name=method,
                    marker_color=COLORS[method],
                    hovertemplate="%{x} locations<br>%{y:,.3f}<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group")
    fig.update_xaxes(type="category", categoryorder="array",
                     categoryarray=[str(size) for size in sorted(selected["map_size"].unique())])
    fig.update_yaxes(rangemode="tozero")
    return fig


def benchmark_html(summary: pd.DataFrame) -> str:
    figures = []
    for i, (name, title) in enumerate(SUMMARY_METRICS.items()):
        if not (summary["metric"].eq(name) & summary["mean"].notna()).any():
            continue
        figures.append(f"<h2>{escape(title)}</h2>")
        figures.append(to_html(
            benchmark_figure(summary, name), full_html=False, include_plotlyjs=True if not i else False,
            config=CHART_CONFIG,
        ))
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width, initial-scale=1"><title>Route Lab benchmark charts</title>'
        '<style>body{font:16px system-ui;color:#172e2e;max-width:1050px;margin:2rem auto;padding:1rem}'
        'h2{margin-top:2rem}</style><h1>Delivery Route Optimization Lab</h1>'
        '<p>Benchmark means across paired trials. Exact metrics appear only where the optimum is known.</p>'
        + "".join(figures) + "</html>"
    )
