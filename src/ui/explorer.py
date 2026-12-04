"""Saved-trace playback with Streamlit's timed fragments."""

from functools import lru_cache
from time import monotonic

import pandas as pd
import streamlit as st

from ..search import ANNEALING, Frame, Result, move_tolerance
from ..visualization import CHART_CONFIG, COLORS, MAP_CONFIG, STOP_LEGEND, LabelMode, progress_figure, route_figure
from .decisions import Candidate, adjacent_key_events, candidate_for, decision, key_event_indices
from .lab import get_specification, map_labels
from .state import Batch, matching_batch, matrix_for


def _seek(index: int) -> None:
    st.session_state.frame_index = index
    st.session_state.playing = False


def _seek_from_slider(displayed_index: int) -> None:
    state = st.session_state
    requested = state.frame_slider - 1
    # Timer requests can echo the slider's displayed value as a widget change.
    # A seek must change the position on the slider for the active frame.
    if displayed_index == state.frame_index and requested != displayed_index:
        _seek(requested)


def _pause() -> None:
    st.session_state.playing = False


def _step(offset: int, last: int) -> None:
    _seek(max(0, min(last, st.session_state.frame_index + offset)))


def _play(last: int, interval: float) -> None:
    state = st.session_state
    if state.frame_index == last:
        state.frame_index = 0
    state.playing = True
    state.playback_due = monotonic() + interval


def explorer() -> None:
    spec, _ = get_specification()
    batch = matching_batch(spec) if spec else None
    if not batch:
        st.info("Run the current configuration in Route Playground or Compare Algorithms to record a trace.")
        return
    available = tuple(r.algorithm for r in batch.results if r.frames)
    if not available:
        st.info("Set Trace detail to Sampled or Detailed in Run settings and run the search again.")
        return
    header = st.columns([1.2, 1.5, 1], vertical_alignment="bottom")
    method = header[0].selectbox("Algorithm", available, key="play_method", on_change=_seek, args=(0,))
    view = header[1].selectbox("Route shown", ("Current", "Best-so-far", "Initial", "Returned"), key="route_view")
    rate = header[2].select_slider("Playback speed", options=(1, 2, 4), value=2,
                                  format_func=lambda speed: f"{speed} {'frame' if speed == 1 else 'frames'}/s",
                                  help="Playback advances one recorded frame at a time. Rendering can slow the target rate.",
                                  key="playback_speed")
    display, overlay = st.columns(2, vertical_alignment="center")
    with display:
        labels = map_labels(batch.specification.instance)
    show_proposal = overlay.toggle(
        "Show proposed move", key="show_proposed", disabled=view != "Current",
        help="Overlay inspected and rejected moves on the Current route. Accepted changes are highlighted automatically.",
    )
    result = next(r for r in batch.results if r.algorithm == method)
    state = st.session_state
    if state.frame_index >= len(result.frames):
        _seek(0)
    interval = 1 / rate
    if state.playing and state.get("playback_interval") != interval:
        state.playback_due = monotonic() + interval
    state.playback_interval = interval
    _trace_summary(batch, result)
    _playback(batch, result, view, interval, labels, show_proposal)
    with st.expander("Step log"):
        settings = batch.specification.settings
        rows = []
        for idx, item in enumerate(result.frames, start=1):
            label, _, reason = decision(item, result, settings)
            rows.append({"Playback frame": idx, "Evaluations so far": item.evaluation, "Event": label, "Why": reason})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=245)
    with st.expander("Whole-run charts"):
        for measure in ("current_distance", "best_distance", "temperature"):
            if measure == "temperature" and result.algorithm != ANNEALING:
                continue
            st.plotly_chart(progress_figure((result,), measure), config=CHART_CONFIG, theme=None,
                            use_container_width=True, key=f"explorer_{measure}")


def _trace_summary(batch: Batch, result: Result) -> None:
    spec = batch.specification
    coverage = "Complete" if result.trace_complete else "Sampled"
    st.caption(f"**Evaluation budget** · {spec.settings.budget:,}  |  "
               f"**Actual evaluations** · {result.evaluations:,}  |  "
               f"**Recorded playback frames** · {len(result.frames):,}",
               help="The budget is the evaluation ceiling. One evaluation scores one candidate. "
                    "Playback frames can also record search events.")
    st.caption(f"**Requested trace mode** · {spec.trace}  |  **Effective trace coverage** · {coverage}")
    if result.trace_complete:
        st.caption("Every evaluated candidate and recorded search decision is included. Playback frames also include "
                   "search events such as the end of a scan.")
        return
    window = f" in windows of {result.decision_window:,} evaluations" if result.decision_window is not None else ""
    explanation = (
        f"Regular candidate snapshots every {result.stride:,} evaluations, plus the first and last evaluated candidates, "
        f"search boundaries, and representative examples from selected decision categories{window}. "
        "Key-event jumps can only reach recorded decisions."
    )
    if spec.trace == "Detailed":
        explanation = "The complete history exceeded Detailed mode's frame or estimated trace-storage limits. " + explanation
    st.caption(explanation)


def _playback(
    batch: Batch, result: Result, view: str, interval: float, labels: LabelMode, show_proposal: bool,
) -> None:
    state = st.session_state
    scheduled = state.playing
    last = len(result.frames) - 1
    key_events = key_event_indices(result)
    cached_route = lru_cache(maxsize=1)(route_figure)

    @st.fragment(run_every=interval if scheduled else None)
    def controls_and_frame() -> None:
        if scheduled != state.playing:
            # Changing the timer registration requires a full run in Streamlit 1.44.
            st.rerun()
        now = monotonic()
        if state.playing and now >= state.playback_due:
            state.frame_index += 1
            # Keep the timer cadence through small delays. After a late tick,
            # give the current frame time to render without skipping any frames.
            state.playback_due = max(state.playback_due + interval, now + interval / 2)
            if state.frame_index == last:
                state.playing = False
                st.rerun()
        index = state.frame_index
        a, b, c, d, e = st.columns([1, 1, 1.3, 1.3, 1.3])
        a.button("Play", key="play", disabled=state.playing, on_click=_play, args=(last, interval),
                 use_container_width=True)
        b.button("Pause", key="pause", disabled=not state.playing, on_click=_pause, use_container_width=True)
        c.button("Step backward", key="step_backward", disabled=index == 0, on_click=_step,
                 args=(-1, last), use_container_width=True)
        d.button("Step forward", key="step_forward", disabled=index == last, on_click=_step,
                 args=(1, last), use_container_width=True)
        e.button("Restart playback", key="restart_playback", on_click=_seek, args=(0,), use_container_width=True)
        previous, following = adjacent_key_events(key_events, index)
        back, forward = st.columns(2)
        help_text = "Key-event jumps skip ordinary candidate inspections. Step forward visits every retained frame."
        if not result.trace_complete:
            help_text += " Jumps cover recorded key events only. Sampling can omit intervening decisions."
        back.button("Previous key event", key="previous_key_event", disabled=previous is None,
                    on_click=_seek, args=(previous,), help=help_text, use_container_width=True)
        forward.button("Next key event", key="next_key_event", disabled=following is None,
                       on_click=_seek, args=(following,), help=help_text, use_container_width=True)
        if following is not None:
            label, _, _ = decision(result.frames[following], result, batch.specification.settings)
            skipped = following - index - 1
            st.caption(f"Next key event · Frame {following + 1:,} · {label} · "
                       f"Skips {skipped:,} recorded {'frame' if skipped == 1 else 'frames'}")
        st.slider("Playback frame", 1, last + 1, value=index + 1, key="frame_slider",
                  on_change=_seek_from_slider, args=(index,),
                  help="Seeking pauses playback at the selected frame.")
        _display_frame(batch, result, view, index, labels, show_proposal, cached_route)

    controls_and_frame()


def _display_frame(
    batch: Batch, result: Result, view: str, index: int, labels: LabelMode, show_proposal: bool, cached_route,
) -> None:
    instance, settings = batch.specification.instance, batch.specification.settings
    frame = result.frames[index]
    tour = {"Current": frame.current, "Best-so-far": frame.best, "Initial": result.initial, "Returned": result.tour}[view]
    candidate = candidate_for(frame, instance, matrix_for(instance), settings.operator)
    accepted_overlay = candidate is not None and view == "Current" and frame.before is not None
    proposal_overlay = candidate is not None and view == "Current" and frame.before is None and show_proposal
    label, badge, reason = decision(frame, result, settings)
    with st.container(border=True):
        plot, stats = st.columns([1.85, 1], gap="large")
        with plot:
            st.plotly_chart(
                cached_route(instance, tour, name=f"{view} route", color=COLORS[result.algorithm],
                             labels=labels, before=candidate.before if accepted_overlay else None,
                             proposed=candidate.tour if proposal_overlay else None,
                             affected=candidate.affected if accepted_overlay or proposal_overlay else (),
                             worse=accepted_overlay and frame.event == "Accepted longer", height=390),
                config=MAP_CONFIG, theme=None, key="explorer_map", use_container_width=True,
            )
            st.caption(STOP_LEGEND)
            if proposal_overlay:
                st.caption("Circles mark affected stops. Dashed edges would be removed and purple edges would be "
                           "added. Visit numbers still follow the current route.")
            elif accepted_overlay:
                st.caption("Circles mark affected stops. Dashed edges show what was removed. Visit numbers follow "
                           "the route after acceptance.")
        with stats:
            st.caption(
                f"Frame {index + 1:,} of {len(result.frames):,} · "
                f"Neighbor evaluations {frame.evaluation:,} of {result.evaluations:,}"
                + (f" · Search {frame.restart + 1}" if frame.restart is not None else "")
            )
            st.markdown(f":{badge}-badge[{label}]")
            st.write(reason)
            if candidate is not None:
                _show_candidate(frame, candidate, settings.operator)
            else:
                st.caption("This frame has no individual candidate move.")
            st.markdown(
                f"**Actual current distance** · {frame.current_distance:,.3f} units  \n"
                f"**Best-so-far distance** · {frame.best_distance:,.3f} units"
            )
            if frame.event in ("Inspected", "Rejected"):
                st.caption("The current route stays as it was before this decision.")
            if result.algorithm == ANNEALING:
                _show_annealing(frame)
                st.caption("Annealing explores from the current route and remembers the shortest route it has seen.")


def _show_candidate(frame: Frame, candidate: Candidate, operator: str) -> None:
    delta = frame.delta
    tolerance = move_tolerance(candidate.before_distance)
    if delta < -tolerance:
        change = f"**Potential improvement** · {-delta:,.3f} units"
    elif delta > tolerance:
        change = f"**Potential increase** · {delta:,.3f} units"
    else:
        change = "**Potential change** · Equal cost within numerical tolerance"
    st.markdown(
        f"**Proposed move · {operator}**  \n{candidate.description}\n\n"
        f"**Distance before the move** · {candidate.before_distance:,.3f} units  \n"
        f"**Proposed candidate distance** · {candidate.distance:,.3f} units  \n{change}"
    )


def _show_annealing(frame: Frame) -> None:
    if frame.temperature is None:
        return
    st.markdown(f"**Temperature** · {frame.temperature:,.6g}")
    if frame.move is None:
        return
    if frame.draw is None:
        st.caption("Automatically accepted. Shorter and equal-cost moves require no random draw.")
        return
    passed = frame.draw < frame.probability
    st.markdown(
        f"**Acceptance probability** · {frame.probability:.4%}  \n"
        f"**Random draw** · {frame.draw:.4%}  \n"
        f"**Acceptance test** · {'Passed' if passed else 'Failed'}"
    )
    with st.expander("How the acceptance test works"):
        st.write("The probability exp(−Δ/T) uses the proposed distance increase Δ and the temperature T. "
                 "Larger increases and cooler temperatures lower the chance of acceptance. "
                 "A draw passes when it is below the probability, using the values before display rounding.")
