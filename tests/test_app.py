"""Integration tests for Streamlit page entries and session interactions."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from src.demo_scenarios import LOCAL_START, SCENARIOS
from src.search import ANNEALING, RESTART, STEEPEST
from src.tsp import Instance
from src.ui import explorer as explorer_module
from src.ui import state as state_module
from src.visualization import stop_name

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app():
    return clean(AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run())


def clean(app):
    assert not app.exception, [exception.message for exception in app.exception]
    return app


def button(app, label):
    return next(widget for widget in app.button if widget.label == label)


def page(app, label):
    return clean(app.radio(key="navigation").set_value(label).run())


def map_spec(app, key):
    chart = next(el for el in app.get("plotly_chart") if el.proto.id.endswith(f"-{key}"))
    return json.loads(chart.proto.spec)


def map_traces(app, key):
    return {trace["name"]: trace for trace in map_spec(app, key)["data"]}


def load_scenario(app, prefix):
    app.selectbox(key="scenario_picker").set_value(next(name for name in SCENARIOS if name.startswith(prefix)))
    clean(button(app, "Load Demo Scenario").click().run())


def test_all_pages_open_and_full_benchmark_loads(app):
    assert button(app, "Run optimization").disabled is False
    for label in app.radio(key="navigation").options[1:]:
        page(app, label)
        if label == "Experiments and Insights":
            assert any(metric.label == "Recorded algorithm runs" and metric.value == "1200" for metric in app.metric)
    assert any("December 5, 2026" in item.value for item in app.markdown)


def test_comparison_and_playback_reuse_results(app):
    clean(button(app, "Run optimization").click().run())
    batch = app.session_state.batch
    assert len(batch.results) == 2
    page(app, "Compare Algorithms")
    assert len(app.dataframe[0].value) == 2
    assert len(app.get("plotly_chart")) >= 8
    page(app, "Algorithm Explorer")
    clean(button(app, "Step forward").click().run())
    assert app.slider(key="frame_slider").value == 2
    clean(button(app, "Step backward").click().run())
    assert app.slider(key="frame_slider").value == 1
    clean(app.slider(key="frame_slider").set_value(4).run())
    assert app.slider(key="frame_slider").value == 4
    clean(button(app, "Restart playback").click().run())
    assert app.slider(key="frame_slider").value == 1
    assert app.session_state.batch is batch
    page(app, "Compare Algorithms")
    clean(app.selectbox(key="operator").set_value("Swap").run())
    assert not app.dataframe
    assert any("settings or shared start changed" in info.value for info in app.info)
    clean(button(app, "Run comparison").click().run())
    assert app.session_state.batch.specification.settings.operator == "Swap"


def test_map_builder_changes_map_explicitly_and_survives_navigation(app):
    original = app.session_state.instance
    original_seed = app.session_state.initial_seed
    clean(button(app, "New random starting route").click().run())
    assert app.session_state.initial_seed == original_seed + 1 and app.session_state.instance == original
    clean(button(app, "Generate map").click().run())
    generated = app.session_state.instance
    assert len(generated.points) == 25
    page(app, "Learn and About")
    page(app, "Route Playground")
    assert app.session_state.instance == generated
    revision = app.session_state.revision
    clean(app.selectbox(key=f"location_{revision}").set_value(1).run())
    clean(app.number_input(key=f"move_{revision}_1_x").set_value(42.5).run())
    clean(button(app, "Save coordinates").click().run())
    assert app.session_state.instance.points[1][0] == 42.5
    revision = app.session_state.revision
    clean(app.selectbox(key=f"location_{revision}").set_value(1).run())
    clean(button(app, "Set as depot").click().run())
    assert app.session_state.instance.depot == 1
    revision = app.session_state.revision
    assert app.selectbox(key=f"location_{revision}").options[:3] == ["A", "Depot", "B"]
    clean(button(app, "Remove point").click().run())
    assert len(app.session_state.instance.points) == 24 and app.session_state.instance.depot == 0
    clean(button(app, "Clear map").click().run())
    assert app.session_state.instance == Instance(())
    clean(button(app, "Add point").click().run())
    assert app.session_state.instance == Instance(((50, 50),))
    clean(button(app, "Reset to example").click().run())
    assert app.session_state.instance == original


def test_demo_restores_fixed_start_and_navigation_preserves_state(app):
    scenario = next(name for name in SCENARIOS if name.startswith("C"))
    app.selectbox(key="scenario_picker").set_value(scenario)
    clean(button(app, "Load Demo Scenario").click().run())
    clean(button(app, "Run optimization").click().run())
    batch = app.session_state.batch
    assert batch.specification.start == LOCAL_START
    assert batch.specification.settings == SCENARIOS[scenario].settings
    page(app, "Algorithm Explorer")
    clean(app.selectbox(key="play_method").set_value(ANNEALING).run())
    clean(app.slider(key="frame_slider").set_value(3).run())
    assert any("Worse move accepted" in item.value for item in app.markdown)
    assert any("30.3308%" in item.value and "3.1846%" in item.value and "Passed" in item.value for item in app.markdown)
    page(app, "Experiments and Insights")
    page(app, "Route Playground")
    assert app.session_state.batch is batch
    assert app.selectbox(key="scenario_picker").value == scenario


def test_small_experiment_runs_only_on_request(app):
    page(app, "Experiments and Insights")
    clean(app.radio(key="experiment_source").set_value("Repeat a small experiment").run())
    assert "quick_results" not in app.session_state
    clean(button(app, "Run small experiment").click().run())
    results = app.session_state.quick_results
    assert len(results) == 12
    assert results.groupby("trial").starting_tour.nunique().eq(1).all()


def test_single_method_without_trace_can_view_returned_map_and_restart_stats(app):
    clean(app.multiselect(key="methods").set_value([RESTART]).run())
    clean(app.selectbox(key="trace").set_value("Off").run())
    clean(button(app, "Run optimization").click().run())
    assert len(app.get("plotly_chart")) == 2
    assert len(app.dataframe) == 2
    assert not app.session_state.batch.results[0].frames


def test_explorer_overlay_and_maps_follow_the_selected_route(app):
    clean(app.selectbox(key="trace").set_value("Sampled").run())
    clean(button(app, "Run optimization").click().run())
    batch = app.session_state.batch
    starting = map_traces(app, "play_map")["Delivery stops"]
    page(app, "Compare Algorithms")
    exact = map_traces(app, "reference_route")["Delivery stops"]["text"]
    assert exact == [f"{name.split()[0]} ({batch.exact.tour.index(i) + 1})"
                     for i, name in zip(batch.specification.instance.stops, starting["text"])]
    page(app, "Algorithm Explorer")
    assert any("**Requested trace mode** · Sampled" in item.value and "**Effective trace coverage** · Complete" in item.value
               for item in app.caption)
    assert any("Every evaluated candidate and recorded search decision" in item.value for item in app.caption)
    assert all("Regular candidate snapshots" not in item.value for item in app.caption)
    assert any("no individual candidate" in item.value for item in app.caption)
    clean(app.toggle(key="show_proposed").set_value(True).run())
    clean(button(app, "Step forward").click().run())
    inspected = map_traces(app, "explorer_map")
    assert inspected["Delivery stops"]["text"] == starting["text"]
    assert "Proposed addition" in inspected and "Proposed removal" in inspected
    assert any("Candidate inspected" in item.value for item in app.markdown)
    assert any("stays as it was" in item.value for item in app.caption)
    assert "Candidate inspected" in set(app.dataframe[0].value["Event"])
    for view in ("Initial", "Best-so-far"):
        clean(app.selectbox(key="route_view").set_value(view).run())
        assert map_traces(app, "explorer_map")["Delivery stops"]["text"] == starting["text"]
    clean(app.selectbox(key="route_view").set_value("Returned").run())
    returned = map_traces(app, "explorer_map")
    assert "Proposed addition" not in returned
    assert returned["Delivery stops"]["text"] != starting["text"]
    clean(app.selectbox(key="map_label_mode").set_value("Labels hidden").run())
    stops = map_traces(app, "explorer_map")["Delivery stops"]
    assert stops["mode"] == "markers"
    assert "Stop A" in stops["customdata"][0] and "Visit" in stops["customdata"][0]
    page(app, "Route Playground")
    assert app.selectbox(key="map_label_mode").value == "Labels hidden"


def test_playback_cursor_and_slider_agree_after_clock_tick_and_pause(app, monkeypatch):
    clock = 10.0
    monkeypatch.setattr(explorer_module, "monotonic", lambda: clock)
    clean(button(app, "Run optimization").click().run())
    page(app, "Algorithm Explorer")
    clean(button(app, "Play").click().run())
    assert app.session_state.playing
    clock += 1
    clean(app.run())
    assert app.slider(key="frame_slider").value == app.session_state.frame_index + 1 == 2
    clean(button(app, "Pause").click().run())
    clock += 1
    clean(app.run())
    assert not app.session_state.playing
    assert app.slider(key="frame_slider").value == app.session_state.frame_index + 1 == 2


def test_slider_echo_and_stale_callback_keep_playback_active(monkeypatch):
    state = SimpleNamespace(frame_index=20, frame_slider=21, playing=True)
    monkeypatch.setattr(explorer_module, "st", SimpleNamespace(session_state=state))
    explorer_module._seek_from_slider(20)
    assert (state.frame_index, state.playing) == (20, True)
    state.frame_slider = 20
    explorer_module._seek_from_slider(19)
    assert (state.frame_index, state.playing) == (20, True)
    state.frame_slider = 7
    explorer_module._seek_from_slider(20)
    assert (state.frame_index, state.playing) == (6, False)


def test_late_playback_tick_advances_one_frame_and_playback_speed_preserves_batch(app, monkeypatch):
    clock = 10.0
    monkeypatch.setattr(explorer_module, "monotonic", lambda: clock)
    clean(button(app, "Run optimization").click().run())
    batch = app.session_state.batch
    page(app, "Algorithm Explorer")
    clean(button(app, "Play").click().run())
    clock += 10
    clean(app.run())
    assert app.slider(key="frame_slider").value == 2
    clean(app.select_slider(key="playback_speed").set_value(1).run())
    assert app.slider(key="frame_slider").value == 2
    clock += 1
    clean(app.run())
    assert app.slider(key="frame_slider").value == 3
    clean(app.slider(key="frame_slider").set_value(8).run())
    assert app.slider(key="frame_slider").value == 8 and not app.session_state.playing
    assert app.session_state.batch is batch


def test_key_event_controls_seek_pause_and_reuse_batch(app, monkeypatch):
    load_scenario(app, "C")
    clock = 10.0
    monkeypatch.setattr(explorer_module, "monotonic", lambda: clock)
    clean(button(app, "Run optimization").click().run())
    batch = app.session_state.batch
    result = next(r for r in batch.results if r.algorithm == ANNEALING)

    def unexpected_search(*args, **kwargs):
        pytest.fail("Key-event navigation reran optimization")

    monkeypatch.setattr(state_module, "run_search", unexpected_search)
    page(app, "Algorithm Explorer")
    assert button(app, "Previous key event").disabled
    assert any("Local minimum reached" in c.value and "Skips 27 recorded frames" in c.value for c in app.caption)
    clean(button(app, "Step forward").click().run())
    clean(button(app, "Next key event").click().run())
    assert app.selectbox(key="play_method").value == STEEPEST
    assert any("Local minimum reached" in item.value for item in app.markdown)
    clean(button(app, "Previous key event").click().run())
    assert app.slider(key="frame_slider").value == 1
    clean(app.selectbox(key="play_method").set_value(ANNEALING).run())
    clean(button(app, "Next key event").click().run())
    assert app.slider(key="frame_slider").value == 2
    clean(button(app, "Play").click().run())
    clock += 1
    clean(button(app, "Next key event").click().run())
    assert not app.session_state.playing and app.slider(key="frame_slider").value == 3
    assert any("Worse move accepted" in item.value for item in app.markdown)
    assert "Added by acceptance" in map_traces(app, "explorer_map")
    clock += 1
    clean(app.run())
    assert app.slider(key="frame_slider").value == 3
    clean(button(app, "Next key event").click().run())
    assert app.slider(key="frame_slider").value == 4
    assert any("sets a new best-so-far" in item.value for item in app.markdown)
    clean(app.slider(key="frame_slider").set_value(len(result.frames) - 1).run())
    clean(button(app, "Next key event").click().run())
    assert app.slider(key="frame_slider").value == len(result.frames)
    assert button(app, "Next key event").disabled
    assert not button(app, "Previous key event").disabled
    assert app.session_state.batch is batch


@pytest.mark.parametrize("mode", ("Sampled", "Detailed"))
def test_explorer_displays_actual_sampling_metadata(app, mode):
    load_scenario(app, "D")
    clean(app.selectbox(key="trace").set_value(mode).run())
    clean(app.multiselect(key="methods").set_value([ANNEALING]).run())
    clean(button(app, "Run optimization").click().run())
    result, = app.session_state.batch.results
    page(app, "Algorithm Explorer")
    captions = " ".join(c.value for c in app.caption)
    assert f"**Requested trace mode** · {mode}" in captions
    assert "**Effective trace coverage** · Sampled" in captions
    assert f"Regular candidate snapshots every {result.stride:,} evaluations" in captions
    assert f"windows of {result.decision_window:,} evaluations" in captions
    assert "Key-event jumps can only reach recorded decisions" in captions
    assert ("complete history exceeded" in captions) == (mode == "Detailed")
    clean(button(app, "Next key event").click().run())
    index = app.slider(key="frame_slider").value - 1
    assert result.frames[index].event in {"Accepted shorter", "Accepted longer", "Rejected"}
    clean(button(app, "Previous key event").click().run())
    assert app.slider(key="frame_slider").value == 1


@pytest.mark.parametrize("scenario", ("C", "D"))
def test_comparison_reference_routes_match_the_saved_batch(app, scenario):
    load_scenario(app, scenario)
    clean(app.multiselect(key="methods").set_value([STEEPEST, ANNEALING]).run())
    clean(button(app, "Run optimization").click().run())
    batch = app.session_state.batch
    instance, start = batch.specification.instance, batch.specification.start
    page(app, "Compare Algorithms")
    captions = " ".join(c.value for c in app.caption)
    assert f"Starting distance · {batch.results[0].starting_distance:,.3f}" in captions
    assert all(result.initial == start for result in batch.results)
    assert list(app.dataframe[0].value["Algorithm"]) == [STEEPEST, ANNEALING]
    assert not any(chart.proto.id.endswith(f"-final_{RESTART}") for chart in app.get("plotly_chart"))
    routes = {"comparison_initial": start, **{f"final_{r.algorithm}": r.tour for r in batch.results}}
    if scenario == "C":
        assert f"Exact optimal distance · {batch.exact.distance:,.3f}" in captions
        assert "mathematically shortest round trip" in captions
        routes["reference_route"] = batch.exact.tour
    else:
        assert batch.exact is None and len(instance.points) > 12
        assert "12 total locations, including the depot" in captions
        assert not any(chart.proto.id.endswith("-reference_route") for chart in app.get("plotly_chart"))

    clean(app.selectbox(key="map_label_mode").set_value("Stop names with visit order").run())
    initial = map_spec(app, "comparison_initial")["layout"]
    for key, tour in routes.items():
        spec = map_spec(app, key)
        line, stops, depot = spec["data"]
        assert list(zip(line["x"], line["y"])) == list(instance.route_points(tour))
        assert stops["text"] == [f"{stop_name(instance, i)} ({tour.index(i) + 1})" for i in instance.stops]
        assert list(zip(depot["x"], depot["y"])) == [instance.points[instance.depot]]
        for key in ("height", "xaxis", "yaxis"):
            assert spec["layout"][key] == initial[key]

    clean(app.selectbox(key="operator").set_value("Swap").run())
    assert not app.get("plotly_chart") and not app.dataframe
