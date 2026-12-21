"""已知跨层任务接入；地图/楼层读取真实图像，游戏输入由本地模型替代。"""
import hashlib
import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from tasks.exploration import navigation_levels as levels_adapter
from tasks.exploration.treasure import TreasureGame
from tests.test_tasks.test_navigation import FakeGame, MapAuto, use_clock
from utils.navigation_levels import normalize_floor
from utils.navigation_map import NavigationMap
from utils.navigation_connection_evidence import record_verified
from utils.treasure_route import load_route


class FloorAuto(MapAuto):
    def __init__(self, floor="1F"):
        super().__init__()
        self.floor = floor
        self.display = floor
        self.ocr_result = []
        self.floor_clicks = []
        self.switch_display_on_click = True
        self.floor_click_result = True

    def take_screenshot(self):
        if super().take_screenshot() is False:
            return False
        image = cv2.cvtColor(self.screenshot, cv2.COLOR_RGB2BGR)
        scale = image.shape[1] / 1920
        rows = {"3F": 700, "2F": 780, "1F": 860, "B1F": 940}

        def point(x, y):
            return round(x * scale), round(y * scale)

        cv2.rectangle(image, point(35, 650), point(95, 1007), (110,) * 3, -1)
        if self.display is not None:
            y = rows[normalize_floor(self.display)]
            cv2.rectangle(image, point(40, y - 40), point(90, y + 39), (240,) * 3, -1)
        if self.floor is not None:
            y = rows[normalize_floor(self.floor)] - 28
            arrow = np.array([[58, y - 6], [72, y - 6], [65, y + 8]]) * scale
            cv2.fillPoly(image, [np.rint(arrow).astype(np.int32)], (255, 220, 0))
        self.ocr_result = [{"txt": "地下1层" if floor == "B1F" else floor[:-1] + "层", "score": .99,
                            "box": (np.array([[45, y - 12], [85, y - 12],
                                               [85, y + 12], [45, y + 12]]) * scale).tolist()}
                           for floor, y in rows.items()]
        self.screenshot = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return True

    def perform_ocr(self):
        assert self.mode == "map"

    def mouse_click(self, x, y):
        self.floor_clicks.append((self.floor, self.display, x, y))
        if self.floor_click_result is False:
            return False
        rows = {"3F": 700, "2F": 780, "1F": 860, "B1F": 940}
        selected = min(rows, key=lambda floor: abs(rows[floor] - y * 1080 / self.screenshot.shape[0]))
        if self.switch_display_on_click:
            self.display = selected
        return True


class LevelGame(FakeGame):
    def __init__(self, auto):
        super().__init__(auto)
        self.actions = []
        self.outcomes = {}
        self.visible_exit = None
        self.condition_visible = Mock(side_effect=self.check_exit)

    def check_exit(self, condition):
        assert self.auto.mode == "main"  # 出口不能在地图页上验证。
        assert not self.auto.input_handler.held
        return condition.get("text") == self.visible_exit

    def execute(self, step, after_segment=None):
        if step["type"] == "interact":
            assert self.auto.mode == "main"
            assert not self.auto.input_handler.held
            self.actions.append((step["text"], after_segment))
            outcome = self.outcomes[step["text"]]
            if isinstance(outcome, BaseException):
                raise outcome
            floor, visible, status = outcome
            self.auto.floor = floor
            self.visible_exit = visible
            self.auto.position[:] = [420., 230.]
            return status
        return TreasureGame.execute(self, step, after_segment=after_segment)


def setup_building(tmp_path, floors=("1F", "2F", "3F")):
    auto = FloorAuto()
    game = LevelGame(auto)
    steps = {}
    for floor in floors:
        scope = f"测试行星/测试建筑/{floor}"
        prefix = hashlib.sha256(scope.encode("utf-8")).hexdigest()[:12]
        reference = tmp_path / f"{prefix}-reference.npz"
        NavigationMap.from_screenshot(auto.reference, cell_size=4, clearance=3,
                                     player=auto.position).save(reference)
        steps[floor] = {"type": "navigate", "target": [470, 260], "target_space": "map",
                        "map_reference": str(reference), "scope": scope,
                        "cache_dir": str(tmp_path), "target_floor": floor}
    return auto, game, steps


def edge(identity, source, destination, steps):
    return {"id": identity, "from_floor": source, "to_floor": destination,
            "entry": dict(steps[normalize_floor(source)]),
            "steps": [{"type": "interact", "text": identity, "crop": (.5, .25, .45, .5),
                       "expect": {"text": identity + "交互完成", "crop": (0, 0, 1, 1)}, "timeout": 8}],
            "exit": {"text": identity + "出口", "crop": (0, 0, 1, 1)}}


def fake_navigation(monkeypatch, auto, failures=()):
    calls = []

    def navigate(game, step, after_segment=None):
        assert auto.mode == "main" and not auto.input_handler.held
        assert "level_connections" not in step
        assert normalize_floor(auto.floor) == step["target_floor"]
        calls.append((step["target_floor"], after_segment))
        status = "no_path" if len(calls) in failures else "arrived"
        return {"status": status}

    monkeypatch.setattr(levels_adapter, "run_navigation", navigate)
    monkeypatch.setattr("tasks.exploration.navigation_levels.run_navigation", navigate)
    return calls


@pytest.mark.parametrize("floors", [("1F", "2F"), ("1F", "2F", "3F"), ("3F", "2F", "1F")])
def test_directed_connections_execute_in_order_and_require_each_exit_before_final_navigation(
        tmp_path, monkeypatch, floors):
    auto, game, steps = setup_building(tmp_path)
    auto.floor = auto.display = floors[0]
    connections = [edge(f"c{index}", source, destination, steps)
                   for index, (source, destination) in enumerate(zip(floors, floors[1:]))]
    for connection in connections:
        game.outcomes[connection["id"]] = (connection["to_floor"], connection["exit"]["text"], None)
    calls = fake_navigation(monkeypatch, auto)
    after_segment = Mock()
    result = levels_adapter.run_level_navigation(
        game, dict(steps[floors[-1]], level_connections=connections), after_segment)
    assert result["status"] == "arrived"
    assert result["completed_connections"] == [connection["id"] for connection in connections]
    assert [floor for floor, callback in calls] == list(floors)
    assert all(callback is after_segment for floor, callback in calls)
    assert all(callback is after_segment for identity, callback in game.actions)
    assert game.condition_visible.call_count == len(connections)
    assert all(state["position_confirmed"] for state in result["level_observations"])
    assert all(state.get("display_floor") == state["player_floor"]
               for state in result["level_observations"])
    assert game.last_navigation_result is result
    assert auto.mode == "main" and not auto.input_handler.held


def test_real_navigation_rebuilds_map_and_direction_controls_for_each_confirmed_floor(tmp_path, monkeypatch):
    auto, game, steps = setup_building(tmp_path, ("1F", "2F"))
    use_clock(monkeypatch, auto)
    connection = edge("上楼", "1F", "2F", steps)
    game.outcomes["上楼"] = ("2F", "上楼出口", None)
    result = levels_adapter.run_level_navigation(game, dict(steps["2F"], level_connections=[connection]))
    assert result["status"] == "arrived"
    assert len(auto.floor_clicks) == 1
    assert auto.floor_clicks[0][:2] == ("2F", "1F")
    assert [segment["target_floor"] for segment in result["segments"]] == ["1F", "2F"]
    assert all(segment["floor_verified"] and segment["calibration_probes"] >= 2
               for segment in result["segments"])
    assert np.linalg.norm(auto.position - steps["2F"]["target"]) <= 7
    assert auto.mode == "main" and not auto.input_handler.held


def test_task_adapter_persists_verified_connection_evidence_without_making_it_executable(
        tmp_path, monkeypatch):
    auto, game, steps = setup_building(tmp_path, ("1F", "2F"))
    connection = edge("上楼", "1F", "2F", steps)
    game.outcomes["上楼"] = ("2F", "上楼出口", None)
    fake_navigation(monkeypatch, auto)
    evidence = tmp_path / "evidence" / "connections.json"
    result = levels_adapter.run_level_navigation(
        game, dict(steps["2F"], level_connections=[connection], scope="测试建筑",
                   connection_evidence_path=str(evidence)))
    assert result["status"] == "arrived"
    store = json.loads(evidence.read_text(encoding="utf-8"))
    assert store["scope"] == "测试建筑"
    assert len(store["connections"]) == 1
    assert store["connections"][0]["from"] == "floor:1F"
    assert store["connections"][0]["to"] == "floor:2F"
    assert len(auto.floor_clicks) == 1
    assert auto.floor_clicks[0][:2] == ("2F", "1F")


def test_task_adapter_keeps_confirmed_floor_change_as_candidate_when_exit_is_unconfirmed(
        tmp_path, monkeypatch):
    auto, game, steps = setup_building(tmp_path, ("1F", "2F"))
    connection = edge("上楼", "1F", "2F", steps)
    game.outcomes["上楼"] = ("2F", "错误出口", None)
    fake_navigation(monkeypatch, auto)
    evidence = tmp_path / "candidate-evidence.json"
    result = levels_adapter.run_level_navigation(
        game, dict(steps["2F"], level_connections=[connection], scope="测试建筑",
                   connection_evidence_path=str(evidence),
                   connection_evidence_scope="测试建筑/影院/路径A"))
    assert result["status"] == "exit_unconfirmed"
    store = json.loads(evidence.read_text(encoding="utf-8"))
    assert len(store["connections"]) == 1
    assert store["connections"][0]["status"] == "candidate"
    assert store["connections"][0]["evidence"]["exit_confirmed"] is None


@pytest.mark.parametrize("has_actual_floor_reference", [True, False])
def test_unexpected_actual_floor_is_a_candidate_only_with_its_own_reference(
        tmp_path, monkeypatch, has_actual_floor_reference):
    auto, game, steps = setup_building(tmp_path)
    connection = edge("上楼", "1F", "2F", steps)
    game.outcomes["上楼"] = ("3F", "上楼出口", None)
    calls = fake_navigation(monkeypatch, auto)
    evidence = tmp_path / "unexpected-floor-evidence.json"
    references = ({"3F": steps["3F"]["map_reference"]} if has_actual_floor_reference else {})

    result = levels_adapter.run_level_navigation(
        game, dict(steps["2F"], level_connections=[connection], scope="测试建筑",
                   connection_evidence_path=str(evidence), level_map_references=references))

    assert result["status"] == "transition_unconfirmed"
    assert result["player_floor"] == "3F"
    assert len(calls) == 1  # Only the entrance; no final target or retry.
    game.condition_visible.assert_not_called()  # The configured 2F exit proves nothing on 3F.
    assert not auto.input_handler.held and auto.mode == "main"
    saved = result["connection_evidence_results"][0]
    assert saved["to_floor"] == "3F" and saved["expected_to_floor"] == "2F"
    assert saved["recorded"] is has_actual_floor_reference
    if has_actual_floor_reference:
        store = json.loads(evidence.read_text(encoding="utf-8"))
        item = store["connections"][0]
        assert (item["from"], item["to"], item["status"]) == ("floor:1F", "floor:3F", "candidate")
        assert item["expected_to_floor"] == "2F"
        assert item["evidence"]["after"]["player_floor"] == "3F"
        assert item["evidence"]["exit_confirmed"] is None
        from utils.navigation_connection_evidence import load_verified_connections
        assert load_verified_connections(evidence, "测试建筑", {
            "1F": steps["1F"]["map_reference"], "3F": steps["3F"]["map_reference"]}) == []
    else:
        assert saved["reason"] == "map_reference_invalid"
        assert not evidence.exists()


@pytest.mark.parametrize("failure", ["entry", "interaction-stays"])
def test_failed_connection_can_use_an_alternative_only_after_fresh_same_floor_confirmation(
        tmp_path, monkeypatch, failure):
    auto, game, steps = setup_building(tmp_path)
    connections = [edge("first", 1, 2, steps), edge("second", 1, 2, steps)]
    game.outcomes = {"first": ("1F", None, None), "second": ("2F", "second出口", None)}
    calls = fake_navigation(monkeypatch, auto, failures={1} if failure == "entry" else ())
    result = levels_adapter.run_level_navigation(game, dict(steps["2F"], level_connections=connections))
    assert result["status"] == "arrived"
    assert result["failed_connections"] == ["first"]
    assert result["completed_connections"] == ["second"]
    assert [floor for floor, callback in calls] == ["1F", "1F", "2F"]


@pytest.mark.parametrize("floor,display,hide_arrow,expected", [
    ("1F", "2F", False, "no_level_path"),
    (None, "1F", False, "floor_unconfirmed"),
    ("1F", "1F", True, "position_unconfirmed"),
])
def test_observation_confirms_actual_floor_before_syncing_display_and_position(
        tmp_path, monkeypatch, floor, display, hide_arrow, expected):
    auto, game, steps = setup_building(tmp_path)
    auto.floor, auto.display, auto.hide_player = floor, display, hide_arrow
    calls = fake_navigation(monkeypatch, auto)
    result = levels_adapter.run_level_navigation(game, dict(steps["2F"], level_connections=[]))
    assert result["status"] == expected
    assert result["player_floor"] == floor
    assert calls == [] and game.actions == []
    if floor is not None and display != floor and not hide_arrow:
        assert len(auto.floor_clicks) == 1
        assert auto.floor_clicks[0][:2] == (floor, display)
    else:
        assert auto.floor_clicks == []
    assert auto.mode == "main" and not auto.input_handler.held


@pytest.mark.parametrize("switch_display,click_result,hide_arrow,expected", [
    (False, True, False, "display_floor_mismatch"),
    (True, False, False, "input_unconfirmed"),
    (True, True, True, "position_unconfirmed"),
])
def test_display_sync_requires_confirmed_click_fresh_floor_and_position(
        tmp_path, monkeypatch, switch_display, click_result, hide_arrow, expected):
    auto, game, steps = setup_building(tmp_path)
    auto.floor, auto.display = "1F", "2F"
    auto.switch_display_on_click = switch_display
    auto.floor_click_result = click_result
    auto.hide_player = hide_arrow
    calls = fake_navigation(monkeypatch, auto)

    result = levels_adapter.run_level_navigation(game, dict(steps["2F"], level_connections=[]))

    assert result["status"] == expected
    assert len(auto.floor_clicks) == 1 and auto.floor_clicks[0][:2] == ("1F", "2F")
    assert result["position_confirmed"] is False
    assert calls == [] and game.actions == []
    assert auto.mode == "main" and not auto.input_handler.held


def test_successful_display_sync_keeps_before_and_after_floor_observations(
        tmp_path, monkeypatch):
    auto, game, steps = setup_building(tmp_path)
    auto.floor, auto.display = "1F", "2F"
    fake_navigation(monkeypatch, auto)

    result = levels_adapter.run_level_navigation(game, dict(steps["2F"], level_connections=[]))

    assert result["status"] == "no_level_path"
    observation = result["level_observations"][0]
    assert observation["display_sync"] == {
        "before": {"player_floor": "1F", "display_floor": "2F"},
        "label_position": list(auto.floor_clicks[0][2:]),
        "after": {"player_floor": "1F", "display_floor": "1F"},
    }
    assert observation["position_confirmed"] is True


def test_actual_floor_change_during_display_switch_stops_before_position_or_navigation(
        tmp_path, monkeypatch):
    auto, game, steps = setup_building(tmp_path)
    auto.floor, auto.display = "1F", "2F"
    click = auto.mouse_click

    def click_then_change_actual_floor(x, y):
        result = click(x, y)
        auto.floor = "2F"
        return result

    auto.mouse_click = click_then_change_actual_floor
    calls = fake_navigation(monkeypatch, auto)

    result = levels_adapter.run_level_navigation(game, dict(steps["2F"], level_connections=[]))

    assert result["status"] == "floor_changed_during_display_switch"
    assert result["player_floor"] == "2F"
    assert result["level_observations"][-1]["display_floor"] == "1F"
    assert result["position_confirmed"] is False
    assert len(auto.floor_clicks) == 1
    assert calls == [] and game.actions == []
    assert auto.mode == "main" and not auto.input_handler.held


@pytest.mark.parametrize("actual,exit_text,status", [
    ("2F", "别处", "exit_unconfirmed"),
    ("3F", "up出口", "transition_unconfirmed"),
    ("1F", "up出口", "no_level_path"),
])
def test_claimed_interaction_success_wrong_actual_floor_or_wrong_exit_cannot_continue(
        tmp_path, monkeypatch, actual, exit_text, status):
    auto, game, steps = setup_building(tmp_path)
    connection = edge("up", 1, 2, steps)
    game.outcomes["up"] = (actual, exit_text, None)
    calls = fake_navigation(monkeypatch, auto)
    result = levels_adapter.run_level_navigation(game, dict(steps["2F"], level_connections=[connection]))
    assert result["status"] == status
    assert result["player_floor"] == actual
    assert result["completed_connections"] == []
    assert len(calls) == 1


@pytest.mark.parametrize("target_floor,expected,count", [("1F", "arrived", 1), ("2F", "no_level_path", 0)])
def test_no_connections_is_no_route_across_floors_but_same_floor_still_navigates_final_target(
        tmp_path, monkeypatch, target_floor, expected, count):
    auto, game, steps = setup_building(tmp_path)
    calls = fake_navigation(monkeypatch, auto)
    result = levels_adapter.run_level_navigation(game, dict(steps[target_floor], level_connections=[]))
    assert result["status"] == expected
    assert len(calls) == count


def test_task_dispatcher_selects_level_runner_and_unconfirmed_arrival_blocks_chest_scan(tmp_path, monkeypatch):
    auto, game, steps = setup_building(tmp_path)
    runner = Mock(return_value={"status": "no_level_path"})
    monkeypatch.setattr(levels_adapter, "run_level_navigation", runner)
    scan = Mock()
    with pytest.raises(RuntimeError, match="导航未到达"):
        TreasureGame.execute(game, dict(steps["2F"], level_connections=[]), after_segment=scan)
    runner.assert_called_once()
    scan.assert_not_called()


@pytest.mark.parametrize("outcome", [False, RuntimeError("交互输入失败")])
def test_input_unknown_or_callback_exception_stops_without_trying_alternative(tmp_path, monkeypatch, outcome):
    auto, game, steps = setup_building(tmp_path)
    connections = [edge("first", 1, 2, steps), edge("second", 1, 2, steps)]
    game.outcomes["first"] = outcome if isinstance(outcome, BaseException) else ("1F", None, outcome)
    calls = fake_navigation(monkeypatch, auto)
    if isinstance(outcome, BaseException):
        with pytest.raises(RuntimeError, match="交互输入失败"):
            levels_adapter.run_level_navigation(game, dict(steps["2F"], level_connections=connections))
    else:
        result = levels_adapter.run_level_navigation(game, dict(steps["2F"], level_connections=connections))
        assert result["status"] == "input_unconfirmed"
        assert result["player_floor"] is None
        assert result["last_observed_floor"] == "1F"
    assert len(calls) == 1
    assert auto.mode == "main" and not auto.input_handler.held


@pytest.mark.parametrize("status", ["backtrack_unconfirmed", "look_restore_unconfirmed"])
def test_visual_entry_with_unconfirmed_input_does_not_try_alternate_even_if_map_position_is_readable(
        tmp_path, monkeypatch, status):
    auto, game, steps = setup_building(tmp_path)
    connection = edge("first", 1, 2, steps)
    connection["entry"] = {"type": "vision_navigate", "image": "entry.png",
                           "expect": {"text": "独立入口"}}
    runner = Mock(return_value={"status": status})
    monkeypatch.setattr(levels_adapter, "run_visual_navigation", runner)
    calls = fake_navigation(monkeypatch, auto)
    result = levels_adapter.run_level_navigation(
        game, dict(steps["2F"], level_connections=[connection, edge("second", 1, 2, steps)]))
    assert result["status"] == "input_unconfirmed"
    assert runner.call_count == 1 and calls == [] and game.actions == []
    assert result["segments"][0]["status"] == status


def route_file(tmp_path, step):
    path = tmp_path / "route.json"
    path.write_text(json.dumps({"schema": 1, "name": "同建筑连接", "region": "自动识别",
                               "chests": [{"id": "goal", "steps": [step]}]}), encoding="utf-8")
    return path


def test_route_parser_resolves_nested_references_interactions_and_independent_exit_images(tmp_path):
    auto, game, steps = setup_building(tmp_path)
    connection = edge("lift", "1层", "F2", steps)
    connection["entry"]["map_reference"] = connection["entry"]["map_reference"].split("\\")[-1]
    image = tmp_path / "exit.png"
    image.write_bytes(b"parser checks the independent image path")
    connection["steps"] = [{"type": "lift", "direction": "up"},
                           {"type": "wait_for", "expect": {"image": "exit.png"}}]
    connection["exit"] = {"image": "exit.png"}
    step = dict(steps["2F"], level_connections=[connection])
    step["map_reference"] = step["map_reference"].split("\\")[-1]
    loaded = load_route(route_file(tmp_path, step))["chests"][0]["steps"][0]
    entry = loaded["level_connections"][0]
    assert loaded["map_reference"] == str((tmp_path / step["map_reference"]).resolve())
    assert (entry["from_floor"], entry["to_floor"]) == ("1F", "2F")
    assert entry["entry"]["target_floor"] == "1F"
    assert entry["entry"]["map_reference"] == steps["1F"]["map_reference"]
    assert entry["exit"]["image"] == str(image)
    assert entry["steps"][1]["expect"]["image"] == str(image)


@pytest.mark.parametrize("failure", [None, "entry", "interaction"])
def test_route_file_runs_known_floor_connection_through_route_and_task_dispatch(
        tmp_path, monkeypatch, failure):
    from utils.treasure_route import run_route

    auto, game, steps = setup_building(tmp_path, ("1F", "2F"))
    auto.floor = auto.display = "1F"
    connections = [edge("primary", "1F", "2F", steps), edge("alternate", "1F", "2F", steps)]
    for connection in connections:
        connection["exit"] = {"text": connection["id"] + "-exit", "crop": (0, 0, 1, 1)}
    game.outcomes = {"primary": ("2F", "primary-exit", None),
                     "alternate": ("2F", "alternate-exit", None)}
    if failure == "interaction":
        game.outcomes["primary"] = ("1F", None, "failed")
    calls = fake_navigation(monkeypatch, auto, failures={1} if failure == "entry" else ())
    target = dict(steps["2F"], level_connections=connections)
    route = load_route(route_file(tmp_path, target))
    result = run_route(route, game, lambda _: None, navigate_to="goal")
    expected_calls = [("1F", None), ("2F", None)] if failure is None else [
        ("1F", None), ("1F", None), ("2F", None)]
    assert calls == expected_calls
    expected_actions = [("primary", None)] if failure is None else (
        [("alternate", None)] if failure == "entry" else [("primary", None), ("alternate", None)])
    assert game.actions == expected_actions
    selected = connections[0] if failure is None else connections[1]
    assert game.condition_visible.call_args_list[-1].args[0] == selected["exit"]
    assert game.last_navigation_result["completed_connections"] == [selected["id"]]
    assert game.last_navigation_result["failed_connections"] == ([] if failure is None else ["primary"])
    assert result["navigation_status"] == game.last_navigation_result["status"] == "arrived"
    assert result["target"] == "goal"
    assert auto.floor == auto.display == "2F"
    assert auto.mode == "main" and not auto.input_handler.held


def test_route_reuses_previously_verified_edge_only_with_matching_scope_and_map_references(
        tmp_path, monkeypatch):
    from utils.treasure_route import run_route

    auto, game, steps = setup_building(tmp_path, ("1F", "2F"))
    auto.floor = auto.display = "1F"
    connection = edge("learned-lift", "1F", "2F", steps)
    scope = "测试建筑/影院/路径A"
    evidence_path = tmp_path / "navigation" / "connections.json"
    event = {
        "id": connection["id"], "scope": scope,
        "before": {"player_floor": "1F", "position_confirmed": True,
                   "position": [30, 40]},
        "action": {"status": "completed", "input_confirmed": True},
        "after": {"player_floor": "2F", "position_confirmed": True,
                  "position": [35, 42]},
        "exit_confirmed": True, "entry": connection["entry"],
        "steps": connection["steps"], "exit": connection["exit"],
        "map_references": {"1F": connection["entry"]["map_reference"],
                           "2F": steps["2F"]["map_reference"]},
    }
    assert record_verified(evidence_path, event)["recorded"] is True
    target = dict(steps["2F"], connection_evidence_path=str(evidence_path),
                  connection_evidence_scope=scope,
                  level_map_references={"1F": connection["entry"]["map_reference"],
                                        "2F": steps["2F"]["map_reference"]})
    route = load_route(route_file(tmp_path, target))
    cached_edge = route["chests"][0]["steps"][0]["level_connections"][0]
    assert cached_edge["task_connection_id"] == connection["id"]
    assert cached_edge["from_floor"] == "1F" and cached_edge["to_floor"] == "2F"
    game.outcomes["learned-lift"] = ("2F", "learned-lift出口", None)
    calls = fake_navigation(monkeypatch, auto)
    result = run_route(route, game, lambda _: None, navigate_to="goal")
    assert result["navigation_status"] == "arrived"
    assert [floor for floor, _ in calls] == ["1F", "2F"]
    assert game.actions == [("learned-lift", None)]
    saved = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert len(saved["connections"]) == 1  # Replaying the learned edge is idempotent.


def test_route_file_does_not_reselect_when_transition_input_is_unconfirmed(tmp_path, monkeypatch):
    from utils.treasure_route import run_route

    auto, game, steps = setup_building(tmp_path, ("1F", "2F"))
    auto.floor = auto.display = "1F"
    connections = [edge("primary", "1F", "2F", steps), edge("alternate", "1F", "2F", steps)]
    calls = fake_navigation(monkeypatch, auto)
    game.outcomes["primary"] = RuntimeError("simulated interact input failure")
    route = load_route(route_file(tmp_path, dict(steps["2F"], level_connections=connections)))

    with pytest.raises(RuntimeError, match="simulated interact input failure"):
        run_route(route, game, lambda _: None, navigate_to="goal")

    assert calls == [("1F", None)]
    assert game.actions == [("primary", None)]
    assert auto.mode == "main" and not auto.input_handler.held


def test_route_parser_accepts_visual_entry_only_with_independent_arrival_condition(tmp_path):
    auto, game, steps = setup_building(tmp_path)
    (tmp_path / "entry.png").write_bytes(b"entry template")
    connection = edge("door", 1, 2, steps)
    connection["entry"] = {"type": "vision_navigate", "image": "entry.png",
                           "expect": {"text": "独立门口交互"}}
    step = dict(steps["2F"], level_connections=[connection])
    loaded = load_route(route_file(tmp_path, step))["chests"][0]["steps"][0]
    assert loaded["level_connections"][0]["entry"]["image"] == str(tmp_path / "entry.png")
    del connection["entry"]["expect"]
    with pytest.raises(ValueError, match="独立 expect"):
        load_route(route_file(tmp_path, step))


@pytest.mark.parametrize("invalid", ["screen-entry", "screen-target", "missing-floor", "timed-move", "wrong-entry-floor"])
def test_route_parser_rejects_unstable_coordinates_or_timed_movement_as_connections(tmp_path, invalid):
    auto, game, steps = setup_building(tmp_path)
    connection = edge("up", 1, 2, steps)
    step = dict(steps["2F"], level_connections=[connection])
    if invalid == "screen-entry":
        connection["entry"].update(target=[.5, .5], target_space="screen")
    elif invalid == "screen-target":
        step.update(target=[.5, .5], target_space="screen")
    elif invalid == "missing-floor":
        del step["target_floor"]
    elif invalid == "wrong-entry-floor":
        connection["entry"]["target_floor"] = "2F"
    else:
        connection["steps"] = [{"type": "move", "key": "w", "seconds": 8}]
    with pytest.raises(ValueError):
        load_route(route_file(tmp_path, step))
