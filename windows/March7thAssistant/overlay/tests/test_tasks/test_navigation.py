"""导航任务适配回归；使用真实截图配准/通行提取，替换游戏窗口和计时。"""
import hashlib
import json
from unittest.mock import Mock
from pathlib import Path

import cv2
import numpy as np
import pytest

from tasks.exploration import navigation as adapter
from tasks.exploration.treasure import TreasureGame
from tests.test_utils.test_navigation import World as CollisionWorld
from tests.test_utils.test_navigation import run as run_collision_world
from utils.navigation_map import NavigationMap
from utils.navigation_tracking import MAP_VIEWPORT, viewport_box
from utils.treasure_route import load_route, run_route


class StopRequested(BaseException):
    pass


class FakeInput:
    def __init__(self, auto):
        self.auto = auto
        self.held = set()
        self.events = []

    def press_key_up(self, key, pause=True):
        self.events.append(("up", key))
        self.held.discard(key)


class MapAuto:
    def __init__(self, *, pan=(0, 0), seed=29):
        self.mode = "main"
        self.logger = None
        self.input_handler = FakeInput(self)
        self.position = np.array([420., 230.])
        self.pan = np.asarray(pan, dtype=float)
        self.hide_player = False
        self.screenshot_failed = False
        self.reject_second_key = False
        self.screenshot = np.zeros((720, 1280, 3), np.uint8)
        x, y, width, height = viewport_box(self.screenshot, MAP_VIEWPORT)
        self.viewport = (x, y, width, height)
        self.reference = np.full((height, width, 3), 180, np.uint8)
        rng = np.random.default_rng(seed)
        # 图案只位于边缘，中心留下走廊；配准和通行图都由实际图像产生。
        for index in range(160):
            px, py = rng.integers(12, width - 30), rng.integers(12, height - 30)
            if 330 < px < 570 and 140 < py < 330:
                continue
            cv2.putText(self.reference, str(index), (int(px), int(py)),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (70, 70, 70), 1)

    def take_screenshot(self):
        if self.screenshot_failed:
            return False
        image = np.zeros((720, 1280, 3), np.uint8)
        if self.mode == "map":
            x, y, width, height = self.viewport
            matrix = np.float32([[1, 0, self.pan[0]], [0, 1, self.pan[1]]])
            image[y:y + height, x:x + width] = cv2.warpAffine(self.reference, matrix, (width, height))
            if not self.hide_player:
                center = self.position + self.pan + [x, y]
                arrow = np.array([[11, 0], [-11, -8], [-6, 0], [-11, 8]]) * (720 / 1080)
                cv2.fillPoly(image, [np.rint(arrow + center).astype(np.int32)], (255, 220, 0))
        self.screenshot = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return True

    def press_key_down(self, key, pause=True):
        self.input_handler.events.append(("down", key))
        if self.reject_second_key and self.input_handler.held:
            return False
        self.input_handler.held.add(key)
        return True

    def advance(self, seconds):
        vectors = {"w": (0, -60), "s": (0, 60), "a": (-60, 0), "d": (60, 0)}
        for key in self.input_handler.held:
            self.position += np.array(vectors[key]) * seconds

    def drag_mouse(self, start, end, seconds):
        self.pan += (np.asarray(end) - start) * [1280, 720]
        return True


class FakeGame:
    navigate = TreasureGame.navigate

    def __init__(self, auto):
        self.auto = auto
        self.transitions = []
        self.last_navigation_result = None
        self.checkpoint = Mock()
        self.condition_visible = Mock(return_value=False)

    def require_world(self):
        assert self.auto.mode == "main"
        self.checkpoint()

    def _navigation_screen(self, target):
        assert not self.auto.input_handler.held
        self.transitions.append(target)
        self.auto.mode = target

    def wait(self, seconds):
        self.checkpoint()


class Clock:
    def __init__(self, auto):
        self.auto = auto
        self.now = 0.

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.auto.advance(seconds)
        self.now += seconds


def use_clock(monkeypatch, auto):
    clock = Clock(auto)
    monkeypatch.setattr("utils.navigation.time.monotonic", clock.monotonic)
    monkeypatch.setattr("utils.navigation.time.sleep", clock.sleep)
    return clock


def target_on_screen(auto, target):
    x, y, _, _ = auto.viewport
    return ((np.asarray(target) + auto.pan + [x, y]) / [1280, 720]).tolist()


def test_first_run_captures_its_map_and_estimates_controls_without_route_assets(tmp_path, monkeypatch):
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    target = [485, 270]
    result = adapter.run_navigation(game, {"target": target_on_screen(auto, target),
                                          "cache_dir": str(tmp_path),
                                          "debug_dir": str(tmp_path / "frames")})
    assert result["status"] == "arrived"
    assert np.linalg.norm(auto.position - target) <= 7
    assert not auto.input_handler.held
    assert game.transitions[-1] == "main"
    assert result["map_opens"] > 1
    assert result["moves"] > 2
    cache = list(tmp_path.glob("*.npz"))
    assert len(cache) == 1
    saved = NavigationMap.load(cache[0])
    assert saved.traversed
    assert saved.image.shape[:2] == auto.reference.shape[:2]
    observations = [json.loads(line) for line in (tmp_path / "frames/observations.jsonl").read_text().splitlines()]
    assert observations[0]["observation"]["status"] == "localized"
    assert observations[0]["observation"]["quality"]["inliers"] > 0
    assert (tmp_path / "frames/frame-0001.png").is_file()


@pytest.mark.parametrize("restore_fails", [False, True])
def test_collision_scene_inspection_uses_world_view_and_preserves_uncertain_evidence(
        tmp_path, monkeypatch, restore_fails):
    auto = MapAuto()
    auto.input_handler.supports_camera_move = True
    auto.press_key = Mock(return_value=True)
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    inspect = Mock(return_value={"status": "no_visible_exit", "directions": {}})
    monkeypatch.setattr(adapter, "scene_directions", inspect)
    finalizing = False
    screen = game._navigation_screen

    def switch(target):
        if restore_fails and finalizing and target == "main":
            raise RuntimeError("restore failed")
        return screen(target)
    game._navigation_screen = switch

    def collision(target, navmap, observe, move, checkpoint, **kwargs):
        nonlocal finalizing
        observation = kwargs["relocalize"]()
        assert auto.mode == "main" and auto.press_key.called
        scene = kwargs["inspect_scene"]()
        assert scene["directions"] == {}
        result = {"status": "needs_scene_route", "position_confirmed": True,
                  "position": observation["player"]["reference"], "scene_checks": 1}
        kwargs["on_progress"](result)
        finalizing = True
        return result
    monkeypatch.setattr(adapter, "navigate", collision)
    step = {"target": target_on_screen(auto, [500, 270]), "scope": "test/scene-recovery",
            "cache_dir": str(tmp_path / "cache"), "debug_dir": str(tmp_path / "frames")}
    if restore_fails:
        with pytest.raises(RuntimeError, match="restore failed"):
            adapter.run_navigation(game, step)
    else:
        assert adapter.run_navigation(game, step)["status"] == "needs_scene_route"
    image = inspect.call_args.args[0]
    assert image.shape[0] < 720 and image.shape[1] < 1280
    assert (tmp_path / "frames/scene-01-main.png").is_file()
    assert (tmp_path / "frames/navigation-result.json").is_file()
    assert not auto.input_handler.held


def test_collision_scene_reuses_real_foot_level_floor_candidate(tmp_path, monkeypatch):
    auto = MapAuto()
    auto.input_handler.supports_camera_move = True
    auto.press_key = Mock(return_value=True)
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    capture = auto.take_screenshot
    fixture = cv2.imread(str(Path(__file__).parents[1] /
        "test_utils/fixtures/navigation_look/tank-blocked-first.png"))

    def screenshot():
        if auto.mode != "main":
            return capture()
        image = np.zeros((720, 1280, 3), np.uint8)
        image[115:634, 102:1178] = cv2.resize(fixture, (1076, 519))
        auto.screenshot = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return True
    auto.take_screenshot = screenshot

    def collision(target, navmap, observe, move, checkpoint, **kwargs):
        observation = kwargs["relocalize"]()
        scene = kwargs["inspect_scene"]()
        assert scene["directions"]["d"] >= .78
        assert "w" not in scene["directions"]
        return {"status": "needs_scene_route", "position_confirmed": True,
                "position": observation["player"]["reference"]}
    monkeypatch.setattr(adapter, "navigate", collision)
    result = adapter.run_navigation(game, {"target": target_on_screen(auto, [500, 270]),
        "scope": "test/scene-foot-level", "cache_dir": str(tmp_path)})
    assert result["status"] == "needs_scene_route"
    assert not auto.input_handler.held


def test_native_camera_reset_updates_controls_before_each_move_in_registered_map(tmp_path, monkeypatch):
    from utils.navigation import MotionModel

    class RecenterAuto(MapAuto):
        def __init__(self):
            super().__init__()
            self.input_handler.supports_camera_move = True
            self.camera_heading = -np.pi / 2
            self.facing = self.camera_heading
            self.map_rotation = .25
            self.resets = []

        def take_screenshot(self):
            image = np.zeros((720, 1280, 3), np.uint8)
            if self.mode == "map":
                x, y, width, height = self.viewport
                c, s = np.cos(self.map_rotation), np.sin(self.map_rotation)
                rotation = np.array([[c, -s], [s, c]])
                center = np.array([440., 240.])
                matrix = np.column_stack((rotation, center - rotation @ center))
                image[y:y + height, x:x + width] = cv2.warpAffine(
                    self.reference, matrix, (width, height))
                player = rotation @ self.position + matrix[:, 2] + [x, y]
                arrow = np.array([[11, 0], [-11, -8], [-6, 0], [-11, 8]]) * (720 / 1080)
                angle = self.facing + self.map_rotation
                facing_rotation = np.array([[np.cos(angle), -np.sin(angle)],
                                            [np.sin(angle), np.cos(angle)]])
                arrow = arrow @ facing_rotation.T
                cv2.fillPoly(image, [np.rint(arrow + player).astype(np.int32)], (255, 220, 0))
            self.screenshot = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return True

        def press_key(self, key, seconds):
            assert key == "capslock" and self.mode == "main"
            assert not self.input_handler.held
            self.resets.append((self.camera_heading, self.facing))
            self.camera_heading = self.facing
            return True

        def advance(self, seconds):
            forward = np.array([np.cos(self.camera_heading), np.sin(self.camera_heading)])
            right = np.array([-forward[1], forward[0]])
            vectors = {"w": forward, "s": -forward, "d": right, "a": -right}
            velocity = sum((vectors[key] for key in self.input_handler.held), np.zeros(2))
            if np.linalg.norm(velocity):
                velocity *= 60 / np.linalg.norm(velocity)
                self.position += velocity * seconds
                self.facing = float(np.arctan2(velocity[1], velocity[0]))

    auto = RecenterAuto()
    use_clock(monkeypatch, auto)
    # Preserve a rotated, registered map frame rather than testing identity-only coordinates.
    scope = "camera-reset-test-1F"
    prefix = hashlib.sha256(scope.encode()).hexdigest()[:12]
    reference = tmp_path / f"{prefix}-reference.npz"
    NavigationMap.from_screenshot(auto.reference, player=auto.position).save(reference)
    monkeypatch.setattr(adapter, "read_camera_heading", lambda *_: None)
    orient = MotionModel.orient
    observed_headings = []

    def confirm_reference_heading(model, heading):
        if heading is not None:
            error = np.angle(np.exp(1j * (heading - auto.camera_heading)))
            assert abs(error) < .1
            observed_headings.append(heading)
        return orient(model, heading)

    monkeypatch.setattr(MotionModel, "orient", confirm_reference_heading)
    target = np.array([485., 270.])
    result = adapter.run_navigation(FakeGame(auto), {
        "target": target.tolist(), "target_space": "map", "map_reference": str(reference),
        "scope": scope, "cache_dir": str(tmp_path), "tracking": "map",
    })
    route_moves = [entry for entry in result["trace"] if not entry["calibration"]]
    assert result["status"] == "arrived"
    assert np.linalg.norm(auto.position - target) <= 7
    assert result["initial_camera_reset"] is True
    assert len(route_moves) == result["camera_resets"] == len(auto.resets) - 1 >= 2
    assert abs(auto.resets[1][1] - auto.resets[1][0]) > 1
    assert route_moves[0]["keys"] == "wd"
    assert len(observed_headings) == len(auto.resets)
    assert result["blocked_segments"] == 0 and not auto.input_handler.held


def test_move_limit_diagnostics_survive_task_executor_exception(tmp_path, monkeypatch):
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    debug_dir = tmp_path / "debug"
    step = {"type": "navigate", "target": target_on_screen(auto, [485, 270]),
            "cache_dir": str(tmp_path / "cache"), "debug_dir": str(debug_dir), "max_moves": 2}
    with pytest.raises(RuntimeError, match="move_limit"):
        TreasureGame.execute(game, step)
    saved = json.loads((debug_dir / "navigation-result.json").read_text(encoding="utf-8"))
    assert saved == game.last_navigation_result
    assert saved["status"] == "move_limit"
    assert saved["moves"] == len(saved["trace"]) == 2
    assert saved["position_confirmed"]
    assert saved["position"] == saved["trace"][-1]["to"]
    assert "replans" in saved and "blocked_segments" in saved
    assert not auto.input_handler.held and auto.mode == "main"


def test_collision_blocked_goal_does_not_trigger_remote_map_expansion(tmp_path, monkeypatch):
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    expand = Mock(side_effect=AssertionError("Remote views cannot clear a local contact"))
    monkeypatch.setattr(adapter.MapSurvey, "expand", expand)

    def local_collision(target, navmap, observe, move, checkpoint, **kwargs):
        assert navmap.is_walkable(target)
        navmap.block_segment(np.asarray(target) - [11, 0], target)
        assert not navmap.is_walkable(target)
        assert kwargs["refresh"](auto.position, target) is False
        return {"status": "no_path", "position": auto.position.tolist(), "position_confirmed": True}

    monkeypatch.setattr(adapter, "navigate", local_collision)
    result = adapter.run_navigation(game, {"target": target_on_screen(auto, [500, 270]),
        "scope": "test/local-contact", "cache_dir": str(tmp_path)})
    assert result["status"] == "no_path"
    expand.assert_not_called()
    assert not auto.input_handler.held and game.transitions[-1] == "main"


@pytest.mark.parametrize("max_views,reason", [(64, "pan_budget_exhausted"), (1, "view_limit")])
def test_survey_limit_propagates_through_real_map_refresh_without_visual_fallback(
        tmp_path, monkeypatch, max_views, reason):
    from tests.test_utils.test_navigation_survey import MapWindow

    window = MapWindow()
    auto = MapAuto()
    auto.take_screenshot = lambda: setattr(
        auto, "screenshot", cv2.cvtColor(window.capture(), cv2.COLOR_BGR2RGB))
    auto.drag_mouse = window.drag
    game = FakeGame(auto)
    survey_class = adapter.MapSurvey
    survey_drags = []

    def make_survey(tracker, navmap, capture, drag, wait, checkpoint):
        def counted_drag(*args):
            survey_drags.append(args)
            return drag(*args)
        return survey_class(tracker, navmap, capture, counted_drag, wait, checkpoint,
                            max_views=max_views, max_pans=4)

    monkeypatch.setattr(adapter, "MapSurvey", make_survey)
    fallback = Mock(side_effect=AssertionError("A budget limit does not prove no path"))
    monkeypatch.setattr(adapter, "run_visual_navigation", fallback)
    result = adapter.run_navigation(game, {
        "target": [1.8, .4], "viewport": window.viewport,
        "cache_dir": str(tmp_path / "cache"), "debug_dir": str(tmp_path / "debug"),
        "visual_fallback": {"image": "unused"},
    })
    assert result["status"] == "survey_limit"
    assert result["survey_incomplete_reason"] == reason
    # Independent player recovery also pans; survey_pans counts expansion/undo only.
    assert result["survey_pans"] == len(survey_drags) <= 4
    assert len(survey_drags) > 1 if reason == "pan_budget_exhausted" else not survey_drags
    assert result["moves"] == result["calibration_probes"] == 0
    assert not any(event[0] == "down" for event in auto.input_handler.events)
    fallback.assert_not_called()
    assert not auto.input_handler.held and auto.mode == "main"


def test_debug_navigation_saves_main_and_map_frames_at_blocked_segment(tmp_path, monkeypatch):
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)

    def capture_blocked(target, navigation_map, observe, move, checkpoint, **kwargs):
        assert observe()["status"] == "localized"
        assert auto.mode == "main"
        kwargs["on_blocked"]({"reason": "confirmed_no_progress", "blocked_segments": 1,
                              "moves": 4, "from": [420, 230], "contact": [422, 230],
                              "planned_end": [432, 230], "position": [422, 230],
                              "keys": "wd", "seconds": .55, "displacement": [2, 0],
                              "attempt": {"input_status": "sent"}})
        assert auto.mode == "main"
        return {"status": "control_unresolved", "blocked_segments": 1}

    monkeypatch.setattr(adapter, "navigate", capture_blocked)
    debug_dir = tmp_path / "frames"
    result = adapter.run_navigation(game, {
        "target": target_on_screen(auto, [480, 260]), "tracking": "map",
        "cache_dir": str(tmp_path / "cache"), "debug_dir": str(debug_dir),
    })

    assert result["status"] == "control_unresolved"
    assert (debug_dir / "blocked-01-main.png").is_file()
    assert (debug_dir / "blocked-01-map.png").is_file()
    events = json.loads((debug_dir / "blocked-events.json").read_text(encoding="utf-8"))
    assert events[0]["contact"] == [422, 230]
    assert events[0]["keys"] == "wd"
    main = cv2.imread(str(debug_dir / "blocked-01-main.png"))
    map_frame = cv2.imread(str(debug_dir / "blocked-01-map.png"))
    assert main.shape == map_frame.shape == (720, 1280, 3)
    assert np.count_nonzero(main) < np.count_nonzero(map_frame)
    assert auto.mode == "main" and not auto.input_handler.held


def test_hidden_wall_capture_links_prewrite_map_samples_to_replan_and_paired_frames(tmp_path, monkeypatch):
    known = np.ones((140, 180), np.uint8)
    actual = known.copy()
    actual[25:105, 80:87] = 0
    world = CollisionWorld(actual, (35, 65))
    auto = MapAuto()
    use_clock(monkeypatch, auto)

    class JsonAffine(list):
        def __array__(self, dtype=None):
            return np.asarray(list(self), dtype=np.float32 if dtype is None else dtype)

    monkeypatch.setattr(adapter.MapTracker, "locate_map", lambda *_args, **_kwargs: {
        "status": "localized", "player": {"reference": world.position.tolist(),
                                             "screen": world.position.tolist()},
        "matrix_reference_to_screen": JsonAffine([[1, 0, 0], [0, 1, 0]]),
        "quality": {"inliers": 20, "inlier_ratio": 1.},
    })
    monkeypatch.setattr(adapter.MapSurvey, "expand", lambda *_args, **_kwargs: False)

    cache = tmp_path / "cache"
    cache.mkdir()
    scope = "test/hidden-wall"
    prefix = hashlib.sha256(scope.encode("utf-8")).hexdigest()[:12]
    reference = cache / f"{prefix}-reference.npz"
    NavigationMap(known, cell_size=2, clearance=1,
                  image=np.full((140, 180, 3), 180, np.uint8)).save(reference)
    debug_dir = tmp_path / "blocked-evidence"
    game = FakeGame(auto)

    def jsonable(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {key: jsonable(item) for key, item in value.items()}
        if isinstance(value, list):
            return [jsonable(item) for item in value]
        return value

    def capture_collision(target, navigation_map, observe, move, checkpoint, **kwargs):
        callback = lambda event: kwargs["on_blocked"](jsonable(event))
        simulated, _ = run_collision_world(
            world, navigation_map.states, target, max_moves=220,
            on_blocked=callback,
        )
        return simulated

    monkeypatch.setattr(adapter, "navigate", capture_collision)
    result = adapter.run_navigation(game, {
        "target": [145, 65], "target_space": "map", "map_reference": str(reference),
        "scope": scope, "tracking": "map", "cache_dir": str(cache),
        "debug_dir": str(debug_dir), "max_moves": 220,
    })

    assert result["status"] == "arrived"
    assert result["blocked_segments"] > 0 and result["replans"] > 1
    events = json.loads((debug_dir / "blocked-events.json").read_text(encoding="utf-8"))
    event = events[0]
    assert event["reason"] == "confirmed_no_progress"
    assert event["map_reference"] == str(reference.resolve())
    samples = event["map_samples_before_block_write"]
    assert samples and all(sample["raw_state"] == 1 for sample in samples)
    assert (debug_dir / "blocked-01-main.png").is_file()
    assert (debug_dir / "blocked-01-map.png").is_file()
    main = cv2.imread(str(debug_dir / "blocked-01-main.png"))
    map_frame = cv2.imread(str(debug_dir / "blocked-01-map.png"))
    assert main.shape == map_frame.shape == (720, 1280, 3)
    assert np.count_nonzero(main) < np.count_nonzero(map_frame)
    assert not world.held and not auto.input_handler.held


def test_known_wall_target_stops_without_panning_or_moving(tmp_path, monkeypatch):
    auto = MapAuto()
    cv2.rectangle(auto.reference, (470, 240), (530, 300), (70, 70, 70), -1)
    auto.drag_mouse = Mock(wraps=auto.drag_mouse)
    use_clock(monkeypatch, auto)
    result = adapter.run_navigation(FakeGame(auto), {
        "target": target_on_screen(auto, [500, 270]), "tracking": "map",
        "cache_dir": str(tmp_path), "max_moves": 8,
    })
    assert result["status"] == "no_path"
    assert result["moves"] == 0
    assert result["map_opens"] == 1
    auto.drag_mouse.assert_not_called()
    assert not auto.input_handler.events


def test_default_viewport_and_screen_target_are_scaled_then_cache_is_registered(tmp_path, monkeypatch):
    first_auto = MapAuto()
    use_clock(monkeypatch, first_auto)
    captured = []

    def inspect_navigation(target, navigation_map, observe, move, checkpoint, **kwargs):
        captured.append((np.asarray(target), navigation_map, observe()))
        return {"status": "arrived"}

    monkeypatch.setattr(adapter, "navigate", inspect_navigation)
    destination = [480, 260]
    first = adapter.run_navigation(FakeGame(first_auto), {
        "target": target_on_screen(first_auto, destination), "tracking": "map",
        "cache_dir": str(tmp_path), "scope": "unrecorded-area-1F"})
    assert first["status"] == "arrived"
    assert np.allclose(captured[-1][0], destination, atol=1)
    assert np.allclose(captured[-1][2]["player"]["reference"], first_auto.position, atol=1)
    assert captured[-1][1].is_walkable(destination)
    cache_file, = tmp_path.glob("*.npz")
    saved = NavigationMap.load(cache_file)
    saved.mark_traversed([400, 240], [460, 240])
    saved.save(cache_file)

    # 不同拖图位置的新截图必须注册到第一次坐标空间，不能静默建立第二套坐标。
    second_auto = MapAuto(pan=(19, -13))
    use_clock(monkeypatch, second_auto)
    adapter.run_navigation(FakeGame(second_auto), {
        "target": target_on_screen(second_auto, destination), "tracking": "map",
        "cache_dir": str(tmp_path), "scope": "unrecorded-area-1F"})
    assert np.allclose(captured[-1][0], destination, atol=1)
    assert captured[-1][1].traversed == saved.traversed
    assert len(list(tmp_path.glob("*.npz"))) == 1


def test_failed_second_minimap_sample_falls_back_to_map(tmp_path, monkeypatch):
    auto = MapAuto()
    clock = use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    calls = []

    def slow_minimap(tracker, image):
        calls.append(True)
        clock.now += .2
        if len(calls) == 1:
            return {"status": "localized", "player": {"reference": auto.position.tolist()},
                    "source": "minimap", "elapsed_ms": 200}
        return {"status": "not_localized", "reason": "insufficient_registration", "source": "minimap"}

    def inspect_navigation(target, navmap, observe, move, checkpoint, **kwargs):
        assert kwargs["relocalize"]()["mode"] == "map"
        observation = observe()
        assert observation["status"] == "localized"
        assert observation["mode"] == "map"
        assert np.allclose(observation["player"]["reference"], auto.position, atol=1)
        return {"status": "arrived"}

    monkeypatch.setattr(adapter.MapTracker, "locate_minimap", slow_minimap)
    monkeypatch.setattr(adapter, "navigate", inspect_navigation)
    adapter.run_navigation(game, {"target": [.5, .5], "tracking": "auto", "cache_dir": str(tmp_path)})
    assert len(calls) == 2
    assert game.transitions.count("map") == 2


def test_auto_scope_reads_once_and_separates_visually_similar_floors(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "navigate", lambda *args, **kwargs: {"status": "arrived"})
    monkeypatch.setattr(adapter, "read_map_scope", lambda image, lines: lines)
    for floor in ("1层", "2层", "1层"):
        auto = MapAuto()
        auto.ocr_result = {"planet": "测试行星", "region": "测试区域", "floor": floor}
        auto.perform_ocr = Mock()
        use_clock(monkeypatch, auto)
        adapter.run_navigation(FakeGame(auto), {"target": [.5, .5], "cache_dir": str(tmp_path)})
        auto.perform_ocr.assert_called_once_with()
    assert len(list(tmp_path.glob("*.npz"))) == 2


def test_map_coordinates_require_reference_before_any_screen_or_input_change(tmp_path):
    game = FakeGame(MapAuto())
    with pytest.raises(ValueError, match="map_reference"):
        adapter.run_navigation(game, {"target": [480, 260], "target_space": "map",
                                      "cache_dir": str(tmp_path)})
    assert not game.transitions
    assert not game.auto.input_handler.events


@pytest.mark.parametrize("scope", ["测试区域/1层", "测试区域/2层", "auto"])
def test_bound_map_coordinates_keep_their_reference_or_stop_on_scope_change(tmp_path, monkeypatch, scope):
    captured = []

    def inspect_navigation(target, navigation_map, observe, move, checkpoint, **kwargs):
        captured.append((target.copy(), observe()))
        result = {"status": "arrived"}
        kwargs["on_progress"](result)
        return result

    monkeypatch.setattr(adapter, "navigate", inspect_navigation)
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    first = adapter.run_navigation(FakeGame(auto), {"target": target_on_screen(auto, [480, 260]),
                                                  "scope": "测试区域/1层", "cache_dir": str(tmp_path)})
    reference = first["map_reference"]
    assert first["scope"] == "测试区域/1层"
    auto = MapAuto(pan=(19, -13))
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    step = {"target": [480, 260], "target_space": "map", "map_reference": reference,
            "scope": scope, "cache_dir": str(tmp_path)}
    if scope == "测试区域/1层":
        result = adapter.run_navigation(game, step)
        assert result["map_reference"] == reference
        assert np.allclose(captured[-1][0], [480, 260])
        assert np.allclose(captured[-1][1]["player"]["reference"], auto.position, atol=1)
        assert len(captured) == 2
    else:
        with pytest.raises(RuntimeError, match="区域或楼层"):
            adapter.run_navigation(game, step)
        assert len(captured) == 1
    assert not auto.input_handler.events
    assert len(list(tmp_path.glob("*.npz"))) == 1
    assert game.transitions[-1] == "main"


def test_bound_map_reference_cannot_silently_fall_back_to_fresh_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "navigate", lambda *args, **kwargs: {"status": "arrived"})
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    adapter.run_navigation(FakeGame(auto), {"target": [.5, .5], "scope": "test/1F",
                                          "cache_dir": str(tmp_path)})
    reference, = tmp_path.glob("*.npz")
    locate = adapter.MapTracker.locate_map
    calls = []

    def fail_cache_registration(tracker, image, *args, **kwargs):
        calls.append(True)
        if len(calls) > 1:
            return {"status": "not_localized", "reason": "insufficient_registration"}
        return locate(tracker, image, *args, **kwargs)

    monkeypatch.setattr(adapter.MapTracker, "locate_map", fail_cache_registration)
    game = FakeGame(auto)
    with pytest.raises(RuntimeError, match="无法配准"):
        adapter.run_navigation(game, {"target": [480, 260], "target_space": "map",
                                      "map_reference": str(reference), "scope": "test/1F",
                                      "cache_dir": str(tmp_path)})
    assert len(calls) == 2
    assert not auto.input_handler.events
    assert len(list(tmp_path.glob("*.npz"))) == 1
    assert game.transitions[-1] == "main"


@pytest.mark.parametrize("bound_reference", [False, True], ids=["screen_rebuilds", "map_reference_stops"])
def test_cache_with_opposite_floor_polarity_is_not_reused(tmp_path, monkeypatch, bound_reference):
    auto = MapAuto()
    auto.reference = 245 - auto.reference  # Dark floor (65), bright feature strokes (175).
    use_clock(monkeypatch, auto)
    scope = "test/1F"
    adapter.run_navigation(FakeGame(auto), {"target": target_on_screen(auto, auto.position),
                                          "scope": scope, "cache_dir": str(tmp_path)})
    reference, = tmp_path.glob("*.npz")
    assert NavigationMap.load(reference).appearance["floor_value"] < 128
    with np.load(reference, allow_pickle=False) as archive:
        cached = {name: archive[name] for name in archive.files}
    metadata = json.loads(str(cached["metadata"]))
    metadata["appearance"] = {"floor_value": 208, "min_value": 163, "max_value": 237}
    cached["metadata"] = json.dumps(metadata)
    with reference.open("wb") as file:
        np.savez_compressed(file, **cached)
    original = reference.read_bytes()

    game = FakeGame(auto)
    step = {"target": target_on_screen(auto, [485, 270]), "scope": scope, "cache_dir": str(tmp_path)}
    if bound_reference:
        step.update(target=[485, 270], target_space="map", map_reference=str(reference))
        with pytest.raises(RuntimeError, match="cache_appearance_mismatch"):
            adapter.run_navigation(game, step)
        assert not auto.input_handler.events
        assert reference.read_bytes() == original
        assert game.transitions == ["map", "main"]
    else:
        result = adapter.run_navigation(game, step)
        assert result["status"] == "arrived" and result["moves"] > 0
        assert np.linalg.norm(auto.position - [485, 270]) <= 7
        assert NavigationMap.load(result["map_reference"]).appearance["floor_value"] < 128
    assert not auto.input_handler.held and auto.mode == "main"


def test_decorated_region_legacy_cache_remains_usable_with_bound_map_target(tmp_path, monkeypatch):
    import hashlib

    def inspect_navigation(target, navmap, observe, move, checkpoint, **kwargs):
        result = {"status": "arrived", "target": target.tolist()}
        kwargs["on_progress"](result)
        return result

    monkeypatch.setattr(adapter, "navigate", inspect_navigation)
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    scope = "匹诺康尼/黄金的时刻/1层"
    first = adapter.run_navigation(FakeGame(auto), {"target": target_on_screen(auto, [480, 260]),
                                                  "scope": scope, "cache_dir": str(tmp_path)})
    reference = next(tmp_path.glob("*.npz"))
    legacy_prefix = hashlib.sha256("匹诺康尼/↑黄金的时刻/1层".encode()).hexdigest()[:12]
    legacy_reference = reference.with_name(legacy_prefix + reference.name[12:])
    reference.rename(legacy_reference)
    auto = MapAuto(pan=(19, -13))
    use_clock(monkeypatch, auto)
    result = adapter.run_navigation(FakeGame(auto), {"target": [480, 260], "target_space": "map",
        "map_reference": str(legacy_reference), "scope": scope, "cache_dir": str(tmp_path)})
    assert result["scope"] == first["scope"] == scope
    assert result["map_reference"] == str(legacy_reference.resolve())
    assert result["target"] == [480, 260]
    assert len(list(tmp_path.glob("*.npz"))) == 1


def test_navigation_only_route_does_not_require_calibrated_start_or_map_assets(tmp_path):
    data = {"schema": 1, "name": "当前地图目标", "region": "自动识别",
            "chests": [{"id": "destination", "steps": [{"type": "navigate", "target": [.6, .5]}]}]}
    route_file = tmp_path / "destination.json"
    route_file.write_text(json.dumps(data), encoding="utf-8")
    route = load_route(route_file)
    game = Mock()
    result = run_route(route, game, lambda message: None, navigate_to="destination")
    assert result["navigation_status"] == "arrived"
    game.check_region.assert_not_called()
    game.matches.assert_not_called()
    game.execute.assert_called_once_with(route["chests"][0]["steps"][0])


def test_navigation_lift_connection_does_not_require_legacy_start_assets(tmp_path):
    data = {"schema": 1, "name": "升降台跨层", "region": "自动识别", "chests": [{
        "id": "upstairs", "steps": [
            {"type": "navigate", "target": [.5, .5], "target_floor": "1F"},
            {"type": "lift", "direction": "up"},
            {"type": "wait_for", "expect": {"text": "二层出口"}},
            {"type": "navigate", "target": [.6, .5], "target_floor": "2F"},
        ]}]}
    route_file = tmp_path / "lift.json"
    route_file.write_text(json.dumps(data), encoding="utf-8")
    route = load_route(route_file)
    assert route["region_template"] is None and route["start_template"] is None
    game = Mock()
    result = run_route(route, game, lambda message: None, navigate_to="upstairs")
    assert result["navigation_status"] == "arrived"
    assert [call.args[0]["type"] for call in game.execute.call_args_list] == [
        "navigate", "lift", "wait_for", "navigate"]
    game.matches.assert_not_called()


@pytest.mark.parametrize("state,status", [
    ({"display_floor": "2F", "player_floor": "1F"}, "needs_level_connection"),
    ({"display_floor": "1F", "player_floor": "2F"}, "display_floor_mismatch"),
    ({"display_floor": "2F", "player_floor": None}, "floor_unconfirmed"),
])
def test_target_floor_checks_actual_floor_even_with_explicit_scope(tmp_path, monkeypatch, state, status):
    auto = MapAuto()
    auto.perform_ocr = Mock()
    auto.ocr_result = []
    game = FakeGame(auto)
    monkeypatch.setattr("utils.navigation_tracking.read_level_state", lambda image, lines: state)
    navigate = Mock()
    monkeypatch.setattr(adapter, "navigate", navigate)
    result = adapter.run_navigation(game, {"target": target_on_screen(auto, auto.position),
        "target_floor": "2层", "scope": "test/2F", "cache_dir": str(tmp_path)})
    assert result["status"] == status
    assert result["target_floor"] == "2F"
    assert result["moves"] == 0 and not result["floor_verified"]
    auto.perform_ocr.assert_called_once()
    navigate.assert_not_called()
    assert game.transitions == ["map", "main"]
    assert not auto.input_handler.events


class LevelMapAuto(MapAuto):
    """两个楼层故意使用相同地图地形，仅新帧左侧指示器反映换层。"""
    def __init__(self):
        super().__init__()
        self.player_floor = self.display_floor = "2F"
        self.change_after_move = None
        self.perform_ocr = Mock()
        self.ocr_result = []
        for text, top in [("2层", 865), ("1层", 951)]:
            box = (np.array([[45, top], [85, top], [85, top + 27], [45, top + 27]]) * (2 / 3)).tolist()
            self.ocr_result.append({"box": box, "txt": text, "score": .99})

    def take_screenshot(self):
        if super().take_screenshot() is False:
            return False
        if self.mode == "map":
            image = cv2.cvtColor(self.screenshot, cv2.COLOR_RGB2BGR)
            def rectangle(box, value):
                left, top, right, bottom = np.rint(np.array(box) * (2 / 3)).astype(int)
                cv2.rectangle(image, (left, top), (right, bottom), (value,) * 3, -1)
            rectangle([35, 750, 95, 1007], 110)
            if self.display_floor in {"1F", "2F"}:
                top = 840 if self.display_floor == "2F" else 927
                rectangle([40, top, 90, top + 79], 240)
            if self.player_floor in {"1F", "2F"}:
                top = 846 if self.player_floor == "2F" else 933
                marker = np.array([[58, top], [72, top], [65, top + 14]]) * (2 / 3)
                cv2.fillPoly(image, [np.rint(marker).astype(np.int32)], (255, 220, 0))
            self.screenshot = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return True

    def advance(self, seconds):
        super().advance(seconds)
        if self.change_after_move is not None and self.input_handler.held:
            self.player_floor, self.display_floor = self.change_after_move


@pytest.mark.parametrize("player,display,status", [
    ("1F", "2F", "needs_level_connection"),
    (None, "2F", "floor_unconfirmed"),
    ("2F", "1F", "display_floor_mismatch"),
])
def test_midroute_floor_change_stops_before_old_map_localization_or_next_input(
        tmp_path, monkeypatch, player, display, status):
    auto = LevelMapAuto()
    use_clock(monkeypatch, auto)
    scope = "测试行星/测试区域/2层"
    reference = tmp_path / f"{hashlib.sha256(scope.encode()).hexdigest()[:12]}-floor.npz"
    NavigationMap.from_screenshot(auto.reference, player=auto.position).save(reference)
    original_cache = reference.read_bytes()
    auto.change_after_move = player, display
    traversed = Mock()
    monkeypatch.setattr(NavigationMap, "mark_traversed", traversed)
    recovery = Mock(wraps=adapter.recover_player_map)
    monkeypatch.setattr(adapter, "recover_player_map", recovery)
    game = FakeGame(auto)
    result = adapter.run_navigation(game, {"target": [500, 270], "target_space": "map",
        "map_reference": str(reference), "target_floor": "2F", "scope": scope,
        "cache_dir": str(tmp_path), "tracking": "map"})
    assert result["status"] == status
    assert result["moves"] == 1
    assert not result["position_confirmed"] and not result["arrival_verified"]
    assert result["trace"][-1]["to"] is None
    assert len([event for event in auto.input_handler.events if event[0] == "down"]) == 1
    assert reference.read_bytes() == original_cache
    assert auto.perform_ocr.call_count == 1  # New map pixels reuse only the initial label positions.
    recovery.assert_not_called()
    traversed.assert_not_called()
    assert not auto.input_handler.held and game.transitions[-1] == "main"


def test_expansion_checks_actual_floor_before_registering_or_integrating_its_frame(tmp_path, monkeypatch):
    auto = LevelMapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    auto.drag_mouse = Mock(wraps=auto.drag_mouse)
    registered = []
    locate = adapter.MapTracker.locate_map
    def observe_map(tracker, image, *args, **kwargs):
        registered.append(auto.player_floor)
        return locate(tracker, image, *args, **kwargs)
    monkeypatch.setattr(adapter.MapTracker, "locate_map", observe_map)

    def expand_after_floor_change(target, navmap, observe, move, checkpoint, **kwargs):
        kwargs["on_progress"]({"status": "running", "moves": 0, "position_confirmed": True})
        auto.player_floor = "1F"
        kwargs["refresh"](auto.position, target)
        raise AssertionError("Changed-floor map must not be integrated")
    monkeypatch.setattr(adapter, "navigate", expand_after_floor_change)
    result = adapter.run_navigation(game, {"target": target_on_screen(auto, [500, 270]),
        "target_floor": "2F", "scope": "测试行星/测试区域/2层", "cache_dir": str(tmp_path)})
    assert result["status"] == "needs_level_connection"
    assert not result["position_confirmed"] and not result["arrival_verified"]
    assert registered == ["2F"]
    assert not list(tmp_path.glob("*.npz"))
    assert auto.perform_ocr.call_count == 1
    auto.drag_mouse.assert_not_called()


@pytest.mark.parametrize("scope", ["测试行星/测试区域/1层", "测试区域/1F"])
def test_explicit_scope_floor_cannot_select_old_floor_cache_despite_correct_target_floor(tmp_path, monkeypatch, scope):
    auto = LevelMapAuto()
    use_clock(monkeypatch, auto)
    reference = tmp_path / f"{hashlib.sha256(scope.encode()).hexdigest()[:12]}-old.npz"
    reference.write_bytes(b"old-floor-must-not-be-loaded")
    load = Mock(side_effect=AssertionError("Wrong-floor reference must not be read"))
    monkeypatch.setattr(NavigationMap, "load", load)
    with pytest.raises(ValueError, match="scope_floor_mismatch"):
        adapter.run_navigation(FakeGame(auto), {"target": [500, 270], "target_space": "map",
            "map_reference": str(reference), "target_floor": "2F", "scope": scope,
            "cache_dir": str(tmp_path)})
    load.assert_not_called()
    assert not auto.input_handler.events
    assert reference.read_bytes() == b"old-floor-must-not-be-loaded"


def test_navigation_without_target_floor_does_not_add_floor_ocr(tmp_path, monkeypatch):
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    auto.perform_ocr = Mock()
    auto.ocr_result = []
    floor_read = Mock(side_effect=AssertionError("Ordinary navigation must not read floors"))
    monkeypatch.setattr("utils.navigation_tracking.read_level_state", floor_read)
    result = adapter.run_navigation(FakeGame(auto), {"target": target_on_screen(auto, [485, 270]),
        "cache_dir": str(tmp_path)})
    assert result["status"] == "arrived"
    assert auto.perform_ocr.call_count == 1  # Existing automatic scope read only.
    floor_read.assert_not_called()


def test_same_floor_navigation_reuses_labels_but_checks_new_map_pixels(tmp_path, monkeypatch):
    auto = LevelMapAuto()
    use_clock(monkeypatch, auto)
    result = adapter.run_navigation(FakeGame(auto), {"target": target_on_screen(auto, [485, 270]),
        "target_floor": "2F", "scope": "测试行星/测试区域/2层", "cache_dir": str(tmp_path)})
    assert result["status"] == "arrived" and result["floor_verified"]
    assert result["localizations"] > 2
    assert auto.perform_ocr.call_count == 2  # Initial labels and independent final confirmation only.


@pytest.mark.parametrize("final_player,status", [("2F", "arrived"), ("1F", "needs_level_connection"),
                                                (None, "floor_unconfirmed")])
def test_map_arrival_is_published_only_after_fresh_actual_floor_confirmation(
        tmp_path, monkeypatch, final_player, status):
    auto = MapAuto()
    auto.perform_ocr = Mock()
    auto.ocr_result = []
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    levels = Mock(side_effect=[{"display_floor": "2F", "player_floor": "2F"},
                               {"display_floor": "2F", "player_floor": final_player}])
    monkeypatch.setattr("utils.navigation_tracking.read_level_state", levels)

    def same_xy_arrived(target, navmap, observe, move, checkpoint, **kwargs):
        result = {"status": "arrived", "moves": 0, "position": auto.position.tolist()}
        kwargs["on_progress"](result)
        return result

    monkeypatch.setattr(adapter, "navigate", same_xy_arrived)
    seen = []
    result = adapter.run_navigation(game, {"target": target_on_screen(auto, auto.position),
        "target_floor": "2F", "scope": "test/2F", "cache_dir": str(tmp_path)},
        on_progress=lambda row: seen.append(dict(row)))
    assert result["status"] == status
    assert result["floor_verified"] is (status == "arrived")
    assert [row["status"] for row in seen] == ["verifying_floor", status]
    assert all(row.get("floor_verified") for row in seen if row["status"] == "arrived")
    assert auto.perform_ocr.call_count == 2
    assert levels.call_count == 2
    assert game.last_navigation_result is result
    assert game.transitions[-1] == "main"
    assert not auto.input_handler.events


def test_visual_fallback_cannot_bypass_target_floor_confirmation(tmp_path, monkeypatch):
    auto = MapAuto()
    auto.perform_ocr = Mock()
    auto.ocr_result = []
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    monkeypatch.setattr("utils.navigation_tracking.read_level_state", Mock(side_effect=[
        {"display_floor": "2F", "player_floor": "2F"},
        {"display_floor": "2F", "player_floor": "1F"},
    ]))

    def no_map_path(target, navmap, observe, move, checkpoint, **kwargs):
        result = {"status": "no_path", "moves": 0}
        kwargs["on_progress"](result)
        return result

    monkeypatch.setattr(adapter, "navigate", no_map_path)
    monkeypatch.setattr(adapter, "run_visual_navigation", Mock(return_value={
        "status": "arrived", "arrival_verified": True, "moves": 0}))
    result = adapter.run_navigation(game, {"target": [.5, .5], "target_floor": "2F",
        "scope": "test/2F", "cache_dir": str(tmp_path),
        "visual_fallback": {"image": "goal.png", "expect": {"text": "目标交互"}}})
    assert result["status"] == "needs_level_connection"
    assert not result["floor_verified"]
    assert not result["arrival_verified"]
    assert result["map_result"]["status"] == "no_path"
    assert game.transitions[-1] == "main"
    assert not auto.input_handler.events


def test_navigation_can_cross_confirmed_connection_without_legacy_start_assets(tmp_path, monkeypatch):
    from utils.navigation_levels import normalize_floor

    auto = MapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    game.auto.perform_ocr = Mock()
    floor = {"planet": "测试行星", "region": "测试区域", "floor": "1层"}
    auto.ocr_result = []
    monkeypatch.setattr(adapter, "read_map_scope", lambda image, lines: dict(floor))
    monkeypatch.setattr("utils.navigation_tracking.read_level_state", lambda image, lines: {
        "display_floor": normalize_floor(floor["floor"]), "player_floor": normalize_floor(floor["floor"])})
    first_goal, second_goal = [470, 230], [460, 270]
    data = {"schema": 1, "name": "经确认连接到新楼层", "region": "自动识别",
            "chests": [{"id": "destination", "steps": [
                {"type": "navigate", "target": target_on_screen(auto, first_goal),
                 "target_floor": "1层", "cache_dir": str(tmp_path / "cache")},
                {"type": "interact", "text": "前往二层", "expect": {"text": "二层出口"}},
                {"type": "navigate", "target": target_on_screen(auto, second_goal),
                 "target_floor": "2层", "cache_dir": str(tmp_path / "cache")},
            ]}]}
    route_file = tmp_path / "connection.json"
    route_file.write_text(json.dumps(data), encoding="utf-8")
    route = load_route(route_file)
    results = []

    def execute(step):
        if step["type"] == "interact":
            assert results[-1]["status"] == "arrived"
            assert not auto.input_handler.held
            # 模拟任务层已经独立确认连接出口；新层外观故意与旧层相同。
            floor["floor"] = "2层"
            auto.position[:] = [420., 230.]
        else:
            results.append(adapter.run_navigation(game, step))

    game.execute = execute
    game.check_region = Mock()
    game.matches = Mock()
    result = run_route(route, game, lambda message: None, navigate_to="destination")
    assert result["navigation_status"] == "arrived"
    assert len(results) == 2
    assert all(row["status"] == "arrived" and row["calibration_probes"] >= 2 for row in results)
    assert all(row["floor_verified"] and row["arrival_verified"] for row in results)
    assert np.linalg.norm(auto.position - second_goal) <= 7
    assert auto.perform_ocr.call_count == 4
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 2
    game.check_region.assert_not_called()
    game.matches.assert_not_called()
    assert not auto.input_handler.held


@pytest.mark.parametrize("map_status,has_fallback", [("no_path", True), ("arrived", True),
                                                   ("no_path", False)])
def test_map_without_path_can_handoff_to_task_visual_target_after_releasing_input(
        tmp_path, monkeypatch, map_status, has_fallback):
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)

    def map_navigation(target, navmap, observe, move, checkpoint, **kwargs):
        move("w", .1, hold=True)
        assert auto.input_handler.held == {"w"}
        result = {"status": map_status, "moves": 1}
        kwargs["on_progress"](result)
        return result

    def visual_navigation(current_game, visual_step, after_segment):
        assert current_game is game and auto.mode == "main"
        assert not auto.input_handler.held
        assert len(list(tmp_path.glob("*.npz"))) == 1
        assert visual_step["image"] == "destination.png"
        assert visual_step["expect"]["text"] == "目的地专属交互"
        assert visual_step["cancel_file"] == str(tmp_path / "cancel")
        return {"status": "arrived", "arrival_verified": True}

    monkeypatch.setattr(adapter, "navigate", map_navigation)
    fallback = Mock(side_effect=visual_navigation)
    monkeypatch.setattr(adapter, "run_visual_navigation", fallback)
    step = {"target": [.5, .5], "cache_dir": str(tmp_path), "cancel_file": str(tmp_path / "cancel")}
    if has_fallback:
        step["visual_fallback"] = {"image": "destination.png", "expect": {"text": "目的地专属交互"}}
    result = adapter.run_navigation(game, step)
    if map_status == "no_path" and has_fallback:
        assert result["arrival_verified"]
        assert result["map_result"]["status"] == "no_path"
        assert game.last_navigation_result is result
        fallback.assert_called_once()
    else:
        assert result["status"] == map_status
        fallback.assert_not_called()


def test_navigation_visual_fallback_resolves_its_target_conditions_and_memory(tmp_path):
    image_file = tmp_path / "目标.png"
    ok, encoded = cv2.imencode(".png", np.ones((10, 10, 3), np.uint8))
    assert ok
    image_file.write_bytes(encoded.tobytes())
    data = {"schema": 1, "name": "地图缺口转地标", "region": "自动识别",
            "chests": [{"id": "target", "steps": [{"type": "navigate", "target": [.5, .5],
                "visual_fallback": {"image": "目标.png", "expect": {"text": "目的地交互"},
                                    "memory_path": "探索记忆"}}]}]}
    route_file = tmp_path / "fallback.json"
    route_file.write_text(json.dumps(data), encoding="utf-8")
    fallback = load_route(route_file)["chests"][0]["steps"][0]["visual_fallback"]
    assert fallback["image"] == str(image_file.resolve())
    assert fallback["memory_path"] == str((tmp_path / "探索记忆").resolve())
    assert fallback["expect"]["text"] == "目的地交互"


def test_activity_hud_uses_its_condition_before_visual_exploration(monkeypatch):
    game = FakeGame(MapAuto())
    game.require_world = Mock(side_effect=AssertionError("活动没有普通大世界HUD"))
    game.condition_visible = Mock(return_value=False)
    explorer = Mock(return_value={"status": "landmark_visible"})
    monkeypatch.setattr("utils.navigation_scene.explore_to_landmark", explorer)
    step = {"image": "goal.png", "when": {"text": "活动进行中"}}
    with pytest.raises(RuntimeError, match="活动状态不匹配"):
        adapter.run_visual_navigation(game, step)
    explorer.assert_not_called()
    game.condition_visible.return_value = True
    assert adapter.run_visual_navigation(game, step)["status"] == "landmark_visible"
    game.require_world.assert_not_called()


def test_cancellation_releases_held_keys_and_retains_learned_map(tmp_path, monkeypatch):
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)

    def cancelled_navigation(target, navigation_map, observe, move, checkpoint, **kwargs):
        navigation_map.mark_traversed([400, 240], [450, 240])
        move("wd", .1, hold=True)
        assert auto.input_handler.held == {"w", "d"}
        raise StopRequested()

    monkeypatch.setattr(adapter, "navigate", cancelled_navigation)
    with pytest.raises(StopRequested):
        adapter.run_navigation(game, {"target": [.5, .5], "cache_dir": str(tmp_path)})
    assert not auto.input_handler.held
    assert game.transitions[-1] == "main"
    cache_file, = tmp_path.glob("*.npz")
    assert NavigationMap.load(cache_file).traversed


def test_cancel_file_stops_synchronous_navigation_and_releases_actual_keys(tmp_path, monkeypatch):
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    cancel_file = tmp_path / "cancel"
    advance = auto.advance

    def advance_and_cancel(seconds):
        advance(seconds)
        cancel_file.touch()

    auto.advance = advance_and_cancel
    with pytest.raises(RuntimeError, match="取消标记"):
        adapter.run_navigation(game, {"target": target_on_screen(auto, [485, 270]),
                                      "tracking": "map", "cache_dir": str(tmp_path / "cache"),
                                      "cancel_file": str(cancel_file)})
    assert not auto.input_handler.held
    assert game.last_navigation_result["moves"] == 1
    assert game.last_navigation_result["trace"][-1]["to"] is None
    assert not game.last_navigation_result["position_confirmed"]
    assert game.transitions[-1] == "main"


def test_partial_multikey_input_rejection_releases_first_key(tmp_path, monkeypatch):
    auto = MapAuto()
    auto.reject_second_key = True
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)

    def rejected_navigation(target, navigation_map, observe, move, checkpoint, **kwargs):
        move("wd", .1, hold=True)

    monkeypatch.setattr(adapter, "navigate", rejected_navigation)
    with pytest.raises(RuntimeError, match="按下失败"):
        adapter.run_navigation(game, {"target": [.5, .5], "cache_dir": str(tmp_path)})
    assert not auto.input_handler.held
    assert game.transitions[-1] == "main"


def test_localization_failure_after_movement_releases_input(tmp_path, monkeypatch):
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    initial_press = auto.press_key_down

    def press_then_hide_arrow(key, pause=True):
        result = initial_press(key, pause=pause)
        auto.hide_player = True
        return result

    auto.press_key_down = press_then_hide_arrow
    with pytest.raises(RuntimeError, match="定位失败"):
        adapter.run_navigation(game, {"target": target_on_screen(auto, [480, 270]),
                                      "tracking": "map", "cache_dir": str(tmp_path)})
    assert not auto.input_handler.held
    assert game.transitions[-1] == "main"
    assert len(list(tmp_path.glob("*.npz"))) == 1


@pytest.mark.parametrize("kind,runner", [("navigate", "run_navigation"),
                                        ("vision_navigate", "run_visual_navigation")])
def test_unarrived_navigation_does_not_allow_chest_scan(monkeypatch, kind, runner):
    monkeypatch.setattr(adapter, runner, lambda *args, **kwargs: {"status": "no_path"})
    scan = Mock()
    game = TreasureGame(Mock(), Mock(), lambda: None)
    with pytest.raises(RuntimeError, match="导航未到达目标"):
        game.execute({"type": kind, "target": [.5, .5]}, after_segment=scan)
    scan.assert_not_called()


@pytest.mark.parametrize("crop", [None, [0, 0, 1, 1]])
def test_vision_route_resolves_goal_and_memory_without_map_metadata(tmp_path, crop):
    goal = np.random.default_rng(7).integers(0, 255, (18, 24, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "goal.png"), goal)
    template = {"image": "goal.png"}
    data = {"schema": 1, "name": "visual navigation", "region": "test",
            "region_template": template, "start_template": template,
            "chests": [{"id": "target", "steps": [{"type": "vision_navigate",
                         "image": "goal.png", "memory_path": "memory", "camera_locked": True}]}]}
    if crop is not None:
        data["chests"][0]["steps"][0]["crop"] = crop
    route_file = tmp_path / "route.json"
    route_file.write_text(json.dumps(data), encoding="utf-8")
    loaded = load_route(route_file)
    step = loaded["chests"][0]["steps"][0]
    assert step["image"] == str((tmp_path / "goal.png").resolve())
    assert step["memory_path"] == str((tmp_path / "memory").resolve())
    assert step["camera_locked"] is True
    assert step["crop"] == tuple(crop or [.08, .16, .84, .72])
    assert not any(key in step for key in ("metadata", "directions", "waypoints"))


@pytest.mark.parametrize("has_condition,condition_matches,status", [
    (False, False, "landmark_visible"), (True, False, None), (True, True, "arrived")])
def test_visual_adapter_requires_task_arrival_condition_after_visible_template(
        tmp_path, has_condition, condition_matches, status):
    goal = np.random.default_rng(7).integers(0, 255, (18, 24, 3), dtype=np.uint8)
    scene = np.zeros((216, 384, 3), np.uint8)
    scene[20:38, 320:344] = goal
    goal_file = tmp_path / "goal.png"
    cv2.imwrite(str(goal_file), goal)
    auto = MapAuto()

    def screenshot():
        auto.screenshot = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
        return True

    auto.take_screenshot = screenshot
    game = FakeGame(auto)
    game.condition_visible.return_value = condition_matches
    step = {"image": str(goal_file), "crop": [0, 0, 1, 1],
            "memory_path": str(tmp_path / "memory")}
    if has_condition:
        step["expect"] = {"text": "目标专属近距离交互"}
    result = adapter.run_visual_navigation(game, step)
    if status is not None:
        assert result["status"] == status
    else:
        assert result["status"] != "arrived"
    assert result["arrival_verified"] is (status == "arrived")
    if status is not None:
        assert result["moves"] == 0
    assert result["goal_score"] > .99
    assert game.last_navigation_result == result
    assert not auto.input_handler.held
    assert (tmp_path / "memory/graph.json").is_file()
    if has_condition:
        game.condition_visible.assert_any_call(step["expect"])
    else:
        game.condition_visible.assert_not_called()


def test_visual_adapter_releases_key_on_observer_error(tmp_path, monkeypatch):
    auto = MapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)

    def failed_explorer(goal_image, observe, move, checkpoint, **kwargs):
        move("w", .01)
        assert not auto.input_handler.held
        raise RuntimeError("视觉观察失败")

    monkeypatch.setattr("utils.navigation_scene.explore_to_landmark", failed_explorer)
    with pytest.raises(RuntimeError, match="视觉观察失败"):
        adapter.run_visual_navigation(game, {"image": str(tmp_path / "unused.png")})
    assert not auto.input_handler.held


def test_arrival_ocr_is_only_checked_periodically_during_approach(monkeypatch):
    auto = MapAuto()
    clock = use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    game.condition_visible.side_effect = [False, True]

    def approaching(goal_image, observe, move, checkpoint, *, verify_arrival, **kwargs):
        frame = np.zeros((100, 100, 3), np.uint8)
        assert not verify_arrival(frame)
        clock.now += .25
        assert not verify_arrival(frame)
        clock.now += .55
        assert verify_arrival(frame)
        return {"status": "arrived", "arrival_verified": True}

    monkeypatch.setattr("utils.navigation_scene.explore_to_landmark", approaching)
    result = adapter.run_visual_navigation(game, {"image": "goal.png", "expect": {"text": "目标交互"}})
    assert result["arrival_verified"]
    assert game.condition_visible.call_count == 2


def test_visual_map_position_uses_real_registration_and_rechecks_new_frames(tmp_path, monkeypatch):
    auto = LevelMapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    reference = tmp_path / "visual-map.npz"
    NavigationMap.from_screenshot(auto.reference, player=auto.position).save(reference)

    def explorer(goal, observe, move, checkpoint, *, locate_position, **kwargs):
        first = locate_position()
        move("d", .25)
        second = locate_position()
        assert np.allclose(np.asarray(second) - first, [15, 0], atol=1)
        assert auto.mode == "main"
        return {"status": "arrived", "arrival_verified": True}

    monkeypatch.setattr("utils.navigation_scene.explore_to_landmark", explorer)
    result = adapter.run_visual_navigation(game, {
        "image": "goal.png", "map_reference": str(reference), "target_floor": "2层"})
    assert len(result["position_observations"]) == 2
    assert all(item["location"]["status"] == "localized" for item in result["position_observations"])
    assert all(item["level_state"] == {"display_floor": "2F", "player_floor": "2F"}
               for item in result["position_observations"])
    auto.perform_ocr.assert_called_once()
    assert game.transitions == ["map", "main", "map", "main"]
    assert game.last_navigation_result is result
    assert not auto.input_handler.held


@pytest.mark.parametrize("change_after_move", [False, True])
def test_visual_map_position_stops_on_wrong_actual_floor_and_closes_map(
        tmp_path, monkeypatch, change_after_move):
    auto = LevelMapAuto()
    use_clock(monkeypatch, auto)
    game = FakeGame(auto)
    reference = tmp_path / "visual-map.npz"
    NavigationMap.from_screenshot(auto.reference, player=auto.position).save(reference)
    if change_after_move:
        auto.change_after_move = ("1F", "2F")
    else:
        auto.player_floor = "1F"

    def explorer(goal, observe, move, checkpoint, *, locate_position, **kwargs):
        locate_position()
        move("d", .25)
        locate_position()
        raise AssertionError("错层后不得继续移动")

    monkeypatch.setattr("utils.navigation_scene.explore_to_landmark", explorer)
    with pytest.raises(RuntimeError, match="needs_level_connection"):
        adapter.run_visual_navigation(game, {
            "image": "goal.png", "map_reference": str(reference), "target_floor": "2F"})
    assert len([event for event in auto.input_handler.events if event[0] == "down"]) == int(change_after_move)
    assert game.last_navigation_result["status"] == "needs_level_connection"
    assert not game.last_navigation_result["arrival_verified"]
    assert game.transitions[-1] == "main" and auto.mode == "main"
    assert not auto.input_handler.held
    auto.perform_ocr.assert_called_once()


def test_visual_map_position_requires_target_floor_before_input(monkeypatch):
    game = FakeGame(MapAuto())
    with pytest.raises(ValueError, match="target_floor"):
        adapter.run_visual_navigation(game, {"image": "goal.png", "map_reference": "unused.npz"})
    assert game.transitions == []
    assert not game.auto.input_handler.events


def test_visual_cli_accepts_arrival_condition_without_initializing_game(tmp_path, monkeypatch):
    import argparse
    import ast
    import os
    import sys
    from pathlib import Path
    from utils.tasks import AVAILABLE_TASKS

    source = ast.parse((Path(__file__).resolve().parents[2] / "main.py").read_text(encoding="utf-8"))
    definition = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "parse_args")
    namespace = {"argparse": argparse, "os": os, "sys": sys, "AVAILABLE_TASKS": AVAILABLE_TASKS,
                 "AFTER_FINISH_CHOICES": ("None",)}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "main.py", "exec"), namespace)
    goal = tmp_path / "goal.png"
    goal.write_bytes(b"placeholder: parser checks file existence")
    monkeypatch.setattr(sys, "argv", ["main.py", "navigate", "--navigation-landmark", str(goal),
                                      "--navigation-arrival-text", "目标设施", "--navigation-fixed-camera"])
    args = namespace["parse_args"]()
    assert args.navigation_arrival_text == "目标设施"
    assert args.navigation_fixed_camera
    monkeypatch.setattr(sys, "argv", ["main.py", "navigate", "--navigation-target", ".5", ".5",
                                      "--navigation-target-floor", "地下1层"])
    args = namespace["parse_args"]()
    assert args.navigation_target_floor == "B1F"
    monkeypatch.setattr(sys, "argv", ["main.py", "navigate", "--navigation-target", ".5", ".5",
                                      "--navigation-landmark", str(goal),
                                      "--navigation-arrival-text", "目标设施"])
    args = namespace["parse_args"]()
    assert args.navigation_target == [.5, .5]
    assert args.navigation_landmark == str(goal)
    assert args.navigation_arrival_text == "目标设施"
    monkeypatch.setattr(sys, "argv", ["main.py", "navigate", "--navigation-target", ".5", ".5",
                                      "--navigation-arrival-text", "目标设施"])
    with pytest.raises(SystemExit) as error:
        namespace["parse_args"]()
    assert error.value.code == 2
