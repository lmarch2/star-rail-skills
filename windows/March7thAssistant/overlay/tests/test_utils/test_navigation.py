"""在有碰撞的二维环境中运行完整导航控制回路，不使用人工方向/路点。"""
from unittest.mock import Mock

import json

import numpy as np
import pytest

from utils.navigation import HeldMovement, NAVIGATION_HOLD_LEASE, navigate
from utils.navigation_map import NavigationMap


class World:
    def __init__(self, mask, start, speed=45, angle=0):
        self.mask = mask
        self.position = np.asarray(start, float)
        self.speed = speed
        self.angle = angle
        self.count = 0
        self.held = False
        self.camera_changes = {}
        self.speed_changes = {}

    def observe(self):
        return {"status": "localized", "player": {"reference": self.position.tolist()},
                "mode": "minimap", "camera_heading": self.angle}

    def move(self, keys, seconds, hold=False):
        self.count += 1
        vector = sum((np.array({"w": [1, 0], "s": [-1, 0], "d": [0, 1], "a": [0, -1]}[key], float)
                      for key in keys))
        vector /= np.linalg.norm(vector)
        rotation = np.array([[np.cos(self.angle), -np.sin(self.angle)],
                             [np.sin(self.angle), np.cos(self.angle)]])
        delta = rotation @ vector * self.speed * seconds
        # 小步碰撞扫描，禁止穿墙到另一侧后伪称成功。
        source = self.position.copy()
        for fraction in np.linspace(0, 1, max(2, int(np.linalg.norm(delta) * 3))):
            candidate = source + delta * fraction
            x, y = np.rint(candidate).astype(int)
            if not (0 <= y < self.mask.shape[0] and 0 <= x < self.mask.shape[1] and self.mask[y, x]):
                break
            self.position[:] = candidate
        self.held = hold
        self.angle = self.camera_changes.get(self.count, self.angle)
        self.speed = self.speed_changes.get(self.count, self.speed)

    def stop(self):
        self.held = False


def run(world, known_mask, target, **kwargs):
    navigation_map = NavigationMap.from_mask(known_mask, cell_size=2, clearance=1)
    return navigate(target, navigation_map, world.observe, world.move, lambda: None,
                    stop=world.stop, tolerance=4, **kwargs), navigation_map


def visible_floor(world):
    """模拟画面仅报告当前镜头下实际地面连续的短走廊，不知道规划地图。"""
    directions = {}
    rotation = np.array([[np.cos(world.angle), -np.sin(world.angle)],
                         [np.sin(world.angle), np.cos(world.angle)]])
    for key, unit in {"w": (1, 0), "a": (0, -1), "d": (0, 1)}.items():
        points = world.position + np.linspace(0, world.speed * .4, 50)[:, None] * (rotation @ unit)
        pixels = np.rint(points).astype(int)
        if (np.all(pixels >= 0) and np.all(pixels[:, 0] < world.mask.shape[1])
                and np.all(pixels[:, 1] < world.mask.shape[0])
                and np.all(world.mask[pixels[:, 1], pixels[:, 0]])):
            directions[key] = 1.
    return {"status": "candidates" if directions else "no_visible_exit", "directions": directions}


@pytest.mark.parametrize("angle,speed", [(0, 45), (.72, 25), (-1.13, 70)])
def test_automatic_directions_follow_u_detour(angle, speed):
    mask = np.ones((160, 180), np.uint8)
    mask[30:130, 65:75] = 0
    mask[30:40, 65:130] = 0
    mask[120:130, 65:130] = 0
    world = World(mask, (100, 80), speed, angle)
    result, _ = run(world, mask, (40, 80))
    assert result["status"] == "arrived"
    assert np.linalg.norm(world.position - [40, 80]) <= 4
    assert any(segment["to"][0] > 130 for segment in result["trace"])
    assert not world.held


def test_hidden_obstacle_replans_without_repeating_one_blocked_segment():
    known = np.ones((140, 180), np.uint8)
    actual = known.copy()
    actual[25:105, 80:87] = 0
    world = World(actual, (35, 65))
    blocked = []
    result, navmap = run(world, known, (145, 65), max_moves=220, on_blocked=blocked.append)
    assert result["status"] == "arrived"
    assert result["blocked_segments"] > 0
    assert result["replans"] > 1
    assert blocked
    assert blocked[0]["reason"] == "confirmed_no_progress"
    assert blocked[0]["keys"]
    assert blocked[0]["attempt"]["input_status"] == "sent"
    assert blocked[0]["attempt"]["keys"] == blocked[0]["keys"]
    json.dumps(blocked[0])
    assert blocked[0]["map_samples_before_block_write"]
    assert all(sample["raw_state"] == 1 for sample in blocked[0]["map_samples_before_block_write"])
    for key in ("from", "contact", "planned_end", "position", "displacement"):
        assert np.asarray(blocked[0][key]).shape == (2,)
    assert navmap.failed_segments
    assert np.linalg.norm(world.position - [145, 65]) <= 4
    assert not world.held


class SlidingWorld(World):
    """实体只阻挡墙面法向，斜走仍会沿墙滑动，地图未必显示此墙。"""
    def observe(self):
        observation = super().observe()
        observation.update(mode="map", camera_heading=None)
        return observation

    def move(self, keys, seconds, hold=False):
        self.count += 1
        vector = sum((np.array({"w": [1, 0], "s": [-1, 0], "d": [0, 1], "a": [0, -1]}[key], float)
                      for key in keys))
        vector /= np.linalg.norm(vector)
        rotation = np.array([[np.cos(self.angle), -np.sin(self.angle)],
                             [np.sin(self.angle), np.cos(self.angle)]])
        delta = rotation @ vector * self.speed * seconds
        steps = max(2, int(np.linalg.norm(delta) * 4))
        for _ in range(steps):
            for axis in (0, 1):
                candidate = self.position.copy()
                candidate[axis] += delta[axis] / steps
                x, y = np.rint(candidate).astype(int)
                if 0 <= y < self.mask.shape[0] and 0 <= x < self.mask.shape[1] and self.mask[y, x]:
                    self.position[:] = candidate
        self.held = hold
        self.angle = self.camera_changes.get(self.count, self.angle)
        self.speed = self.speed_changes.get(self.count, self.speed)


@pytest.mark.parametrize("angle", [.3, .5, .7, 1.2])
def test_hidden_wall_sliding_is_not_learned_as_free_motion_forever(angle):
    known = np.ones((220, 240), np.uint8)
    actual = known.copy()
    actual[15:190, 110:117] = 0
    world = SlidingWorld(actual, (45, 80), angle=angle)
    blocked = []
    result, navmap = run(world, known, (180, 95), max_moves=180, on_blocked=blocked.append)
    assert result["status"] == "arrived"
    assert result["blocked_segments"] > 0
    assert navmap.failed_segments
    assert any(entry.get("collision_check") for entry in result["trace"])
    event = next(event for event in blocked if event["reason"] == "reverse_asymmetry")
    json.dumps(event)
    assert event["verification_attempt"]["collision_check"] is True
    assert event["attempt"]["input_status"] == "sent"
    assert all(sample["raw_state"] == 1 for sample in event["map_samples_before_block_write"])
    assert all(np.asarray(end)[0] > np.asarray(start)[0]
               for start, end in navmap.failed_segments)
    assert not world.held


@pytest.mark.parametrize("angle", [.3, 1.2])
def test_weak_reverse_startup_is_rechecked_before_discarding_free_axes(angle):
    class StartupWorld(SlidingWorld):
        def move(self, keys, seconds, hold=False):
            # 开图停步后的起步耗时，让 .2s 反向段不足以辨认自由速度。
            super().move(keys, max(0., seconds - .12), hold)

    known = np.ones((220, 240), np.uint8)
    actual = known.copy()
    actual[15:190, 110:117] = 0
    world = StartupWorld(actual, (45, 80), speed=20, angle=angle)
    blocked = []
    result, navmap = run(world, known, (180, 95), max_moves=180,
                         relocalize=world.observe, on_blocked=blocked.append)

    assert result["status"] == "arrived"
    assert np.linalg.norm(world.position - [180, 95]) <= 4
    event = next(event for event in blocked if event["reason"] == "reverse_asymmetry")
    verification = event["verification_attempt"]
    index = result["trace"].index(verification)
    first = result["trace"][index - 1]
    assert first["collision_check"] and first["keys"] == verification["keys"]
    assert first["seconds"] == .2 and verification["seconds"] == .4
    assert np.linalg.norm(np.asarray(first["to"]) - first["from"]) < 4
    assert np.linalg.norm(np.asarray(verification["to"]) - verification["from"]) >= 4
    assert first["relocalized"] and verification["relocalized"]
    assert navmap.failed_segments
    assert not world.held


@pytest.mark.parametrize("world_type", [World, SlidingWorld])
def test_scene_side_step_can_move_away_from_goal_and_verify_a_route_around_hidden_base(world_type):
    known = np.ones((180, 180), np.uint8)
    actual = known.copy()
    actual[65:115, 65:116] = 0
    world = world_type(actual, (99, 35), speed=45, angle=np.pi / 2)
    target = np.array([90, 150])
    aligned_at = []

    def align():
        assert not world.held
        aligned_at.append(world.count)
        return world.angle

    def inspect():
        assert not world.held and aligned_at[-1] < world.count
        return visible_floor(world)

    result, _ = run(world, known, target, max_moves=150, inspect_scene=inspect,
                    relocalize=world.observe, align_camera=align)
    recovery = [entry for entry in result["trace"] if entry.get("scene_recovery")]
    assert result["status"] == "arrived"
    assert np.linalg.norm(world.position - target) <= 4
    assert result["scene_checks"] == result["scene_moves"] == len(recovery) >= 3
    assert [entry["scene_check"] for entry in recovery] == list(range(1, len(recovery) + 1))
    assert all(entry["keys"] in entry["scene_directions"] for entry in recovery)
    assert [entry["keys"] for entry in recovery[:3]] == ["a", "a", "w"]
    assert all(entry["seconds"] == .4 and entry["relocalized"] for entry in recovery)
    first = result["trace"].index(recovery[0])
    assert result["trace"][first:first + 3] == recovery[:3]
    assert recovery[2]["from"][0] > 115  # 真正越过有限宽度后才出现前方走廊。
    assert np.linalg.norm(np.asarray(recovery[0]["to"]) - target) > np.linalg.norm(
        np.asarray(recovery[0]["from"]) - target)
    assert all(np.linalg.norm(np.asarray(entry["to"]) - entry["from"]) >= 4 for entry in recovery)
    assert not world.held


@pytest.mark.parametrize("collision", ["stopped", "sliding"])
def test_scene_without_side_candidates_stops_before_replanning_or_more_input(collision):
    known = np.ones((220, 240), np.uint8)
    actual = known.copy()
    if collision == "sliding":
        actual[15:190, 110:117] = 0
        world = SlidingWorld(actual, (45, 80), angle=.3)
        target = (180, 95)
    else:
        actual[65:115, 65:116] = 0
        world = World(actual, (99, 35), angle=np.pi / 2)
        target = (90, 150)
    navmap = NavigationMap.from_mask(known, cell_size=2, clearance=1)
    plan = Mock(wraps=navmap.plan)
    navmap.plan = plan
    blocked = []
    plan_count = []
    stopped_at = []

    def on_blocked(event):
        blocked.append(event)
        plan_count.append(plan.call_count)

    def inspect():
        assert not world.held
        stopped_at.append(world.count)
        return {"status": "no_visible_exit", "directions": {}}

    result = navigate(target, navmap, world.observe, world.move, lambda: None,
                      stop=world.stop, relocalize=world.observe, tolerance=4,
                      on_blocked=on_blocked, inspect_scene=inspect, align_camera=lambda: world.angle)
    assert result["status"] == "needs_scene_route"
    assert blocked[-1]["reason"] == ("reverse_asymmetry" if collision == "sliding"
                                     else "confirmed_no_progress")
    assert plan.call_count == plan_count[-1]
    assert result["scene_checks"] == 1 and result["scene_moves"] == 0
    assert result["last_scene"] == {"status": "no_visible_exit", "directions": {}}
    assert world.count == stopped_at[0] and not world.held


def test_small_real_scene_side_steps_continue_without_relearning_speed():
    known = np.ones((180, 180), np.uint8)
    actual = known.copy()
    actual[65:115, 65:116] = 0
    world = World(actual, (99, 35), speed=45, angle=np.pi / 2)

    def blocked(event):
        world.speed = 8

    result, _ = run(world, known, (90, 150), max_moves=10, on_blocked=blocked,
                    relocalize=world.observe, align_camera=lambda: world.angle,
                    inspect_scene=lambda: {"status": "candidates", "directions": {"a": 1.}})
    index = next(index for index, entry in enumerate(result["trace"]) if entry.get("scene_recovery"))
    entry = result["trace"][index]
    assert 1.5 <= np.linalg.norm(np.asarray(entry["to"]) - entry["from"]) < 4
    assert result["trace"][index + 1].get("scene_recovery")
    assert all(item["keys"] == entry["keys"] for item in result["trace"][index:])
    assert result["status"] == "move_limit" and not world.held


def test_visible_forward_probe_must_pass_motion_check_before_leaving_the_same_side():
    known = np.ones((200, 200), np.uint8)
    actual = known.copy()
    actual[65:115, 65:145] = 0
    world = World(actual, (99, 35), angle=np.pi / 2)

    def inspect():
        scene = visible_floor(world)
        # 可见地面候选会误把底座立面当路；移动反馈必须拒绝零进展的 W。
        scene["directions"]["w"] = 1.
        return scene

    result, _ = run(world, known, (90, 150), max_moves=150, inspect_scene=inspect,
                    relocalize=world.observe, align_camera=lambda: world.angle)
    recovery = [entry for entry in result["trace"] if entry.get("scene_recovery")]
    stopped = [index for index, entry in enumerate(recovery)
               if entry["keys"] == "w" and np.linalg.norm(np.asarray(entry["to"]) - entry["from"]) < 1.5]
    assert result["status"] == "arrived" and stopped
    assert all(recovery[index + 1]["keys"] == "a" for index in stopped)
    assert [entry["keys"] for entry in recovery[:4]] == ["a", "w", "a", "w"]
    assert not world.held


def test_slow_free_forward_is_measured_by_only_one_additional_short_segment():
    known = np.ones((180, 180), np.uint8)
    actual = known.copy()
    actual[65:115, 65:116] = 0
    world = World(actual, (99, 35), angle=np.pi / 2)

    def blocked(event):
        world.speed = 8

    result, _ = run(world, known, (90, 150), max_moves=150, on_blocked=blocked,
                    inspect_scene=lambda: visible_floor(world), relocalize=world.observe,
                    align_camera=lambda: world.angle)
    recovery = [entry for entry in result["trace"] if entry.get("scene_recovery")]
    first = next(index for index, entry in enumerate(recovery) if entry["keys"] == "w")
    pair = recovery[first:first + 2]
    assert result["status"] == "arrived"
    assert [(entry["keys"], entry["seconds"]) for entry in pair] == [("w", .4), ("w", .25)]
    lengths = [np.linalg.norm(np.asarray(entry["to"]) - entry["from"]) for entry in pair]
    assert all(1.5 <= length < 4 for length in lengths) and sum(lengths) >= 4
    index = result["trace"].index(pair[-1])
    assert not result["trace"][index + 1].get("scene_recovery")
    assert not world.held


def test_reverse_verification_does_not_recenter_scene_toward_the_retreat_heading():
    class RecenterWorld(SlidingWorld):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.facing = self.angle

        def move(self, keys, seconds, hold=False):
            unit = sum((np.array({"w": [1, 0], "s": [-1, 0], "d": [0, 1], "a": [0, -1]}[key])
                        for key in keys))
            self.facing = self.angle + np.arctan2(unit[1], unit[0])
            super().move(keys, seconds, hold)

    known = np.ones((220, 240), np.uint8)
    actual = known.copy()
    actual[15:190, 110:117] = 0
    world = RecenterWorld(actual, (45, 80), angle=.3)
    alignments, blocked, frames = [], [], []

    def align():
        assert not world.held
        alignments.append(world.count)
        world.angle = world.facing
        return world.angle

    def inspect():
        scene = visible_floor(world)
        frames.append((world.count, world.angle, world.facing, scene))
        return scene

    result, _ = run(world, known, (180, 95), inspect_scene=inspect,
                    relocalize=world.observe, align_camera=align, on_blocked=blocked.append)
    event = blocked[0]
    count, camera, facing, scene = frames[0]
    assert event["reason"] == "reverse_asymmetry" and count == event["moves"]
    assert abs(np.arctan2(np.sin(facing - camera), np.cos(facing - camera))) == pytest.approx(np.pi)
    assert "w" not in scene["directions"]
    assert all(count > aligned for aligned in alignments)
    assert result["status"] == "needs_scene_route" and not world.held


def test_failed_scene_side_step_does_not_try_other_side_from_the_old_frame():
    known = np.ones((180, 180), np.uint8)
    actual = known.copy()
    actual[65:115, 65:116] = 0
    actual[60:65, 88:90] = 0
    actual[60:65, 92:94] = 0
    world = World(actual, (99, 35), speed=45, angle=np.pi / 2)
    result, _ = run(world, known, (90, 150), relocalize=world.observe,
                    align_camera=lambda: world.angle,
                    inspect_scene=lambda: {"status": "candidates", "directions": {"a": 1., "d": .9}})
    recovery = [entry for entry in result["trace"] if entry.get("scene_recovery")]
    assert result["status"] == "needs_scene_route"
    assert result["scene_checks"] == result["scene_moves"] == len(recovery) == 1
    assert recovery[0]["keys"] == "a"
    assert np.linalg.norm(np.asarray(recovery[0]["to"]) - recovery[0]["from"]) < 4
    assert result["trace"][-1] is recovery[0] and not world.held


def test_walk_speed_and_camera_change_update_control_without_false_wall():
    mask = np.ones((170, 200), np.uint8)
    world = World(mask, (25, 75))
    world.speed_changes = {6: 12}
    world.camera_changes = {11: .83}
    result, _ = run(world, mask, (165, 90))
    assert result["status"] == "arrived"
    assert result["blocked_segments"] == 0


def test_camera_reset_precedes_each_route_move_and_reorients_learned_controls():
    mask = np.ones((180, 230), np.uint8)
    world = World(mask, (30, 40), angle=.37)
    reset_before_moves = []
    moves = []
    original_move = world.move

    def align_camera():
        assert not world.held, "回正前必须松开移动键"
        reset_before_moves.append(world.count + 1)
        # 原生回正可能大幅改变相机方向；不能沿用回正前已选的键。
        world.angle = (np.pi / 2, -.7, .4)[(len(reset_before_moves) - 1) % 3]
        return world.angle

    def move(keys, seconds, hold=False):
        moves.append({"hold": hold, "heading": world.angle})
        original_move(keys, seconds, hold)

    world.move = move
    result, navmap = run(world, mask, (190, 130), align_camera=align_camera)

    assert result["status"] == "arrived"
    assert np.linalg.norm(world.position - [190, 130]) <= 4
    route_moves = [index + 1 for index, entry in enumerate(result["trace"])
                   if not entry["calibration"]]
    assert len(route_moves) > 3
    assert reset_before_moves == route_moves
    assert result["camera_resets"] == len(route_moves)
    assert all(not move["hold"] for move in moves)
    assert all(entry["camera_heading"] == pytest.approx(moves[index]["heading"])
               for index, entry in enumerate(result["trace"]) if not entry["calibration"])
    assert result["blocked_segments"] == 0
    assert not navmap.failed_segments
    assert not world.held


def test_unconfirmed_camera_reset_stops_before_route_input_without_fake_wall():
    mask = np.ones((140, 180), np.uint8)
    world = World(mask, (25, 35))
    reset = Mock(return_value=None)
    result, navmap = run(world, mask, (145, 95), align_camera=reset)

    assert result["status"] == "camera_unresolved"
    reset.assert_called_once_with()
    assert world.count == result["calibration_probes"] == 2
    assert all(entry["calibration"] for entry in result["trace"])
    assert result["position_confirmed"]
    assert result["blocked_segments"] == 0
    assert not navmap.failed_segments
    assert not world.held


def test_localization_failure_releases_input():
    mask = np.ones((80, 80), np.uint8)
    world = World(mask, (20, 20))
    original = world.observe
    world.observe = lambda: original() if world.count < 5 else {"status": "not_localized", "reason": "lost"}
    evidence = []
    with pytest.raises(RuntimeError, match="定位失败"):
        run(world, mask, (65, 65), on_progress=evidence.append)
    assert not world.held
    assert len(evidence[-1]["trace"]) == world.count
    assert evidence[-1]["trace"][-1]["to"] is None
    assert evidence[-1]["trace"][-1]["input_status"] == "sent"
    assert not evidence[-1]["position_confirmed"]


def test_arrival_uses_actual_footprint_without_extra_planning_cell_margin():
    mask = np.ones((80, 80), np.int8)
    mask[42, 42] = 0
    world = World(mask, (40, 46))
    navmap = NavigationMap.from_mask(mask, cell_size=4, clearance=3)
    assert not navmap.line_clear(world.position, [46, 46])
    move = Mock(side_effect=AssertionError("A confirmed safe arrival needs no extra movement"))
    result = navigate([46, 46], navmap, world.observe, move, lambda: None,
                      stop=world.stop, tolerance=6)
    assert result["status"] == "arrived" and result["position_confirmed"]
    move.assert_not_called()
    assert not world.held


def test_close_target_behind_wall_is_not_arrival():
    mask = np.ones((100, 100), np.uint8)
    mask[10:90, 49:51] = 0
    world = World(mask, (47, 50), speed=20)
    result, _ = run(world, mask, (53, 50), max_moves=200)
    assert result["status"] == "arrived"
    assert any(segment["to"][1] < 10 or segment["to"][1] > 90 for segment in result["trace"])


def test_unknown_goal_does_not_trigger_blind_calibration():
    mask = np.ones((80, 80), np.int8)
    mask[:, 50:] = -1
    world = World(mask, (20, 20))
    result, _ = run(world, mask, (65, 20))
    assert result["status"] == "no_path"
    assert world.count == 0


def test_survey_budget_exhaustion_is_not_reported_as_no_path():
    mask = np.ones((80, 80), np.int8)
    mask[:, 45:] = -1
    world = World(mask, (20, 20))
    result, _ = run(world, mask, (65, 65),
                    refresh=lambda position, target: "survey_limit:pan_budget_exhausted")
    assert result["status"] == "survey_limit"
    assert result["survey_incomplete_reason"] == "pan_budget_exhausted"
    assert world.count == 0
    assert not world.held


def test_last_allowed_move_can_arrive_without_extra_input():
    mask = np.ones((120, 140), np.uint8)
    world = World(mask, (20, 30))
    result, _ = run(world, mask, (90, 50), max_moves=5)
    assert result["status"] == "arrived"
    assert world.count == result["moves"] == 5
    assert np.linalg.norm(world.position - [90, 50]) <= 4
    assert not world.held


def test_held_driver_keeps_same_key_and_releases_on_cancellation(monkeypatch):
    auto = Mock()
    auto.press_key_down.return_value = None
    import itertools
    clock = itertools.count(0, .01)
    monkeypatch.setattr("utils.navigation.time.monotonic", lambda: next(clock))
    monkeypatch.setattr("utils.navigation.time.sleep", lambda _: None)
    checkpoint = Mock()
    driver = HeldMovement(auto, checkpoint)
    driver.move("w", .1, hold=True)
    driver.move("w", .1, hold=True)
    assert auto.press_key_down.call_count == 1
    checkpoint.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        driver.move("d", .1)
    assert not driver.held
    auto.input_handler.press_key_up.assert_called_with("w", pause=False)


def test_pause_releases_foreground_key_and_resume_presses_it_again(tmp_path):
    from utils.pause import PauseController

    pause = PauseController()
    pause.start(str(tmp_path / "pause.json"))
    auto = Mock()
    auto.press_key_down.return_value = None
    driver = HeldMovement(auto, pause.checkpoint)
    try:
        driver.move("w", .01, hold=True)
        pause.request_pause()
        assert not driver.held
        auto.input_handler.press_key_up.assert_called_with("w", pause=False)
        pause.request_resume()
        driver.move("w", .01)
        assert auto.press_key_down.call_count == 2
        assert not driver.held
    finally:
        driver.stop()
        pause.stop()


def test_slow_observation_cannot_hold_input_without_time_limit():
    import threading

    released = threading.Event()
    auto = Mock()
    auto.press_key_down.return_value = None
    auto.input_handler.press_key_up.side_effect = lambda _, **kwargs: released.set()
    driver = HeldMovement(auto, lambda: None)
    try:
        driver.move("w", .01, hold=True)
        assert released.wait(.5)
        assert not driver.held
    finally:
        driver.stop()


def test_pause_release_is_not_blocked_by_wrapped_key_down():
    import threading

    auto = Mock()
    driver = HeldMovement(auto, lambda: None)
    released = threading.Event()
    workers = []

    def wrapped_down(key, pause=True):
        # 模拟pause_guard等待期间，另一线程完成暂停请求的release_all。
        def pause_release():
            driver.release_all()
            released.set()
        worker = threading.Thread(target=pause_release, daemon=True)
        workers.append(worker)
        worker.start()
        assert released.wait(.5), "方向键包装器等待时不能锁住暂停释放路径"
        return True

    auto.press_key_down.side_effect = wrapped_down
    try:
        driver.move("w", .01)
        assert not driver.held
    finally:
        driver.stop()
        for worker in workers:
            worker.join(.5)


class RelocalizedWorld(World):
    """同一碰撞环境的独立地图观测与会偶发错配的小地图观测。"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.aliases = {}
        self.reverse_frames = set()
        self.mini_reads = []
        self.map_reads = []
        self.history = []
        self.last_motion = 0.
        self.extra_motion = {}
        self.fail_map_after = None

    def observe(self):
        self.mini_reads.append(self.count)
        result = super().observe()
        result["motion_seconds"] = self.last_motion
        if self.count in self.aliases:
            result["player"]["reference"] = (self.position + self.aliases[self.count]).tolist()
            result["camera_heading"] = self.angle + np.pi
        if self.count in self.reverse_frames:
            source = self.history[-2] if len(self.history) > 1 else self.position
            result["player"]["reference"] = (source * 2 - self.position).tolist()
            result["camera_heading"] = self.angle + np.pi
        return result

    def relocalize(self):
        assert not self.held, "大地图复核必须先停键"
        self.map_reads.append(self.count)
        if self.fail_map_after is not None and self.count >= self.fail_map_after:
            return {"status": "not_localized", "reason": "map_lost"}
        result = super().observe()
        # 真实大地图只能提供位置；不假定它能读出相机朝向。
        result.update(mode="map", camera_heading=None, motion_seconds=self.last_motion)
        return result

    def move(self, keys, seconds, hold=False):
        self.last_motion = seconds + self.extra_motion.get(self.count + 1, 0.)
        super().move(keys, self.last_motion, hold)
        self.history.append(self.position.copy())


def test_unknown_speed_bootstraps_from_independent_map_not_aliased_minimap(monkeypatch):
    from utils.navigation import MotionModel

    mask = np.ones((130, 180), np.uint8)
    world = RelocalizedWorld(mask, (25, 35), angle=.43)
    world.aliases = {0: [60, 0], 1: [-60, 0], 2: [0, 60]}
    speeds = []
    update = MotionModel.update

    def record_update(self, keys, displacement, seconds):
        if seconds > 0 and np.linalg.norm(displacement) >= 1.5:
            speeds.append(float(np.linalg.norm(displacement) / seconds))
        return update(self, keys, displacement, seconds)

    monkeypatch.setattr(MotionModel, "update", record_update)
    result, _ = run(world, mask, (145, 95), relocalize=world.relocalize)
    assert result["status"] == "arrived"
    assert world.map_reads[:3] == [0, 1, 2]
    assert not set(world.mini_reads) & {0, 1, 2}
    assert all(entry["relocalized"] for entry in result["trace"][:2])
    assert max(speeds) <= 45.00001
    assert np.linalg.norm(world.position - [145, 95]) <= 4
    assert not world.held


def test_aliased_minimap_positions_are_rechecked_without_fake_speed_or_walls(monkeypatch):
    from utils.navigation import MotionModel

    mask = np.ones((160, 200), np.uint8)
    mask[20:125, 80:88] = 0
    world = RelocalizedWorld(mask, (25, 75))
    world.aliases = {3: [60, 0], 5: [-60, 0], 7: [0, 60]}
    speeds = []
    update = MotionModel.update

    def record_update(self, keys, displacement, seconds):
        if seconds > 0 and np.linalg.norm(displacement) >= 1.5:
            speeds.append(float(np.linalg.norm(displacement) / seconds))
        return update(self, keys, displacement, seconds)

    monkeypatch.setattr(MotionModel, "update", record_update)
    result, navmap = run(world, mask, (165, 75), relocalize=world.relocalize)
    assert result["status"] == "arrived"
    assert result["rejected_observations"] == 3
    assert result["relocalizations"] >= 6
    assert max(speeds) <= 45.00001
    assert result["blocked_segments"] == 0
    assert not navmap.failed_segments
    assert len(result["trace"]) == len(world.history)
    assert all(np.allclose(entry["to"], actual) for entry, actual in zip(result["trace"], world.history))
    assert np.linalg.norm(world.position - [165, 75]) <= 4
    assert not world.held


def test_direction_contradiction_with_plausible_distance_does_not_rotate_model_from_bad_frame():
    mask = np.ones((130, 180), np.uint8)
    world = RelocalizedWorld(mask, (25, 35))
    world.reverse_frames = {3}
    result, navmap = run(world, mask, (145, 95), relocalize=world.relocalize)
    assert result["status"] == "arrived"
    rejected = [entry for entry in result["trace"] if "rejected_observation" in entry]
    assert len(rejected) == 1
    assert rejected[0]["rejected_observation"]["reason"] == "motion_direction"
    assert np.allclose(rejected[0]["to"], world.history[2])
    assert not navmap.failed_segments


def test_consistency_uses_actual_motion_seconds_not_nominal_pulse_duration():
    mask = np.ones((260, 300), np.uint8)
    world = RelocalizedWorld(mask, (25, 35))
    world.extra_motion = {3: 1.2}
    result, _ = run(world, mask, (240, 185), relocalize=world.relocalize)
    assert result["status"] == "arrived"
    assert result["rejected_observations"] == 0
    third = result["trace"][2]
    assert third["motion_seconds"] == pytest.approx(third["seconds"] + 1.2)
    assert np.linalg.norm(np.asarray(third["to"]) - third["from"]) > 45 * third["seconds"] * 1.8 + 6
    assert np.linalg.norm(world.position - [240, 185]) <= 4


@pytest.mark.parametrize("report_heading", [True, False])
def test_reliable_position_can_relearn_changed_camera_and_speed(report_heading):
    mask = np.ones((180, 220), np.uint8)
    world = RelocalizedWorld(mask, (25, 75))
    world.speed_changes = {6: 12}
    world.camera_changes = {11: .83}
    original = world.observe
    if not report_heading:
        def without_heading():
            result = original()
            result["camera_heading"] = None
            return result
        world.observe = without_heading
    result, navmap = run(world, mask, (185, 90), relocalize=world.relocalize)
    assert result["status"] == "arrived"
    assert result["blocked_segments"] == 0
    assert not navmap.failed_segments
    assert np.linalg.norm(world.position - [185, 90]) <= 4


def test_short_pulse_cannot_learn_a_sixty_pixel_minimap_alias():
    mask = np.ones((110, 140), np.uint8)
    world = RelocalizedWorld(mask, (25, 35), speed=120)
    world.aliases = {3: [60, 0]}
    result, navmap = run(world, mask, (55, 59), relocalize=world.relocalize)
    assert result["status"] == "arrived"
    assert result["rejected_observations"] == 1
    pulse = result["trace"][-1]
    assert pulse["seconds"] == pytest.approx(.04)
    assert np.allclose(pulse["to"], [53.8, 59])
    assert pulse["relocalized"]
    assert pulse["rejected_observation"]["reason"] == "motion_distance"
    assert not navmap.failed_segments


def test_failed_map_recheck_preserves_sent_input_and_unconfirmed_endpoint():
    mask = np.ones((130, 180), np.uint8)
    world = RelocalizedWorld(mask, (25, 35))
    world.aliases = {3: [60, 0]}
    world.fail_map_after = 3
    evidence = []
    with pytest.raises(RuntimeError, match="map_lost"):
        run(world, mask, (145, 95), relocalize=world.relocalize, on_progress=evidence.append)
    result = evidence[-1]
    assert result["status"] == "interrupted"
    assert result["rejected_observations"] == 1
    assert result["trace"][-1]["input_status"] == "sent"
    assert result["trace"][-1]["to"] is None
    assert not result["position_confirmed"]
    assert np.allclose(result["position"], world.history[1])
    assert not world.held


def test_collinear_wall_sliding_probes_actual_reverse_keys_and_escapes():
    class SlidingContactWorld(RelocalizedWorld):
        """斜向边缘带滑动碰撞，两个投影后的控制轴均向同一切向蹭行。"""
        def __init__(self):
            yy, xx = np.indices((180, 180))
            self.normal = np.array([np.cos(-.35), np.sin(-.35)])
            self.limit = float(self.normal @ [90, 90] + .1)
            mask = np.uint8(xx * self.normal[0] + yy * self.normal[1] <= self.limit)
            super().__init__(mask, (90, 90))
            self.collisions = 0

        def move(self, keys, seconds, hold=False):
            self.count += 1
            self.last_motion = seconds
            # 地图投影不要求W/D正交；碰撞始终依据同一条实体边界，不按按键返回伪造位移。
            basis = {"w": np.array([1., 0.]), "d": np.array([.5, np.sqrt(.75)]),
                     "s": np.array([-1., 0.]), "a": np.array([-.5, -np.sqrt(.75)])}
            vector = sum(basis[key] for key in keys)
            vector /= np.linalg.norm(vector)
            steps = max(2, int(self.speed * seconds * 4))
            delta = vector * self.speed * seconds / steps
            for _ in range(steps):
                candidate = self.position + delta
                penetration = float(self.normal @ candidate - self.limit)
                if penetration > 0:
                    self.collisions += 1
                    candidate -= self.normal * penetration
                if np.any(candidate < 0) or np.any(candidate >= 179):
                    break
                self.position[:] = candidate
            self.held = hold
            self.history.append(self.position.copy())

    world = SlidingContactWorld()
    # 游戏地图没画出低矮设施边缘，实际物理碰撞仍存在。
    known = np.ones(world.mask.shape, np.uint8)
    result, _ = run(world, known, (35, 70), relocalize=world.relocalize, max_moves=100)
    assert world.collisions > 0
    assert result["status"] == "arrived"
    assert [entry["keys"] for entry in result["trace"][:5]] == list("wwdsa")
    assert all(entry["calibration"] for entry in result["trace"][:5])
    w_slide = world.history[0] - [90, 90]
    d_slide = world.history[2] - world.history[1]
    assert w_slide @ d_slide / (np.linalg.norm(w_slide) * np.linalg.norm(d_slide)) > .98
    assert np.linalg.norm(world.history[3] - world.history[2]) > np.linalg.norm(w_slide) * 2
    assert all(world.normal @ position <= world.limit + 1e-8 for position in world.history)
    assert np.linalg.norm(world.position - [35, 70]) <= 4
    assert result["blocked_segments"] == 0
    assert not world.held


@pytest.fixture
def motion_clock(monkeypatch):
    class Clock:
        def __init__(self):
            self.now = 0.
            self.position = 0.
            self.held = set()
            self.timers = []

        def advance(self, seconds):
            end = self.now + seconds
            while True:
                due = [timer for timer in self.timers if timer.active and timer.deadline <= end + 1e-12]
                if not due:
                    break
                timer = min(due, key=lambda item: item.deadline)
                self.position += max(0., timer.deadline - self.now) * 100 * bool(self.held)
                self.now = timer.deadline
                timer.active = False
                timer.function(*timer.args)
            self.position += max(0., end - self.now) * 100 * bool(self.held)
            self.now = end

    clock = Clock()

    class Timer:
        def __init__(self, interval, function, args=()):
            self.interval, self.function, self.args = interval, function, args
            self.active = False

        def start(self):
            self.deadline = clock.now + self.interval
            self.active = True
            clock.timers.append(self)

        def cancel(self):
            self.active = False

    auto = Mock()
    auto.press_key_down.side_effect = lambda key, **kwargs: clock.held.add(key)
    auto.input_handler.press_key_up.side_effect = lambda key, **kwargs: clock.held.discard(key)
    monkeypatch.setattr("utils.navigation.time.monotonic", lambda: clock.now)
    monkeypatch.setattr("utils.navigation.time.sleep", clock.advance)
    monkeypatch.setattr("utils.navigation.threading.Timer", Timer)
    driver = HeldMovement(auto, lambda: None)
    yield clock, driver
    driver.stop()


@pytest.mark.parametrize("mode,actual_seconds", [
    ("continuous", .24), ("expired_without_recapture", .2 + NAVIGATION_HOLD_LEASE), ("stopped_and_recaptured", .20)])
def test_cumulative_motion_matches_frame_displacement_with_continuous_tail_and_idle(
        motion_clock, mode, actual_seconds):
    clock, driver = motion_clock
    driver.move("w", .2, hold=True)
    previous_time, previous_position = clock.now, clock.position
    previous = driver.motion_snapshot(previous_time)
    if mode == "continuous":
        clock.advance(.04)
    elif mode == "expired_without_recapture":
        clock.advance(NAVIGATION_HOLD_LEASE + .04)
        assert not clock.held
    else:
        clock.advance(.10)
        driver.stop()
        previous_time, previous_position = clock.now, clock.position
        previous = driver.motion_snapshot(previous_time)
        assert not previous["motion_active"]
        clock.advance(.10)
    driver.move("w", .2, hold=True)
    current = driver.motion_snapshot(clock.now)
    difference = current["motion_total"] - previous["motion_total"]
    assert difference == pytest.approx(actual_seconds)
    assert (clock.position - previous_position) / difference == pytest.approx(100)
    # 延迟查询原截图时刻也不能把定时器后来多走的尾段算进原图。
    assert driver.motion_total(previous_time) == pytest.approx(previous["motion_total"])
    assert current["motion_active"] and current["motion_keys"] == "w"


@pytest.mark.parametrize("observation_seconds", [.11, .172])
def test_two_observations_keep_key_held_then_lease_expires(motion_clock, observation_seconds):
    clock, driver = motion_clock
    driver.move("w", .2, hold=True)
    clock.advance(observation_seconds)
    first = driver.motion_snapshot(clock.now)
    first_position = clock.position
    driver.move("w", .2, hold=True)
    clock.advance(observation_seconds)
    second = driver.motion_snapshot(clock.now)
    assert first["motion_active"] and second["motion_active"]
    measured_span = .2 + observation_seconds
    assert second["motion_total"] - first["motion_total"] == pytest.approx(measured_span)
    assert (clock.position - first_position) / measured_span == pytest.approx(100)
    assert driver.auto.press_key_down.call_count == 1
    driver.auto.input_handler.press_key_up.assert_not_called()
    clock.advance(NAVIGATION_HOLD_LEASE - observation_seconds + .01)
    assert not driver.held and not clock.held
    assert driver.motion_total(clock.now) == pytest.approx(.4 + observation_seconds + NAVIGATION_HOLD_LEASE)
    assert not driver.motion_snapshot(clock.now)["motion_active"]


@pytest.mark.parametrize("observation_seconds,elapsed_ms,expected", [
    (.172, 400, True), (.19, 5, False), (None, 110, True)])
def test_long_straight_hold_uses_total_observation_budget(observation_seconds, elapsed_ms, expected):
    mask = np.ones((120, 300), np.uint8)
    world = World(mask, (20, 50))
    observe, move = world.observe, world.move
    holds = []

    def timed_observe():
        result = dict(observe(), elapsed_ms=elapsed_ms)
        if observation_seconds is not None:
            result["observation_seconds"] = observation_seconds
        return result

    def record_move(keys, seconds, hold=False):
        holds.append(hold)
        return move(keys, seconds, hold)

    world.observe, world.move = timed_observe, record_move
    result, _ = run(world, mask, (260, 50))
    assert result["status"] == "arrived"
    assert any(holds) is expected


def test_cumulative_motion_does_not_count_pause_idle(motion_clock):
    clock, driver = motion_clock
    driver.move("w", .2, hold=True)
    clock.advance(.04)
    driver.release_all()
    released = driver.motion_snapshot(clock.now)
    assert released["motion_total"] == pytest.approx(.24)
    assert not released["motion_active"]
    clock.advance(5)
    assert driver.motion_total(clock.now) == pytest.approx(.24)
    driver.move("w", .1)
    assert driver.motion_total(clock.now) == pytest.approx(.34)


def test_local_navigation_chord_has_no_implicit_key_pause(motion_clock, monkeypatch):
    from module.automation import local_input

    clock, driver = motion_clock
    gui = Mock()

    def down(key, _pause=True):
        clock.held.add(key)
        if _pause:
            clock.advance(.1)

    def up(key, _pause=True):
        clock.held.discard(key)
        if _pause:
            clock.advance(.1)

    gui.keyDown.side_effect, gui.keyUp.side_effect = down, up
    monkeypatch.setattr(local_input, "pyautogui", gui)
    handler = local_input.LocalInput(Mock())
    driver.auto.input_handler = handler
    driver.auto.press_key_down = handler.press_key_down
    driver.move("wd", .123)
    assert clock.now == pytest.approx(.123)
    assert clock.position == pytest.approx(12.3)
    assert driver.motion_total(clock.now) == pytest.approx(.123)
    assert all(call.kwargs == {"_pause": False} for call in gui.keyDown.call_args_list + gui.keyUp.call_args_list)
    assert not clock.held and not driver.held


@pytest.mark.parametrize("keys,expected", [("w", .2), ("wd", .28)])
def test_key_preparation_wait_is_not_counted_as_held_motion(motion_clock, keys, expected):
    clock, driver = motion_clock

    def prepare_down(key, **kwargs):
        clock.advance(.08)  # 模拟后台窗口激活，消息尚未发出。
        snapshot = driver.motion_snapshot(clock.now)
        assert set(snapshot["motion_keys"]) == clock.held
        assert snapshot["motion_active"] == bool(clock.held)
        clock.held.add(key)

    driver.auto.press_key_down.side_effect = prepare_down
    driver.move(keys, .2)
    assert clock.position / 100 == pytest.approx(expected)
    assert driver.motion_total(clock.now) == pytest.approx(expected)
    assert driver.last_motion_seconds == pytest.approx(expected)
    assert not clock.held and not driver.held


def test_pending_key_release_and_resume_does_not_count_wait(motion_clock):
    clock, driver = motion_clock

    def resume_down(key, **kwargs):
        driver.release_all()
        clock.advance(5)
        assert driver.motion_total(clock.now) == 0
        clock.held.add(key)

    driver.auto.press_key_down.side_effect = resume_down
    driver.move("w", .2)
    assert driver.motion_total(clock.now) == pytest.approx(.2)
    assert driver.last_motion_seconds == pytest.approx(.2)
    assert clock.position == pytest.approx(20)
    assert not clock.held and not driver.held


def test_key_down_partial_failure_still_releases_pending_key(motion_clock):
    clock, driver = motion_clock

    def failed_down(key, **kwargs):
        clock.advance(.08)
        clock.held.add(key)
        raise RuntimeError("发键后失败")

    driver.auto.press_key_down.side_effect = failed_down
    with pytest.raises(RuntimeError, match="发键后失败"):
        driver.move("w", .2)
    driver.auto.input_handler.press_key_up.assert_called_with("w", pause=False)
    assert not clock.held and not driver.held
    assert not driver.motion_snapshot(clock.now)["motion_active"]


def test_serial_key_release_counts_remaining_key_but_not_idle_cleanup(motion_clock):
    clock, driver = motion_clock

    def release(key, pause=True):
        assert not pause
        clock.held.discard(key)
        clock.advance(.03)  # 后端返回前另一键仍可能按住；最后一键后则是纯空闲。

    driver.auto.input_handler.press_key_up.side_effect = release
    driver.move("wd", .2)
    assert clock.now == pytest.approx(.26)
    assert clock.position == pytest.approx(23.)
    assert driver.motion_total(clock.now) == pytest.approx(.23)
    assert driver.last_motion_seconds == pytest.approx(.23)
    tail = driver.motion_snapshot(.215)
    assert tail["motion_active"] and len(tail["motion_keys"]) == 1
    assert not driver.motion_snapshot(clock.now)["motion_active"]


def test_motion_snapshot_preserves_previous_keys_after_switch(motion_clock):
    clock, driver = motion_clock
    driver.move("w", .2, hold=True)
    source_at = clock.now
    source = driver.motion_snapshot(source_at)
    clock.advance(.04)
    driver.move("d", .2, hold=True)
    current = driver.motion_snapshot(clock.now)
    assert source["motion_active"] and source["motion_keys"] == "w"
    assert current["motion_active"] and current["motion_keys"] == "d"
    assert current["motion_total"] - source["motion_total"] == pytest.approx(.24)
    assert driver.motion_snapshot(source_at) == source


def test_controller_uses_cumulative_time_and_does_not_learn_old_tail_as_new_direction(monkeypatch):
    from utils.navigation import MotionModel

    class ContinuousWorld(RelocalizedWorld):
        def __init__(self):
            super().__init__(np.ones((230, 320), np.uint8), (25, 35))
            self.total = 0.
            self.last_keys = ""

        def stamp(self, result):
            result.update(motion_total=self.total, motion_active=self.held,
                          motion_keys="".join(sorted(self.last_keys)) if self.held else "")
            return result

        def observe(self):
            return self.stamp(super().observe())

        def relocalize(self):
            return self.stamp(super().relocalize())

        def move(self, keys, seconds, hold=False):
            # 截图后的40ms推理期间，上一方向仍真的在有碰撞的World里移动。
            if self.held:
                World.move(self, self.last_keys, .04, True)
                self.count -= 1
                self.total += .04
            World.move(self, keys, seconds, hold)
            self.last_keys, self.last_motion = keys, seconds
            self.total += seconds
            self.history.append(self.position.copy())

    world = ContinuousWorld()
    updates = []
    update = MotionModel.update

    def record_update(self, keys, displacement, seconds):
        if seconds > 0 and np.linalg.norm(displacement) >= 1.5:
            updates.append((world.count, float(np.linalg.norm(displacement) / seconds)))
        return update(self, keys, displacement, seconds)

    monkeypatch.setattr(MotionModel, "update", record_update)
    result, navmap = run(world, world.mask, (240, 160), relocalize=world.relocalize)
    assert result["status"] == "arrived"
    assert any(entry["motion_seconds"] > entry["seconds"] + .035 for entry in result["trace"])
    mixed_actions = {index for index, entry in enumerate(result["trace"], 1) if entry["mixed_motion"]}
    assert mixed_actions
    assert not mixed_actions & {count for count, _ in updates}
    assert max(speed for _, speed in updates) <= 45.00001
    assert result["rejected_observations"] == 0
    assert not navmap.failed_segments
    assert np.linalg.norm(world.position - [240, 160]) <= 4


def test_initial_map_expansion_publishes_before_refresh_starts():
    known = np.ones((80, 100), np.int8)
    known[:, 50:] = -1
    world = World(np.ones(known.shape, np.uint8), (25, 35))
    navigation_map = NavigationMap.from_mask(known, cell_size=2, clearance=1)
    progress = []

    def refresh(position, target):
        assert progress[-1] == (0, 1, "running")
        return False

    result = navigate([80, 35], navigation_map, world.observe, world.move, lambda: None,
                      stop=world.stop, refresh=refresh,
                      on_progress=lambda evidence: progress.append(
                          (evidence["moves"], evidence["replans"], evidence["status"])))
    assert result["status"] == "no_path"
    assert world.count == 0


@pytest.mark.parametrize("opening_y,expected", [(80, "arrived"), (float("inf"), "control_unresolved")])
def test_weak_reverse_sample_does_not_complete_axes_or_skip_actual_escape_key(opening_y, expected):
    class NarrowEdgeWorld(RelocalizedWorld):
        """大设施与边界形成窄缝；上下可走，左右受真实碰撞限制，转身改变箭头质心。"""
        def __init__(self):
            super().__init__(np.ones((180, 180), np.uint8), (70.5, 70), speed=58)
            self.last_keys = ""
            # 所有朝向偏移半径<2px；不按请求返回目标坐标，偏移只表示定位器读到的箭头质心。
            self.centroids = {"": [-1, -.44], "w": [-1.18, -1.33], "d": [-.2, -1.32],
                              "s": [1.72, -.77], "a": [-.2, 1.32]}
            self.collisions = 0

        def marker(self, result):
            key = self.last_keys if len(self.last_keys) == 1 else ""
            result["player"]["reference"] = (self.position + self.centroids[key]).tolist()
            return result

        def observe(self):
            return self.marker(super().observe())

        def relocalize(self):
            return self.marker(super().relocalize())

        def move(self, keys, seconds, hold=False):
            self.count += 1
            self.last_keys, self.last_motion = keys, seconds
            basis = {"w": np.array([1., 0.]), "d": np.array([0., -1.]),
                     "s": np.array([-1., 0.]), "a": np.array([0., 1.])}
            vector = sum(basis[key] for key in keys)
            vector /= np.linalg.norm(vector)
            steps = max(2, int(self.speed * seconds * 5))
            delta = vector * self.speed * seconds / steps
            for _ in range(steps):
                candidate = self.position + delta
                if candidate[1] < opening_y:
                    clipped = np.clip(candidate[0], 70.4, 70.6)
                    self.collisions += int(abs(clipped - candidate[0]) > 1e-9)
                    candidate[0] = clipped
                if np.any(candidate < 0) or np.any(candidate >= 179):
                    break
                self.position[:] = candidate
            self.held = hold
            self.history.append(self.position.copy())

    world = NarrowEdgeWorld()
    result, _ = run(world, world.mask, (110, 112), relocalize=world.relocalize, max_moves=80)
    assert result["status"] == expected
    assert [entry["keys"] for entry in result["trace"][:6]] == list("wwdssa")
    assert [entry["calibration_accepted"] for entry in result["trace"][:6]] == [False, False, True, False, False, True]
    d, s = result["trace"][2:4]
    assert np.allclose(np.array(d["to"]) - d["from"], [.98, -11.59], atol=.01)
    assert np.allclose(np.array(s["to"]) - s["from"], [1.72, .55], atol=.01)
    assert world.collisions > 0
    assert all(position[1] >= opening_y or 70.4 - 1e-8 <= position[0] <= 70.6 + 1e-8
               for position in world.history)
    if expected == "arrived":
        assert world.position[1] >= opening_y
        assert np.linalg.norm(world.position - [110, 112]) <= 5
    else:
        assert result["moves"] < 20
    assert not world.held


def test_slow_free_axes_extend_only_the_weak_short_probe_once():
    mask = np.ones((90, 100), np.uint8)
    world = RelocalizedWorld(mask, (15, 15), speed=12)
    result, _ = run(world, mask, (60, 50), relocalize=world.relocalize)
    assert result["status"] == "arrived"
    calibration = [entry for entry in result["trace"] if entry["calibration"]]
    assert [entry["keys"] for entry in calibration] == list("wwdd")
    assert [entry["seconds"] for entry in calibration] == [.2, .25, .2, .25]
    assert np.linalg.norm(world.position - [60, 50]) <= 4


def test_small_displacement_does_not_overwrite_a_reliable_speed():
    from utils.navigation import MotionModel

    model = MotionModel()
    assert model.update("d", [0, 11.6], .312)
    reliable = model.velocity["d"].copy()
    assert not model.update("a", [1.72, .55], .312)
    assert np.array_equal(model.velocity["d"], reliable)
    assert np.array_equal(model.velocity["a"], -reliable)


def facility_slot_world():
    """地图未画出的大设施留下封顶窄入口；所有位移仍由逐轴实体碰撞产生。"""
    actual = np.ones((180, 210), np.uint8)
    actual[20:60, 10:160] = 0
    actual[40:60, 70:71] = 1
    return SlidingWorld(actual, (80, 75), angle=2.57)


def test_single_measured_escape_leaves_facility_slot_reacquires_axis_and_remains_bounded():
    world = facility_slot_world()
    result, _ = run(world, np.ones_like(world.mask), (100, 10),
                    relocalize=world.observe, max_moves=180)
    escapes = [(index, entry) for index, entry in enumerate(result["trace"])
               if entry.get("calibration_escape")]
    assert len(escapes) == result["calibration_escapes"] == 1
    index, escape = escapes[0]
    assert escape["keys"] == "a" and escape["seconds"] == .25 and escape["relocalized"]
    before = result["trace"][index - 1]
    assert before["keys"] == "a" and before["calibration_accepted"]
    retreat = np.array(escape["to"]) - escape["from"]
    assert np.linalg.norm(retreat) >= 4
    second_axis = result["trace"][index + 2]
    movement = np.array(second_axis["to"]) - second_axis["from"]
    assert second_axis["keys"] == "w" and second_axis["calibration_accepted"]
    cross = retreat[0] * movement[1] - retreat[1] * movement[0]
    assert abs(cross) / (np.linalg.norm(retreat) * np.linalg.norm(movement)) >= .4
    assert second_axis["to"][1] >= 60 and second_axis["to"][0] < 69.5  # 真正退到槽口外。
    assert not result["trace"][index + 3]["calibration"]  # 补轴后才恢复正常转向。
    # 后来又进入窄槽，四键均测得槽向；不能靠来回漂移无限重试或伪称到达。
    assert result["status"] == "control_unresolved" and result["moves"] < 35
    assert not world.held


@pytest.mark.parametrize("fault", ["input", "localization"])
def test_escape_pending_trace_survives_rejected_input_or_failed_independent_position(fault):
    world = facility_slot_world()
    original_move, original_observe = world.move, world.observe
    latest = {}

    def progress(result):
        latest.clear()
        latest.update(result)

    def move(keys, seconds, hold=False):
        if fault == "input" and latest["trace"][-1].get("calibration_escape"):
            assert latest["trace"][-1]["input_status"] == "pending"
            return False
        return original_move(keys, seconds, hold)

    def observe():
        if (fault == "localization" and latest.get("trace")
                and latest["trace"][-1].get("calibration_escape")
                and latest["trace"][-1]["input_status"] == "sent"):
            return {"status": "not_localized", "reason": "map_lost"}
        return original_observe()

    world.move = move
    with pytest.raises(RuntimeError, match="输入未完成" if fault == "input" else "map_lost"):
        run(world, np.ones_like(world.mask), (100, 10), relocalize=observe, on_progress=progress)
    entry = latest["trace"][-1]
    assert entry["calibration_escape"] and entry["to"] is None
    assert entry["input_status"] == ("unconfirmed" if fault == "input" else "sent")
    assert not latest["position_confirmed"] and not world.held


@pytest.mark.parametrize("old_heading,new_heading,escapes", [(0., .02, 1), (0., .3, 0), (None, .02, 0)])
def test_escape_uses_current_camera_evidence_with_the_existing_angle_tolerance(
        old_heading, new_heading, escapes):
    world = facility_slot_world()
    original = world.observe
    reads_at_thirteen = 0

    def observe():
        nonlocal reads_at_thirteen
        if world.count == 13:
            reads_at_thirteen += 1
        observation = original()
        observation["camera_heading"] = (new_heading if world.count > 13 or reads_at_thirteen >= 2
                                         else old_heading)
        return observation

    result, _ = run(world, np.ones_like(world.mask), (100, 10), relocalize=observe, max_moves=50)
    assert result["calibration_escapes"] == escapes
    assert result["status"] == "control_unresolved"
    assert not world.held


def test_last_allowed_escape_keeps_confirmed_endpoint_and_final_arrival_check():
    world = facility_slot_world()
    result, _ = run(world, np.ones_like(world.mask), (100, 10), relocalize=world.observe, max_moves=14)
    assert result["status"] == "move_limit" and result["moves"] == 14
    assert result["trace"][-1]["calibration_escape"]
    assert result["position_confirmed"] and np.allclose(result["position"], world.position)
    assert not world.held
