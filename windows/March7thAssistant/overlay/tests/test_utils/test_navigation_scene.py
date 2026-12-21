import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from utils.navigation_scene import (SceneMemory, _Appearance, _image, _look_changed, _pose, _return_view,
                                    _view_descent, _view_restored,
                                    explore_to_landmark, scene_directions)


GOAL = np.random.default_rng(7).integers(0, 255, (18, 24, 3), dtype=np.uint8)


class CorridorWorld:
    """固定镜头地面岔路，w 进入死路，a 为出口；图像纹理由真实位移平移。"""
    def __init__(self, *, wall_ahead=False, rotate_at_deadend=False):
        self.position = np.zeros(2)
        self.wall_ahead = wall_ahead
        self.rotate_at_deadend = rotate_at_deadend
        self.heading = 0
        self.actions = []
        self.texture = np.random.default_rng(19).integers(10, 95, (400, 700, 3), dtype=np.uint8)
        for x in range(10, 700, 15):
            cv2.line(self.texture, (x, 0), (x, 399), (130, 100, 70), 1)
        for y in range(5, 400, 12):
            cv2.line(self.texture, (0, y), (699, y), (100, 120, 85), 1)

    def observe(self):
        x, y = np.rint(self.position).astype(int)
        image = self.texture[100 + y:316 + y, 100 + x:484 + x].copy()
        image[91:] = (145, 130, 110)
        deadend = self.position[1] >= 9
        # 这些是实际可观察的地面与墙面，探索器不会收到人工方向信息。
        if deadend:
            image[100:184, 115:269] = (30, 30, 180)
            image[157:189, 45:149] = (30, 30, 180)
            image[157:189, 234:339] = (30, 30, 180)
        else:
            image[157:189, 234:339] = (30, 30, 180)
        if self.position[0] <= -9:
            image[20:38, 320:344] = GOAL
        return {"image": image, "camera_heading": self.heading}

    def move(self, key, seconds):
        self.actions.append(key)
        if self.position[1] >= 9:
            reverse = "d" if self.rotate_at_deadend else "s"
            if key == reverse:
                self.position[1] -= 48 * seconds
                if self.position[1] < 3:
                    self.heading = 0
            return
        if key == "w" and not self.wall_ahead:
            self.position[1] += 48 * seconds
            if self.rotate_at_deadend:
                self.heading = 90
        elif key == "a":
            self.position[0] -= 48 * seconds

    def within_interaction(self, frame):
        # 模拟环境提供独立的近距交互范围；不是用模板可见反向证明物理接近。
        return self.position[0] <= -9 and abs(self.position[1]) < 3


def run_world(world, **kwargs):
    kwargs.setdefault("verify_arrival", world.within_interaction)
    return explore_to_landmark(GOAL, world.observe, world.move, lambda: None,
                               scene_crop=(0, 0, 1, 1), max_moves=20,
                               threshold=.98, **kwargs)


def test_extracts_floor_exits_from_scene_and_rejects_wall():
    world = CorridorWorld()
    result = scene_directions(world.observe()["image"])
    assert set(result["directions"]) == {"w", "a"}
    world.position[1] = 12
    assert not scene_directions(world.observe()["image"])["directions"]


@pytest.mark.parametrize("name", ["tank-blocked-first.png", "tank-blocked-second.png", "tank-retreat.png"])
def test_real_tank_base_has_foot_level_side_candidate_without_forward_clearance(name):
    image = _image(Path(__file__).parent / "fixtures/navigation_look" / name)
    assert not scene_directions(image)["directions"]
    result = scene_directions(image, near_sides=True)
    assert result["directions"]["d"] >= .78
    assert "w" not in result["directions"]


def test_real_tank_side_passage_reveals_forward_floor_after_leaving_the_base():
    fixtures = Path(__file__).parent / "fixtures/navigation_look"
    before = scene_directions(_image(fixtures / "tank-before-side-step.png"), near_sides=True)
    passage = scene_directions(_image(fixtures / "tank-side-passage.png"), near_sides=True)
    crossway = scene_directions(_image(fixtures / "tank-south-crossway.png"), near_sides=True)
    assert "w" not in before["directions"] and set(before["directions"]) & {"a", "d"}
    assert before["directions"]["d"] >= .78
    assert passage["directions"]["w"] >= .78
    assert set(crossway["directions"]) & {"a", "d"}
    # 横道前方仍未满足原 W 覆盖率，不能因已绕开旧底座就宣称镜头前方可走。
    assert "w" not in crossway["directions"]


def test_near_sides_combines_only_existing_qualified_floor_colors():
    image = np.full((216, 384, 3), 30, np.uint8)
    image[91:] = (145, 130, 110)
    image[91:, 273:] = (60, 90, 130)
    assert "d" not in scene_directions(image)["directions"]
    assert scene_directions(image, near_sides=True)["directions"]["d"] >= .78
    assert scene_directions(np.full_like(image, 128), near_sides=True)["status"] == "uncertain_floor"


@pytest.mark.parametrize("left,right", [(.57, .64), (.75, .90)])
def test_near_side_remains_a_candidate_when_character_or_companion_occludes_one_observation(left, right):
    image = np.full((216, 384, 3), 30, np.uint8)
    image[91:] = (145, 130, 110)
    cv2.rectangle(image, (round(384 * left), round(216 * .88)),
                  (round(384 * right), round(216 * .98)), (35, 25, 125), -1)
    assert scene_directions(image, near_sides=True)["directions"]["d"] >= .78


@pytest.mark.parametrize("key,x", [("a", .14), ("d", .61)])
def test_real_foot_level_side_obstruction_is_not_filled_by_other_floor_colors(key, x):
    image = _image(Path(__file__).parent / "fixtures/navigation_look/tank-blocked-second.png")
    assert key in scene_directions(image, near_sides=True)["directions"]
    height, width = image.shape[:2]
    cv2.rectangle(image, (round(width * x), round(height * .86)),
                  (round(width * (x + .25)), height - 1), (35, 25, 125), -1)
    assert key not in scene_directions(image, near_sides=True)["directions"]


def test_backtracks_deadend_then_takes_untried_branch(tmp_path):
    world = CorridorWorld()
    result = run_world(world, camera_locked=True, memory_path=tmp_path)
    assert result["status"] == "arrived"
    assert result["arrival_verified"]
    assert world.actions == ["w", "s", "a"]
    assert result["backtracks"] == 1
    assert any(item["kind"] == "backtrack" for item in result["trace"])
    restored = SceneMemory(tmp_path)
    assert restored.goals
    assert len(restored.nodes) == 3


def test_failed_direction_is_not_retried_and_successful_path_is_reused(tmp_path):
    world = CorridorWorld(wall_ahead=True)
    result = run_world(world, camera_locked=True, memory_path=tmp_path)
    assert result["status"] == "arrived"
    assert result["blocked_moves"] == 1
    assert world.actions == ["w", "a"]
    second_world = CorridorWorld(wall_ahead=True)
    second = run_world(second_world, camera_locked=True, memory_path=tmp_path)
    assert second["status"] == "arrived"
    assert second_world.actions == ["a"]


def test_cached_edge_without_duration_uses_short_visual_servo_even_with_known_heading(tmp_path):
    first_world = CorridorWorld(wall_ahead=True)
    assert run_world(first_world, camera_locked=True, memory_path=tmp_path)["status"] == "arrived"
    path = tmp_path / "graph.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    for node in graph["nodes"]:
        for edge in node["edges"].values():
            edge.pop("seconds", None)
    path.write_text(json.dumps(graph), encoding="utf-8")
    second_world = CorridorWorld(wall_ahead=True)
    durations = []

    def move(key, seconds):
        durations.append(seconds)
        second_world.move(key, seconds)

    result = explore_to_landmark(
        GOAL, second_world.observe, move, lambda: None, scene_crop=(0, 0, 1, 1),
        max_moves=20, threshold=.98, camera_locked=True, memory_path=tmp_path,
        verify_arrival=second_world.within_interaction)
    assert result["status"] == "arrived" and second_world.within_interaction(None)
    assert len(durations) > 1 and max(durations) <= .08
    assert set(second_world.actions) == {"a"}


def test_incomplete_exploration_keeps_branch_history_for_next_run(tmp_path):
    first_world = CorridorWorld()
    first = explore_to_landmark(GOAL, first_world.observe, first_world.move, lambda: None,
                                scene_crop=(0, 0, 1, 1), max_moves=2,
                                camera_locked=True, memory_path=tmp_path)
    assert first["status"] == "limit"
    assert first_world.actions == ["w", "s"]
    memory = SceneMemory(tmp_path)
    assert any(node["dead_end"] for node in memory.nodes)
    second_world = CorridorWorld()
    second = run_world(second_world, camera_locked=True, memory_path=tmp_path)
    assert second["status"] == "arrived"
    assert second_world.actions == ["a"]


def test_changed_camera_uses_recorded_heading_for_retrace():
    world = CorridorWorld(rotate_at_deadend=True)
    result = run_world(world)
    assert result["status"] == "arrived"
    assert world.actions == ["w", "d", "a"]


def test_camera_locked_claim_does_not_ignore_observed_rotation():
    world = CorridorWorld(rotate_at_deadend=True)
    result = run_world(world, camera_locked=True)
    assert result["status"] == "camera_changed"
    assert world.actions == ["w"]


def test_missing_heading_does_not_record_failed_probe_as_a_backtrack():
    world = CorridorWorld()

    def observe_without_heading():
        return world.observe()["image"]

    result = explore_to_landmark(GOAL, observe_without_heading, world.move, lambda: None,
                                 scene_crop=(0, 0, 1, 1), max_moves=20, threshold=.98)
    assert result["status"] == "backtrack_unconfirmed"
    assert result["backtracks"] == 0
    assert not any(item["kind"] == "backtrack" for item in result["trace"])


class ReversibleCorridor(CorridorWorld):
    """每个位置都接受实际反向移动，不只在死路内接受 S。"""
    def __init__(self):
        super().__init__()
        self.durations = []

    def move(self, key, seconds):
        self.durations.append(seconds)
        if key == "s" and self.position[1] > 0:
            self.actions.append(key)
            self.position[1] -= 48 * seconds
        else:
            super().move(key, seconds)


def test_missing_heading_visually_returns_to_source_then_takes_other_branch(tmp_path):
    world = ReversibleCorridor()
    result = explore_to_landmark(
        GOAL, lambda: world.observe()["image"], world.move, lambda: None,
        scene_crop=(0, 0, 1, 1), max_moves=30, threshold=.98,
        verify_arrival=world.within_interaction, memory_path=tmp_path)
    assert result["status"] == "arrived"
    assert result["backtracks"] == 1
    assert world.within_interaction(None)
    assert world.actions[0] == "w" and world.actions[-1] == "a"
    assert all(key == "s" for key in world.actions[1:-1])
    assert max(world.durations[1:-1]) <= .08
    assert any(item.get("visual_servo") and item["kind"] == "backtrack" for item in result["trace"])
    # 未知方向下的复合探测不能被保存成一条伪造的 S 方向边。
    memory = SceneMemory(tmp_path)
    assert not memory.nodes[1]["edges"]
    second_world = ReversibleCorridor()
    second = explore_to_landmark(
        GOAL, lambda: second_world.observe()["image"], second_world.move, lambda: None,
        scene_crop=(0, 0, 1, 1), max_moves=30, threshold=.98,
        verify_arrival=second_world.within_interaction, memory_path=tmp_path)
    assert second["status"] == "arrived"
    assert second_world.within_interaction(None)
    assert set(second_world.actions) == {"a"}
    assert max(second_world.durations) <= .08


def test_nonimproving_visual_probe_must_be_undone_before_trying_another_direction(tmp_path):
    world = CorridorWorld()

    def wrong_reverse(key, seconds):
        if world.position[1] >= 9:
            world.actions.append(key)
            if key == "s":
                world.position[1] += 48 * seconds
        else:
            world.move(key, seconds)

    result = explore_to_landmark(
        GOAL, lambda: world.observe()["image"], wrong_reverse, lambda: None,
        scene_crop=(0, 0, 1, 1), max_moves=30, threshold=.98, memory_path=tmp_path)
    assert result["status"] == "backtrack_unconfirmed"
    assert result["backtracks"] == 0
    assert world.actions == ["w", "s", "w"]
    assert not SceneMemory(tmp_path).nodes[1]["edges"]


def projected_depth_planes():
    """两个有纹理的深度平面，用针孔投影生成镜头转动和位移的图像。"""
    rng = np.random.default_rng(91)
    background = rng.integers(0, 256, (216, 384, 3), dtype=np.uint8)
    panel = rng.integers(0, 256, (85, 115, 3), dtype=np.uint8)
    source = background.copy()
    source[25:110, 30:145] = panel
    near = np.zeros_like(source)
    near[25:110, 30:145] = panel
    mask = np.zeros(source.shape[:2], np.uint8)
    mask[25:110, 30:145] = 255
    intrinsic = np.array([[210, 0, 192], [0, 210, 108], [0, 0, 1.]])

    def observe(x, yaw):
        angle = np.deg2rad(yaw)
        rotation = np.array([[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0],
                             [np.sin(angle), 0, np.cos(angle)]])

        def project(image, depth, interpolation=cv2.INTER_LINEAR):
            homography = intrinsic @ rotation @ (
                np.eye(3) - np.outer([x, 0, 0], [0, 0, 1]) / depth) @ np.linalg.inv(intrinsic)
            return cv2.warpPerspective(image, homography, (384, 216), flags=interpolation)

        current = project(background, 10)
        near_view = project(near, 4)
        near_mask = project(mask, 4, cv2.INTER_NEAREST)
        current[near_mask != 0] = near_view[near_mask != 0]
        return current

    return source, observe


def test_depth_parallax_and_yaw_do_not_confirm_return_from_dominant_far_wall():
    # 远墙几乎对齐时，近景板仍有明显视差，旧 RANSAC 会丢弃近景匹配。
    source, observe = projected_depth_planes()
    reference = _Appearance(source)
    observed = _Appearance(observe(10 * np.tan(np.deg2rad(1.2)), -1.2))
    assert _pose(reference, observed)["distance"] < 2.5
    residual = _return_view(reference, observed)
    assert residual["distance"] > 4
    assert not _view_restored(reference, observed, residual)


def test_visual_descent_rejects_far_wall_improvement_which_worsens_near_panel():
    source, observe = projected_depth_planes()
    reference = _Appearance(source)
    previous = _return_view(reference, _Appearance(observe(.19, -2.73)))
    candidate = _return_view(reference, _Appearance(observe(.165, -.95)))
    assert candidate["distance"] < previous["distance"]
    assert not _view_descent(previous, candidate)


class LookWorld:
    """视野外目标的控制流程样本；鼠标响应未知，不用输入增量充当角度。"""
    def __init__(self, gain=.4, *, visible_goal=True, no_exit=False):
        self.gain = gain
        self.visible_goal = visible_goal
        self.no_exit = no_exit
        self.pan = 0
        self.position = np.zeros(2)
        self.actions = []
        self.texture = np.random.default_rng(417).integers(10, 100, (400, 5000, 3), dtype=np.uint8)

    def observe(self):
        y = round(self.position[1])
        start = 1000 + round(self.pan)
        image = self.texture[100 + y:316 + y, start:start + 384].copy()
        image[91:] = (145, 130, 110)
        if self.no_exit:
            image[100:184, 115:269] = (30, 30, 180)
            image[157:189, 45:149] = (30, 30, 180)
            image[157:189, 234:339] = (30, 30, 180)
        if self.visible_goal and abs(400 - self.pan) < 24:
            image[20:38, 180:204] = GOAL
        return image

    def look(self, delta):
        assert self.actions[-1][0] == "stop"
        before = self.position.copy()
        self.pan += delta * self.gain
        self.actions.append(("look", delta))
        assert np.array_equal(self.position, before)
        return True

    def stop(self):
        self.actions.append(("stop",))

    def move(self, key, seconds):
        self.actions.append(("move", key))
        self.position += np.asarray({"w": [0, 1], "s": [0, -1], "a": [-1, 0], "d": [1, 0]}[key]) * seconds * 48

    def arrived(self, frame):
        return self.position[1] >= 23 and abs(self.pan - 400) < 24


@pytest.mark.parametrize("gain,expected_looks", [(.4, 10), (.8, 5)])
def test_looks_for_target_outside_initial_view_then_walks_until_independent_arrival(tmp_path, gain, expected_looks):
    world = LookWorld(gain)
    result = explore_to_landmark(
        GOAL, world.observe, world.move, lambda: None, look=world.look, stop=world.stop,
        scene_crop=(0, 0, 1, 1), max_moves=8, threshold=.98,
        verify_arrival=world.arrived, memory_path=tmp_path)
    assert result["status"] == "arrived"
    assert result["looks"] == expected_looks
    assert result["moves"] == 2 and result["blocked_moves"] == 0
    assert world.arrived(None)
    first_move = next(i for i, action in enumerate(world.actions) if action[0] == "move")
    assert sum(action[0] == "look" for action in world.actions[:first_move]) == expected_looks
    looks = [item for item in result["trace"] if item["kind"] == "look"]
    memory = SceneMemory(tmp_path)
    assert all(not memory.nodes[item["from_view"]]["edges"] for item in looks)


@pytest.mark.parametrize("lose_target", [False, True])
def test_visible_side_entrance_is_faced_before_choosing_floor(lose_target):
    class SideEntrance(LookWorld):
        def observe(self):
            image = super().observe()
            x = round(320 - self.pan)
            if not lose_target or self.pan == 0:
                image[30:48, x:x + 24] = GOAL
            if self.pan < 100:
                # 侧面入口未对准时，前方墙体挡住W和D，只剩沿外墙的A。
                image[100:184, 115:269] = (30, 30, 180)
                image[157:189, 234:339] = (30, 30, 180)
            return image

    world = SideEntrance()
    result = explore_to_landmark(
        GOAL, world.observe, world.move, lambda: None, look=world.look, stop=world.stop,
        scene_crop=(0, 0, 1, 1), align_target=True, max_moves=4, threshold=.98,
        verify_arrival=lambda frame: world.position[1] >= 24)
    assert result["status"] == ("alignment_target_lost" if lose_target else "arrived")
    motions = [action for action in world.actions if action[0] == "move"]
    assert motions == ([] if lose_target else [("move", "w"), ("move", "w")])
    assert result["looks"] == (1 if lose_target else 3)
    assert all(row["kind"] != "advance" for row in result["trace"][:result["looks"]])


@pytest.mark.parametrize("changed", [False, True])
def test_real_lift_alignment_checks_target_progress_when_background_reports_no_change(changed):
    fixtures = Path(__file__).parent / "fixtures" / "navigation_look"
    before = _image(fixtures / "lift-align-before.png")
    after = _image(fixtures / "lift-align-after.png") if changed else before
    frames = iter([before, after])
    actions = []
    observations = []

    def observe():
        observations.append(True)
        return next(frames)

    def checkpoint():
        if len(actions) == 1 and len(observations) == 2 and changed:
            raise RuntimeError("next alignment reached")

    kwargs = dict(scene_crop=(0, 0, 1, 1), threshold=.86, align_target=True,
                  look=lambda delta: actions.append(delta), verify_arrival=lambda frame: False)
    if changed:
        # 首次镜头变化通过地标趋中确认，进入下一次对准；仍没有移动或到达。
        with pytest.raises(RuntimeError, match="next alignment reached"):
            explore_to_landmark(fixtures / "lift-align-goal.png", observe,
                                lambda *args: pytest.fail("对准前不得移动"), checkpoint, **kwargs)
    else:
        result = explore_to_landmark(fixtures / "lift-align-goal.png", observe,
                                     lambda *args: pytest.fail("镜头未变不得移动"), lambda: None, **kwargs)
        assert result["status"] == "look_no_change"
        assert result["moves"] == 0 and not result["arrival_verified"]


def test_exhausted_target_alignment_restores_without_repeating_the_same_look():
    class BlockedSideEntrance(LookWorld):
        def __init__(self):
            super().__init__(visible_goal=False, no_exit=True)

        def observe(self):
            image = super().observe()
            x = round(320 - self.pan)
            image[30:48, x:x + 24] = GOAL
            return image

    world = BlockedSideEntrance()
    result = explore_to_landmark(
        GOAL, world.observe, world.move, lambda: None, look=world.look, stop=world.stop,
        scene_crop=(0, 0, 1, 1), align_target=True, max_moves=4, threshold=.98,
        verify_arrival=lambda frame: False)
    assert result["status"] == "exhausted"
    assert result["moves"] == 0 and not result["arrival_verified"]
    assert world.pan == 0
    assert [action[1] for action in world.actions if action[0] == "look"] == [100] * 3 + [-100] * 3


@pytest.mark.parametrize("effect,status", [(False, "look_unconfirmed"), (True, "look_no_change")])
def test_failed_or_ineffective_look_stops_without_moving_or_spatial_edges(tmp_path, effect, status):
    world = LookWorld()
    result = explore_to_landmark(
        GOAL, world.observe, world.move, lambda: None, look=lambda delta: effect, stop=world.stop,
        scene_crop=(0, 0, 1, 1), threshold=.98, memory_path=tmp_path)
    assert result["status"] == status
    assert result["moves"] == result["blocked_moves"] == 0
    assert result["looks"] == 1
    assert not any(action[0] == "move" for action in world.actions)
    assert all(not node["edges"] for node in SceneMemory(tmp_path).nodes)
    assert world.actions[-1][0] == "stop"


def test_finite_unsuccessful_scan_restores_source_view_without_spatial_motion(tmp_path):
    world = LookWorld(visible_goal=False, no_exit=True)
    result = explore_to_landmark(
        GOAL, world.observe, world.move, lambda: None, look=world.look, stop=world.stop,
        scene_crop=(0, 0, 1, 1), threshold=.98, memory_path=tmp_path)
    assert result["status"] == "exhausted"
    assert result["looks"] == 64 and result["moves"] == result["blocked_moves"] == 0
    assert world.pan == 0
    assert all(not node["edges"] for node in SceneMemory(tmp_path).nodes)


def test_unverified_camera_restore_stops_without_clearing_history_or_walking(tmp_path):
    world = LookWorld(visible_goal=False, no_exit=True)
    source = world.observe().copy()

    def look(delta):
        if delta < 0:
            return True
        return world.look(delta)

    result = explore_to_landmark(
        GOAL, world.observe, world.move, lambda: None, look=look, stop=world.stop,
        scene_crop=(0, 0, 1, 1), threshold=.98, memory_path=tmp_path)
    assert result["status"] == "look_restore_unconfirmed"
    assert result["looks"] == 33 and result["moves"] == 0
    assert all(not node["edges"] for node in SceneMemory(tmp_path).nodes)
    assert np.array_equal(_image(tmp_path / "look-restore-expected.png"), source)
    assert np.array_equal(_image(tmp_path / "look-restore-current.png"), world.observe())
    diagnostic = json.loads((tmp_path / "look-restore-check.json").read_text(encoding="utf-8"))
    assert diagnostic["stage"] == "look_no_change"


def test_real_tv_scan_uses_background_when_character_matches_split_the_votes():
    fixtures = Path(__file__).parent / "fixtures" / "navigation_look"
    before = _Appearance(_image(fixtures / "tv-scan-before.png"))
    after = _Appearance(_image(fixtures / "tv-scan-after.png"))
    # 原人物位移/回退门槛保留：这一对仍不能用于空间定位或回退确认。
    assert _pose(before, after) is None
    assert _return_view(before, after) is None
    assert _look_changed(before, after) is True
    assert _look_changed(before, before) is False


def test_real_scene_with_only_foreground_animation_is_not_camera_motion():
    fixtures = Path(__file__).parent / "fixtures" / "navigation_look"
    before = _image(fixtures / "tv-scan-before.png")
    after = _image(fixtures / "tv-scan-after.png")
    foreground_only = before.copy()
    foreground_only[6:, 149:235] = after[6:, 149:235]
    foreground_only[134:195, 57:177] = after[134:195, 57:177]
    assert _look_changed(_Appearance(before), _Appearance(foreground_only)) is False


@pytest.mark.parametrize("displacement,status,blocked", [
    (None, "motion_unlocalized", 0), (4.868, "limit", 0),
    (0., "limit", 1), (1.4, "motion_unlocalized", 0)])
def test_real_lift_parallax_uses_independent_map_motion_without_claiming_arrival(
        displacement, status, blocked):
    fixtures = Path(__file__).parent / "fixtures" / "navigation_look"
    frames = iter([_image(fixtures / "lift-motion-before.png"),
                   _image(fixtures / "lift-motion-after.png")])
    positions = iter([[898., 425.], [898. + (displacement or 0), 425.]])
    result = explore_to_landmark(
        fixtures / "lift-motion-goal.png", lambda: next(frames), lambda *args: True,
        lambda: None, scene_crop=(0, 0, 1, 1), max_moves=1,
        verify_arrival=lambda frame: False,
        locate_position=(lambda: next(positions)) if displacement is not None else None)
    assert result["status"] == status
    assert result["blocked_moves"] == blocked
    assert not result["arrival_verified"]
    if displacement is not None:
        motion = next(row for row in result["trace"] if row["kind"] == "map_motion")
        assert motion["distance"] == pytest.approx(displacement)


def test_real_lift_map_gray_interval_uses_valid_background_after_three_actual_actions():
    fixtures = Path(__file__).parent / "fixtures" / "navigation_look"
    headings = (27.977499314869405, 27.62150499269375, 24.953279124499293, 26.29381347026702)
    frames = iter([{"image": _image(fixtures / f"lift-map-gray-{i}.png"), "camera_heading": heading}
                   for i, heading in enumerate(headings, 1)])
    positions = iter([[884.9834164194767, 394.03279926605967],
                      [884.761747379077, 394.68112037261415],
                      [886.4568547838057, 393.21333854330055],
                      [887.687550349525, 393.94570178540687]])
    actions = []
    result = explore_to_landmark(
        fixtures / "lift-map-gray-goal.png", lambda: next(frames),
        lambda key, seconds: actions.append((key, seconds)), lambda: None,
        scene_crop=(0, 0, 1, 1), max_moves=3, step_seconds=.25, align_target=True,
        locate_position=lambda: next(positions), verify_arrival=lambda frame: False,
        look=lambda delta: pytest.fail("这些实际帧无需转镜头"))
    assert actions == [("w", .25), ("a", .25), ("w", .25)]
    assert result["status"] == "limit" and not result["arrival_verified"]
    assert result["blocked_moves"] == 1
    motions = [row for row in result["trace"] if row["kind"] == "map_motion"]
    assert motions[-1]["distance"] == pytest.approx(1.4321199299882892)
    assert motions[-1]["confirmed_by"] == "background"
    assert motions[-1]["background_distance"] == pytest.approx(14.29267717669143)
    # 首步背景虽移动7px，地图<=1px仍受阻，不能被背景变化覆盖。
    assert motions[0]["distance"] < 1 and "confirmed_by" not in motions[0]
    assert result["trace"][1]["kind"] == "blocked"
    assert result["trace"][-1]["kind"] == "advance"


def test_map_gray_interval_with_static_background_does_not_confirm_motion():
    fixtures = Path(__file__).parent / "fixtures" / "navigation_look"
    frame = _image(fixtures / "lift-map-gray-1.png")
    positions = iter([[884., 394.], [885.4, 394.]])
    result = explore_to_landmark(
        fixtures / "lift-map-gray-goal.png", lambda: frame, lambda *args: True,
        lambda: None, scene_crop=(0, 0, 1, 1), max_moves=1,
        locate_position=lambda: next(positions), verify_arrival=lambda frame: False)
    assert result["status"] == "motion_unlocalized"
    assert result["blocked_moves"] == 0 and not result["arrival_verified"]
    assert not any(row["kind"] == "advance" or "confirmed_by" in row for row in result["trace"])


@pytest.mark.parametrize("name", ["tv-approach-before.png", "tv-approach-step.png"])
def test_real_lit_floor_regions_allow_only_short_forward_approach(name):
    image = _image(Path(__file__).parent / "fixtures" / "navigation_look" / name)
    assert "w" not in scene_directions(image)["directions"]
    approach = scene_directions(image, approaching=True)
    assert approach["near_forward"]
    assert approach["directions"]["w"] > .85


def test_near_wall_still_blocks_forward_approach_even_with_multiple_floor_colors():
    image = _image(Path(__file__).parent / "fixtures" / "navigation_look" / "tv-approach-before.png")
    cv2.rectangle(image, (round(384 * .32), round(216 * .64)),
                  (round(384 * .68), round(216 * .86)), (35, 25, 125), -1)
    result = scene_directions(image, approaching=True)
    assert "w" not in result["directions"]
    assert not result.get("near_forward")


class LowTextureLookWorld(LookWorld):
    def observe(self):
        image = super().observe()
        if 40 <= self.pan <= 120:
            image[:] = (145, 130, 110)
        return image


def test_unknown_intermediate_look_keeps_finite_scanning_until_reliable_target():
    world = LowTextureLookWorld()
    result = explore_to_landmark(
        GOAL, world.observe, world.move, lambda: None, look=world.look, stop=world.stop,
        scene_crop=(0, 0, 1, 1), threshold=.98, max_moves=8, verify_arrival=world.arrived)
    assert result["status"] == "arrived"
    assert result["looks"] == 10 and result["moves"] == 2
    assert any(item.get("view_changed") is None for item in result["trace"] if item["kind"] == "look")
    assert world.arrived(None)


def test_camera_restore_requires_final_source_view_not_each_textureless_intermediate():
    world = LowTextureLookWorld(visible_goal=False, no_exit=True)
    source = world.observe().copy()
    result = explore_to_landmark(
        GOAL, world.observe, world.move, lambda: None, look=world.look, stop=world.stop,
        scene_crop=(0, 0, 1, 1), threshold=.98)
    assert result["status"] == "exhausted"
    assert result["looks"] == 64 and result["moves"] == 0
    assert world.pan == 0 and np.array_equal(source, world.observe())
    assert any(item.get("view_changed") is None for item in result["trace"] if item["kind"] == "look_restore")


def test_seeing_goal_only_after_look_does_not_prove_physical_arrival():
    world = LookWorld()
    result = explore_to_landmark(
        GOAL, world.observe, world.move, lambda: None, look=world.look, stop=world.stop,
        scene_crop=(0, 0, 1, 1), threshold=.98, max_moves=1, verify_arrival=lambda frame: False)
    assert result["status"] == "limit"
    assert result["looks"] == 10 and result["moves"] == 1
    assert not result["arrival_verified"]


def test_cancel_during_look_releases_and_keeps_observed_views_without_motion_edges(tmp_path):
    world = LookWorld()

    def interrupted(delta):
        world.look(delta)
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        explore_to_landmark(
            GOAL, world.observe, world.move, lambda: None, look=interrupted, stop=world.stop,
            scene_crop=(0, 0, 1, 1), threshold=.98, memory_path=tmp_path)
    assert world.actions[-1][0] == "stop"
    assert not any(action[0] == "move" for action in world.actions)
    assert all(not node["edges"] for node in SceneMemory(tmp_path).nodes)


def test_midroute_look_is_restored_before_retracing_the_old_spatial_branch(tmp_path):
    class BranchWorld(ReversibleCorridor):
        def __init__(self):
            super().__init__()
            texture = np.random.default_rng(72).integers(10, 100, (400, 768, 3), dtype=np.uint8)
            self.panorama = np.tile(texture, (1, 3, 1))
            self.pan = 0
            self.events = []

        def observe(self):
            x, y = np.rint(self.position).astype(int)
            start = (self.pan + x) % 768
            image = self.panorama[100 + y:316 + y, start:start + 384].copy()
            image[91:] = (145, 130, 110)
            if y >= 9:
                image[100:184, 115:269] = (30, 30, 180)
                image[157:189, 45:149] = (30, 30, 180)
                image[157:189, 234:339] = (30, 30, 180)
                if self.pan == 64:
                    image[20:38, 180:204] = GOAL
            else:
                image[157:189, 234:339] = (30, 30, 180)
            if x <= -9:
                image[20:38, 320:344] = GOAL
            return image

        def stop(self):
            self.events.append(("stop",))

        def look(self, delta):
            assert self.events[-1][0] == "stop"
            self.pan = (self.pan + round(delta * .64)) % 768
            self.events.append(("look", delta, self.pan, self.position[1]))
            return True

        def move(self, key, seconds):
            self.events.append(("move", key, self.pan))
            super().move(key, seconds)

    world = BranchWorld()
    result = explore_to_landmark(
        GOAL, world.observe, world.move, lambda: None, look=world.look, stop=world.stop,
        scene_crop=(0, 0, 1, 1), threshold=.98, max_moves=30,
        verify_arrival=world.within_interaction, memory_path=tmp_path)
    assert result["status"] == "arrived" and result["backtracks"] == 1
    assert world.within_interaction(None) and world.pan == 0
    reverse_index = next(i for i, event in enumerate(world.events) if event[:2] == ("move", "s"))
    previous_look = next(event for event in reversed(world.events[:reverse_index]) if event[0] == "look")
    assert previous_look[1:3] == (-100, 0)
    assert result["looks"] == 14  # 初始一圈12次、死路查看与恢复各1次。
    assert result["moves"] == len(world.actions)
    assert len([item for item in result["trace"] if item["kind"] == "advance"]) == 2


def test_backtrack_must_reidentify_source_scene():
    world = CorridorWorld()

    def move_with_reverse_collision(key, seconds):
        if key == "s":
            world.actions.append(key)
        else:
            world.move(key, seconds)

    result = explore_to_landmark(GOAL, world.observe, move_with_reverse_collision, lambda: None,
                                 scene_crop=(0, 0, 1, 1), max_moves=20,
                                 threshold=.98, camera_locked=True)
    assert result["status"] == "backtrack_unconfirmed"
    assert world.actions == ["w", "s"]


def test_unknown_floor_and_failed_input_do_not_generate_fake_arrival():
    uniform = np.zeros((216, 384, 3), np.uint8)
    called = []
    result = explore_to_landmark(GOAL, lambda: uniform,
                                 lambda *args: called.append(args), lambda: None,
                                 scene_crop=(0, 0, 1, 1))
    assert result["status"] == "uncertain_floor"
    assert not called
    world = CorridorWorld()
    failed = explore_to_landmark(GOAL, world.observe, lambda *args: False, lambda: None,
                                 scene_crop=(0, 0, 1, 1))
    assert failed["status"] == "move_unconfirmed"


def test_move_limit_is_a_limit_not_success():
    world = CorridorWorld()
    result = explore_to_landmark(GOAL, world.observe, world.move, lambda: None,
                                 scene_crop=(0, 0, 1, 1), max_moves=1, camera_locked=True)
    assert result["status"] == "limit"
    assert world.actions == ["w"]


def test_cancellation_preserves_verified_nodes_and_attempt_history(tmp_path):
    world = CorridorWorld()
    checks = 0

    def checkpoint():
        nonlocal checks
        checks += 1
        if checks == 4:
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        explore_to_landmark(GOAL, world.observe, world.move, checkpoint,
                            scene_crop=(0, 0, 1, 1), camera_locked=True,
                            memory_path=tmp_path)
    assert world.actions == ["w"]
    memory = SceneMemory(tmp_path)
    assert len(memory.nodes) == 2
    assert memory.nodes[0]["attempts"] == {"w": 1}
    assert memory.nodes[0]["edges"]["w"]["target"] == 1


@pytest.mark.parametrize("provide_condition", [False, True])
def test_visible_distant_or_separated_landmark_does_not_prove_arrival(tmp_path, provide_condition):
    world = CorridorWorld()
    frame = world.observe()["image"]
    # 远处或隔墙也可见同一地标；环境的独立交互范围在当前位置不成立。
    frame[20:38, 320:344] = GOAL
    kwargs = {"verify_arrival": world.within_interaction} if provide_condition else {}
    result = explore_to_landmark(GOAL, lambda: frame, world.move, lambda: None,
                                 scene_crop=(0, 0, 1, 1), memory_path=tmp_path, **kwargs)
    assert result["status"] == ("exhausted" if provide_condition else "landmark_visible")
    assert not result["arrival_verified"]
    assert result["goal_score"] > .99
    assert bool(world.actions) is provide_condition
    assert not SceneMemory(tmp_path).goals


def test_task_arrival_condition_is_checked_only_when_landmark_is_visible():
    world = CorridorWorld()
    checked = []

    def verify(frame):
        checked.append(frame)
        return world.within_interaction(frame)

    result = run_world(world, verify_arrival=verify, camera_locked=True)
    assert result["status"] == "arrived"
    assert result["arrival_verified"]
    assert len(checked) == 1
    assert checked[0].shape == (216, 384, 3)


class ApproachWorld:
    """带独立碰撞/交互距离状态的固定镜头小环境，用投影图像驱动控制。"""
    def __init__(self, *, target_x=0, goal_progress=24, hidden_wall=False, occlude_at_goal=False,
                 scales=None):
        self.lateral = 0.
        self.progress = 0.
        self.target_x = target_x
        self.goal_progress = goal_progress
        self.hidden_wall = hidden_wall
        self.occlude_at_goal = occlude_at_goal
        self.scales = scales
        self.texture = CorridorWorld().texture
        self.actions = []

    def at_interaction(self, frame):
        return self.progress >= self.goal_progress - 1 and abs(self.lateral - self.target_x) < 4

    def observe(self):
        x, y = np.rint([self.lateral, self.progress]).astype(int)
        image = self.texture[100 + y:316 + y, 100 + x:484 + x].copy()
        image[91:] = (145, 130, 110)
        if not self.occlude_at_goal or not self.at_interaction(image):
            scale = .5 if self.progress < 12 else .75 if self.progress < 24 else 1.
            if self.scales:
                scale = self.scales[min(int(self.progress // 12), len(self.scales) - 1)]
            size = np.rint(np.array(GOAL.shape[1::-1]) * scale).astype(int)
            goal = cv2.resize(GOAL, tuple(size))
            cx = round(192 + (self.target_x - self.lateral) * 4)
            x1, y1 = cx - size[0] // 2, 52
            if 0 <= x1 < 384 - size[0]:
                image[y1:y1 + size[1], x1:x1 + size[0]] = goal
        return {"image": image, "camera_heading": 0}

    def move(self, key, seconds):
        self.actions.append(key)
        amount = seconds * 48
        if key == "w":
            if not (self.hidden_wall and 11 <= self.progress < 23 and abs(self.lateral) < 8):
                self.progress += amount
        elif key == "s":
            self.progress -= amount
        elif key == "a":
            self.lateral -= amount
        elif key == "d":
            self.lateral += amount


def test_split_lit_floor_short_pulses_are_saved_and_replayed_with_initially_occluded_goal(tmp_path):
    class LitFloorWorld(ApproachWorld):
        def __init__(self, occlude_until=0):
            super().__init__()
            self.durations = []
            self.occlude_until = occlude_until

        def observe(self):
            observation = super().observe()
            observation["image"][91:, :172] = (120, 88, 60)
            if self.progress < self.occlude_until:
                x, y = np.rint([self.lateral, self.progress]).astype(int)
                observation["image"][35:85] = self.texture[135 + y:185 + y, 100 + x:484 + x]
            return observation

        def move(self, key, seconds):
            self.durations.append(seconds)
            super().move(key, seconds)

    world = LitFloorWorld()
    assert "w" not in scene_directions(world.observe()["image"])["directions"]
    result = run_approach(world, memory_path=tmp_path)
    assert result["status"] == "arrived" and world.at_interaction(None)
    assert set(world.actions) == {"w"}
    assert max(world.durations) <= .12
    assert result["moves"] > 2
    graph = json.loads((tmp_path / "graph.json").read_text(encoding="utf-8"))
    edges = [edge for node in graph["nodes"] for edge in node["edges"].values()]
    assert edges and all(edge["seconds"] == .12 for edge in edges)
    second = LitFloorWorld(occlude_until=13)
    replay = run_approach(second, memory_path=tmp_path)
    assert replay["status"] == "arrived" and second.at_interaction(None)
    assert second.actions == world.actions
    assert second.durations == world.durations
    assert second.progress == pytest.approx(world.progress)


def test_short_forward_deadend_returns_without_overshooting_then_tries_another_branch():
    class ShortDeadend(ApproachWorld):
        def __init__(self):
            super().__init__()
            self.durations = []

        def observe(self):
            observation = super().observe()
            image = observation["image"]
            image[91:, :172] = (120, 88, 60)
            if self.progress >= 5:
                image[100:184, 115:269] = (30, 30, 180)
                image[157:189, 45:149] = (30, 30, 180)
                image[157:189, 234:339] = (30, 30, 180)
            return observation

        def move(self, key, seconds):
            self.durations.append(seconds)
            super().move(key, seconds)

        def at_interaction(self, frame):
            return self.lateral >= 12 and abs(self.progress) < 3

    world = ShortDeadend()
    result = run_approach(world)
    assert result["status"] == "arrived" and world.at_interaction(None)
    assert world.actions == ["w", "s", "d"]
    assert world.durations[:2] == pytest.approx([.12, .096])
    assert result["backtracks"] == 1


def run_approach(world, **kwargs):
    return explore_to_landmark(GOAL, world.observe, world.move, lambda: None,
                               verify_arrival=world.at_interaction, scene_crop=(0, 0, 1, 1),
                               camera_locked=True, max_moves=30, threshold=.95, **kwargs)


def test_initially_visible_distant_target_is_aligned_and_approached_until_independent_arrival():
    world = ApproachWorld(target_x=24)
    result = run_approach(world)
    assert result["status"] == "arrived"
    assert result["arrival_verified"]
    assert world.actions == ["d", "d", "w", "w"]
    assert world.at_interaction(None)
    assert result["moves"] == 4
    assert result["goal_bbox"] is not None


def test_visible_target_behind_unmapped_wall_uses_actual_stall_then_another_corridor():
    world = ApproachWorld(goal_progress=36, hidden_wall=True)
    result = run_approach(world)
    assert result["status"] == "arrived"
    assert result["blocked_moves"] == 1
    assert world.actions == ["w", "w", "a", "w", "d", "w"]
    assert world.at_interaction(None)
    assert any(item["kind"] == "blocked" for item in result["trace"])


class VisibleBranchWorld(CorridorWorld):
    def observe(self):
        observed = super().observe()
        frame = observed["image"]
        if self.position[0] <= -9:
            x, y = np.rint(self.position).astype(int)
            frame[20:38, 320:344] = self.texture[120 + y:138 + y, 420 + x:444 + x]
        else:
            frame[52:70, 180:204] = GOAL
        return observed


def test_visible_goal_in_deadend_still_backtracks_and_switches_branch():
    world = VisibleBranchWorld()
    result = run_world(world, camera_locked=True)
    assert result["status"] == "arrived"
    assert world.actions == ["w", "s", "a"]
    assert result["backtracks"] == 1
    # 到交互范围后目标被遮住：独立条件仍可确认，而不是要求模板一直可见。
    assert result["goal_score"] < .98
    assert result["arrival_verified"]


def test_temporarily_occluded_goal_can_be_confirmed_by_interaction_condition():
    world = ApproachWorld(goal_progress=12, occlude_at_goal=True)
    result = run_approach(world)
    assert result["status"] == "arrived"
    assert world.actions == ["w"]
    assert result["goal_score"] < .95
    assert result["arrival_verified"]


def test_multiscale_detection_returns_original_screen_bbox_without_claiming_arrival():
    world = ApproachWorld()
    goal = cv2.resize(GOAL, (120, 90))
    observed = world.observe()["image"]
    frame = cv2.resize(observed, (1920, 1080))
    result = explore_to_landmark(goal, lambda: frame, world.move, lambda: None,
                                 scene_crop=(0, 0, 1, 1), threshold=.90)
    assert result["status"] == "landmark_visible"
    assert not result["arrival_verified"]
    assert np.allclose(result["goal_bbox"], [930, 260, 60, 45], atol=6)
    assert not world.actions


def test_cached_old_goal_node_does_not_stop_approach_before_new_arrival_condition(tmp_path):
    first = ApproachWorld(goal_progress=24)
    assert run_approach(first, memory_path=tmp_path)["status"] == "arrived"
    second = ApproachWorld(goal_progress=36)
    result = run_approach(second, memory_path=tmp_path)
    assert result["status"] == "arrived"
    assert second.progress == 36
    assert second.at_interaction(None)


def test_small_confirmed_steps_can_continue_inside_same_appearance_node():
    class SmallStepWorld(ApproachWorld):
        def move(self, key, seconds):
            super().move(key, seconds / 6)

    world = SmallStepWorld(goal_progress=8)
    result = run_approach(world)
    assert result["status"] == "arrived"
    assert world.actions == ["w", "w", "w", "w"]
    assert result["blocked_moves"] == 0
    assert any(item["from"] == item["to"] for item in result["trace"] if item["kind"] == "advance")


def test_gradually_growing_landmark_is_detected_between_coarse_scale_levels():
    world = ApproachWorld(scales=(.85, 1.1, 1.35))
    checked_progress = []

    def verify(frame):
        checked_progress.append(world.progress)
        return world.at_interaction(frame)

    result = explore_to_landmark(GOAL, world.observe, world.move, lambda: None,
                                 verify_arrival=verify, scene_crop=(0, 0, 1, 1),
                                 camera_locked=True, max_moves=4, threshold=.86)
    assert result["status"] == "arrived"
    assert world.actions == ["w", "w"]
    assert checked_progress == [0, 12, 24]


def test_chinese_goal_path_and_memory_directory_round_trip_on_windows(tmp_path):
    goal_path = tmp_path / "目标地标.png"
    encoded, png = cv2.imencode(".png", GOAL)
    assert encoded
    goal_path.write_bytes(png.tobytes())
    memory_path = tmp_path / "导航探索记忆"
    world = ApproachWorld()
    result = explore_to_landmark(str(goal_path), world.observe, world.move, lambda: None,
                                 verify_arrival=world.at_interaction, scene_crop=(0, 0, 1, 1),
                                 camera_locked=True, max_moves=10, memory_path=memory_path)
    assert result["status"] == "arrived"
    restored = SceneMemory(memory_path)
    assert restored.goals
    assert len(restored.nodes) == result["nodes"]
    assert all(node["appearance"].image.shape == (216, 384, 3) for node in restored.nodes)
    assert len(list(memory_path.glob("view-*.png"))) == result["nodes"]
