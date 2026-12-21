"""普通宝箱交互与路线进度；不启动游戏，不加载 OCR/GUI。"""
import copy
import base64
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tasks.exploration.treasure import TreasureGame
from utils.treasure_route import load_route, run_route


# 直接加载纯接口，避免 module.automation 包初始化真实游戏与 OCR。
_spec = importlib.util.spec_from_file_location(
    "treasure_test_input_base", Path(__file__).resolve().parents[2] / "module/automation/input_base.py",
)
_input_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_input_base)


class StopRequested(BaseException):
    pass


class FakeInput:
    mouse_click_with_key = _input_base.InputBase.mouse_click_with_key

    def __init__(self):
        self.held = set()
        self.clicks = []
        self.click_error = None
        self.key_rejected = False

    def press_key_down(self, key):
        if self.key_rejected:
            return False
        self.held.add(key)

    def press_key_up(self, key):
        self.held.discard(key)

    def mouse_click(self, x, y):
        if self.click_error:
            raise self.click_error
        self.clicks.append((x, y))

    def release_all(self):
        self.held.clear()


class FakeAuto:
    def __init__(self, prompt="普通的战利品", reward=True, prompt_after=None):
        from PIL import Image
        self.screenshot = Image.new("RGB", (192, 108))
        self.screenshot_pos = (0, 0, 192, 108)
        self.screenshot_scale_factor = .1
        self.input_handler = FakeInput()
        self.prompt = prompt
        self.prompt_after = prompt_after
        self.reward = reward
        self.move_error = None
        self.move_seconds = 0
        self.presses = []
        self.sprint_during_move = []

    def find_element(self, target, find_type, **kwargs):
        clicked = bool(self.input_handler.clicks)
        text = self.prompt_after if clicked else self.prompt
        if target == "星琼":
            return ((10, 20), (30, 40)) if clicked and self.reward else None
        targets = (target,) if isinstance(target, str) else target
        matches = text in targets if kwargs.get("include") is False else text is not None
        return ((100, 200), (180, 240)) if matches else None

    def press_key(self, key, seconds):
        self.presses.append((key, seconds))
        if key in {"w", "a", "s", "d"}:
            self.sprint_during_move.append("shift" in self.input_handler.held)
        self.input_handler.press_key_down(key)
        if self.move_error:
            raise self.move_error
        self.move_seconds += seconds
        self.input_handler.press_key_up(key)

    def press_key_down(self, key):
        self.presses.append((key, 0))
        self.input_handler.press_key_down(key)

    def press_key_up(self, key):
        self.input_handler.press_key_up(key)

    def click_element_with_pos(self, position):
        self.presses.append(("click_element_with_pos", position))
        return True

    def click_element(self, target, find_type, *args, **kwargs):
        self.presses.append(("click_element", target))
        return True


class FakeScreen:
    def check_screen(self, target):
        return target == "main"


class TestTreasureInteraction(unittest.TestCase):
    def test_target_navigation_returns_evidence_and_forwards_progress(self):
        game = TreasureGame(Mock(), Mock(), Mock())
        progress = Mock()
        result = {"status": "arrived", "position": [20, 30], "moves": 2}
        with patch("tasks.exploration.navigation.run_navigation", return_value=result) as run:
            step = {"type": "navigate", "target": [.5, .4]}
            self.assertIs(game.navigate(step, on_progress=progress), result)
        run.assert_called_once_with(game, step, after_segment=None, on_progress=progress)
        self.assertIs(game.last_navigation_result, result)
        progress.assert_called_once_with(result)

    def test_navigation_failure_keeps_evidence_and_does_not_scan(self):
        game = TreasureGame(Mock(), Mock(), Mock())
        scan = Mock()
        result = {"status": "stalled", "position": [20, 30], "moves": 3}
        with patch("tasks.exploration.navigation.run_navigation", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "stalled"):
                game.execute({"type": "navigate", "target": [.5, .4]}, after_segment=scan)
        self.assertIs(game.last_navigation_result, result)
        scan.assert_not_called()

    def test_navigation_initialization_failure_does_not_reuse_old_arrival(self):
        game = TreasureGame(Mock(), Mock(), Mock())
        game.last_navigation_result = {"status": "arrived"}
        with patch("tasks.exploration.navigation.run_navigation", side_effect=RuntimeError("map unavailable")):
            with self.assertRaisesRegex(RuntimeError, "map unavailable"):
                game.navigate({"type": "navigate", "target": [.5, .4]})
        self.assertIsNone(game.last_navigation_result)

    def test_visual_and_level_navigation_keep_their_existing_runners(self):
        cases = [({"type": "vision_navigate", "image": "landmark.png"},
                  "tasks.exploration.navigation.run_visual_navigation"),
                 ({"type": "navigate", "target": [.5, .4], "level_connections": []},
                  "tasks.exploration.navigation_levels.run_level_navigation")]
        for step, runner in cases:
            with self.subTest(kind=step["type"], runner=runner):
                game = TreasureGame(Mock(), Mock(), Mock())
                progress = Mock()
                result = {"status": "arrived"}
                with patch(runner, return_value=result) as run:
                    self.assertIs(game.navigate(step, on_progress=progress), result)
                run.assert_called_once_with(game, step, after_segment=None)
                progress.assert_called_once_with(result)

    def test_navigation_waits_for_confirmed_target_without_generic_fixed_delay(self):
        auto, screen = Mock(), Mock()
        screen.check_screen.side_effect = [False, True, False, True]
        game = TreasureGame(auto, screen, lambda: None)
        game.wait = Mock()
        config = Mock()
        config.cfg.get_value.return_value = "tab"
        with patch.dict("sys.modules", {"module.config": config}):
            game.execute({"type": "screen", "target": "map"})
        config.cfg.get_value.assert_called_once_with("hotkey_map", "m")
        auto.press_key.assert_called_once_with("tab", .12)
        screen.change_to.assert_not_called()
        self.assertEqual(game.wait.call_args_list[-1].args, (.25,))

    def test_navigation_unknown_screen_stops_without_blind_keys(self):
        auto, screen = Mock(), Mock()
        screen.check_screen.return_value = False
        with self.assertRaisesRegex(RuntimeError, "界面未知"):
            TreasureGame(auto, screen, lambda: None)._navigation_screen("main")
        screen.change_to.assert_not_called()
        auto.press_key.assert_not_called()

    def test_navigation_timeout_does_not_repeat_escape(self):
        auto, screen = Mock(), Mock()
        screen.check_screen.side_effect = [False, True, False]
        game = TreasureGame(auto, screen, lambda: None)
        game.wait = Mock()
        with patch("tasks.exploration.treasure.time.monotonic", side_effect=[0, 1, 5]):
            with self.assertRaisesRegex(RuntimeError, "超时"):
                game._navigation_screen("main")
        auto.press_key.assert_called_once_with("esc", .12)
        screen.change_to.assert_not_called()

    def test_map_retry_requires_world_evidence_and_is_bounded(self):
        for states, clocks, presses, recovered in (
                ([False, True, False, True, True], [0, 1, 5, 6, 7], 2, True),
                ([False, True, False, False], [0, 1, 5], 1, False),
                ([False, True, False, True, False], [0, 1, 5, 6, 7, 11], 2, False)):
            with self.subTest(states=states):
                auto, screen = Mock(), Mock()
                screen.check_screen.side_effect = states
                game = TreasureGame(auto, screen, lambda: None)
                game.wait = Mock()
                with patch("tasks.exploration.treasure.time.monotonic", side_effect=clocks):
                    if recovered:
                        game._navigation_screen("map", "m")
                    else:
                        with self.assertRaisesRegex(RuntimeError, "超时"):
                            game._navigation_screen("map", "m")
                self.assertEqual(auto.press_key.call_count, presses)
                self.assertTrue(all(call.args == ("m", .12) for call in auto.press_key.call_args_list))
                screen.change_to.assert_not_called()

    def make_game(self, auto, chest_types=("basic",)):
        def checkpoint():
            self.assertFalse(auto.input_handler.held.intersection({"w", "a", "s", "d"}),
                             "方向键必须在暂停卡点前释放")
        return TreasureGame(auto, FakeScreen(), checkpoint, chest_types=chest_types)

    @patch("tasks.exploration.treasure.time.sleep")
    def test_other_interactions_are_not_clicked(self, _sleep):
        for prompt in (None, "调查", "对话", "贵重的战利品", "普通的战利品说明"):
            with self.subTest(prompt=prompt):
                auto = FakeAuto(prompt=prompt)
                self.assertEqual(self.make_game(auto).open_chest(), "not_found")
                self.assertEqual(auto.input_handler.clicks, [])
                self.assertFalse(auto.input_handler.held)

    @patch("tasks.exploration.treasure.time.sleep")
    def test_opening_requires_reward_and_disappearing_prompt(self, _sleep):
        for reward, prompt_after, expected in (
            (True, None, "opened"),
            (False, None, "unconfirmed"),
            (True, "普通的战利品", "unconfirmed"),
        ):
            with self.subTest(reward=reward, prompt_after=prompt_after):
                auto = FakeAuto(reward=reward, prompt_after=prompt_after)
                self.assertEqual(self.make_game(auto).open_chest(), expected)
                self.assertEqual(auto.input_handler.clicks, [(140, 220)])
                self.assertFalse(auto.input_handler.held)

    @patch("tasks.exploration.treasure.time.sleep")
    def test_selected_chest_qualities_require_exact_prompt_and_confirmed_reward(self, _sleep):
        all_types = ("basic", "bountiful", "precious")
        for types, prompt, reward, prompt_after, expected in (
            (all_types, "普通的战利品", True, None, "opened"),
            (all_types, "丰厚的战利品", True, None, "opened"),
            (all_types, "贵重的战利品", True, None, "opened"),
            (("precious",), "普通的战利品", True, None, "not_found"),
            (("precious",), "丰厚的战利品", True, None, "not_found"),
            (all_types, "贵重的战利品说明", True, None, "not_found"),
            (all_types, "丰厚的战利品", False, None, "unconfirmed"),
            (all_types, "贵重的战利品", True, "贵重的战利品", "unconfirmed"),
        ):
            with self.subTest(types=types, prompt=prompt, reward=reward, prompt_after=prompt_after):
                auto = FakeAuto(prompt=prompt, reward=reward, prompt_after=prompt_after)
                self.assertEqual(self.make_game(auto, types).open_chest(), expected)
                self.assertEqual(bool(auto.input_handler.clicks), expected != "not_found")
                self.assertFalse(auto.input_handler.held)

    def test_interaction_exception_releases_alt(self):
        auto = FakeAuto()
        auto.input_handler.click_error = RuntimeError("click failed")
        with self.assertRaisesRegex(RuntimeError, "click failed"):
            self.make_game(auto).open_chest()
        self.assertFalse(auto.input_handler.held)

    def test_rejected_alt_does_not_click(self):
        auto = FakeAuto()
        auto.input_handler.key_rejected = True
        self.assertEqual(self.make_game(auto).open_chest(), "unconfirmed")
        self.assertEqual(auto.input_handler.clicks, [])
        self.assertFalse(auto.input_handler.held)

    def test_use_treasure_sensor_uses_the_detected_item(self):
        auto = FakeAuto(prompt=None)
        auto.find_element = Mock(return_value=((10, 20), (40, 60)))
        screen = Mock()
        game = TreasureGame(auto, screen, lambda: None)
        self.assertEqual(game.use_treasure_sensor(), "used")
        self.assertEqual(screen.change_to.call_args_list[0].args, ("bag_consumables",))
        self.assertEqual(screen.change_to.call_args_list[-1].args, ("main",))
        self.assertTrue(any(event[0] == "click_element_with_pos" for event in auto.presses))
        self.assertTrue(any(event[0] == "click_element" and event[1].endswith("use.png")
                            for event in auto.presses))

    def test_use_treasure_sensor_reports_missing_item(self):
        auto = FakeAuto(prompt=None)
        auto.find_element = Mock(return_value=None)
        game = TreasureGame(auto, Mock(), lambda: None)
        self.assertEqual(game.use_treasure_sensor(), "not_found")

    @patch("tasks.exploration.treasure.time.sleep")
    def test_cleared_combat_point_continues_patrol(self, _sleep):
        auto = FakeAuto(prompt=None)
        auto.press_mouse = Mock(return_value=True)
        game = self.make_game(auto)
        scan = Mock(return_value="not_found")
        with patch("tasks.exploration.treasure.time.monotonic", side_effect=(0, 1, 4, 5, 9)):
            game.execute({"type": "fight", "mode": "battle", "seconds": 8}, after_segment=scan)
        scan.assert_called_once()
        self.assertNotIn(("v", .2), auto.presses)

    @patch("tasks.exploration.treasure.time.sleep")
    def test_auto_battle_is_enabled_after_entering_combat(self, _sleep):
        auto = FakeAuto(prompt=None)
        auto.press_mouse = Mock(return_value=True)
        auto.press_key = Mock(return_value=True)
        auto.find_element = Mock(return_value=((10, 920), (50, 960)))
        screen = Mock()
        screen.check_screen.side_effect = (True, True, False, False, True)
        game = TreasureGame(auto, screen, lambda: None)
        with patch("tasks.exploration.treasure.time.monotonic", side_effect=(0, 1, 2, 3, 4, 5)):
            game.execute({"type": "fight", "mode": "battle", "seconds": 8})
        auto.press_key.assert_called_once_with("v")
        self.assertEqual(auto.find_element.call_args.kwargs["crop"][1], 903 / 1080)

    def test_move_can_checkpoint_only_after_releasing_keys(self):
        auto = FakeAuto()
        self.make_game(auto).execute({"type": "move", "key": "w", "seconds": 0.55})
        self.assertAlmostEqual(auto.move_seconds, 0.55)
        self.assertFalse(auto.input_handler.held)

    @patch("tasks.exploration.treasure.time.sleep")
    def test_world_transition_rechecks_before_moving(self, sleep):
        auto = FakeAuto()
        screen = Mock()
        screen.check_screen.side_effect = (False, True)
        sleep.side_effect = lambda seconds: self.assertEqual(auto.presses, [])
        TreasureGame(auto, screen, lambda: None).execute({
            "type": "move", "key": "a", "seconds": .2,
        })
        self.assertEqual(screen.check_screen.call_count, 2)
        self.assertAlmostEqual(sum(call.args[0] for call in sleep.call_args_list), .4)
        self.assertAlmostEqual(auto.move_seconds, .2)

    @patch("tasks.exploration.treasure.time.sleep")
    def test_persistent_non_world_stops_without_input(self, sleep):
        auto = FakeAuto()
        screen = Mock()
        screen.check_screen.return_value = False
        with self.assertRaisesRegex(RuntimeError, "当前不是大世界主界面"):
            TreasureGame(auto, screen, lambda: None).execute({
                "type": "move", "key": "a", "seconds": .8,
            })
        self.assertEqual(screen.check_screen.call_count, 2)
        self.assertAlmostEqual(sum(call.args[0] for call in sleep.call_args_list), .4)
        self.assertEqual(auto.presses, [])
        self.assertFalse(auto.input_handler.held)

    def test_fhoe_sprint_switches_after_walk_start_and_converts_duration(self):
        auto = FakeAuto()
        self.make_game(auto).execute({
            "type": "move", "key": "w", "seconds": 3.0, "fhoe_sprint": True,
        })
        direction_time = sum(seconds for key, seconds in auto.presses if key == "w")
        self.assertAlmostEqual(direction_time, round((3.0 - 1) / 1.53, 4) + 1)
        self.assertTrue(all(auto.sprint_during_move[5:]))
        self.assertGreaterEqual([key for key, _ in auto.presses].count("shift"), 2)
        self.assertFalse(auto.input_handler.held)

    def test_fhoe_sprint_releases_and_represses_shift_after_pause(self):
        auto = FakeAuto()
        pauses = [False]

        def checkpoint():
            if "shift" in auto.input_handler.held and not pauses[0]:
                auto.input_handler.release_all()
                pauses[0] = True

        TreasureGame(auto, FakeScreen(), checkpoint).execute({
            "type": "move", "key": "w", "seconds": 3.0, "fhoe_sprint": True,
        })
        self.assertTrue(pauses[0])
        self.assertGreaterEqual([key for key, _ in auto.presses].count("shift"), 3)
        self.assertTrue(all(auto.sprint_during_move[5:]))
        self.assertFalse(auto.input_handler.held)
        self.assertFalse(auto.input_handler.held)

    def test_opened_chest_does_not_truncate_recorded_move(self):
        auto = FakeAuto()
        game = self.make_game(auto)
        scan = Mock(side_effect=("opened", None, None))
        status = game.execute(
            {"type": "move", "key": "w", "seconds": 0.55},
            after_segment=scan,
        )
        self.assertEqual(status, "opened")
        self.assertAlmostEqual(auto.move_seconds, 0.55)
        self.assertFalse(auto.input_handler.held)

    def test_sprint_is_released_before_scan_and_resumed_for_movement(self):
        auto = FakeAuto()
        def scan():
            self.assertFalse(auto.input_handler.held, "OCR 和点击前必须释放疾跑与方向键")
        self.make_game(auto).execute({
            "type": "move", "key": "w", "seconds": 3, "fhoe_sprint": True,
        }, after_segment=scan)
        self.assertTrue(all(auto.sprint_during_move[5:]))
        self.assertFalse(auto.input_handler.held)

    def test_map_movement_forwards_scan_and_stops_on_unconfirmed(self):
        auto = FakeAuto()
        auto.logger = None
        game = self.make_game(auto)
        game._map_locator = Mock()
        scan = Mock(return_value="unconfirmed")
        def navigate(points, observe, move, *args, **kwargs):
            return {"status": move("w", .4)}
        with patch.dict("sys.modules", {"module.config": Mock(cfg=Mock())}), patch(
                "utils.treasure_map.follow_waypoints", side_effect=navigate):
            status = game.execute({"type": "map_move", "waypoints": [[1, 1]],
                                   "directions": {"w": [1, 0], "d": [0, 1]}}, after_segment=scan)
        self.assertEqual(status, "unconfirmed")
        self.assertAlmostEqual(auto.move_seconds, .2)
        scan.assert_called_once()

    def test_map_registration_pan_runs_before_every_location(self):
        auto = FakeAuto()
        auto.logger = None
        game = self.make_game(auto)
        events = []
        pan = [(1000 / 1920, 550 / 1080), (600 / 1920, 550 / 1080)]
        auto.drag_mouse = Mock(side_effect=lambda *args: events.append(("drag", args)))
        game.wait = Mock(side_effect=lambda seconds: events.append(("wait", seconds)))
        game._map_locator = Mock()
        game._navigation_screen = Mock(side_effect=lambda target, key: events.append(target))
        positions = iter(([0, 0], [1, 0]))

        def locate(locator):
            events.append("locate")
            return {"status": "localized", "player": {"reference": next(positions)}}

        game._locate_map = Mock(side_effect=locate)
        with patch.dict("sys.modules", {"module.config": Mock(cfg=Mock())}):
            game.execute({"type": "map_move", "waypoints": [[1, 0]],
                          "directions": {"w": [1, 0], "d": [0, 1]},
                          "tolerance": .1, "registration_pan": pan})
        self.assertEqual(events, [
            "map", ("drag", (*pan, .7)), ("wait", .6), "locate", "main",
        ] * 2)

    def test_map_registration_resamples_only_insufficient_registration_once(self):
        insufficient = {"status": "not_localized", "reason": "insufficient_registration",
                        "quality": {"matches": 64, "inliers": 31, "inlier_ratio": 31 / 64}}
        localized = {"status": "localized", "player": {"reference": [1, 0]},
                     "quality": {"matches": 88, "inliers": 53, "inlier_ratio": 53 / 88}}
        for observations in (
                [insufficient, localized], [insufficient, insufficient],
                [{"status": "not_localized", "reason": "player_arrow_not_unique"}],
                [{"status": "not_localized", "reason": "no_map_features"}]):
            with self.subTest(observations=observations):
                auto = FakeAuto()
                auto.logger = Mock()
                game = self.make_game(auto)
                events = []
                pan = [(1000 / 1920, 550 / 1080), (600 / 1920, 550 / 1080)]
                auto.drag_mouse = Mock(side_effect=lambda *args: events.append(("drag", args)))
                game.wait = Mock(side_effect=lambda seconds: events.append(("wait", seconds)))
                game._map_locator = Mock()
                game._navigation_screen = Mock(side_effect=lambda target, key: events.append(target))
                results = iter(observations)

                def locate(locator):
                    events.append("locate")
                    return next(results)

                game._locate_map = Mock(side_effect=locate)
                step = {"type": "map_move", "waypoints": [[1, 0]], "tolerance": .1,
                        "directions": {"w": [1, 0], "d": [0, 1]}, "registration_pan": pan}
                with patch.dict("sys.modules", {"module.config": Mock(cfg=Mock())}):
                    if observations[-1]["status"] == "localized":
                        game.execute(step)
                    else:
                        with self.assertRaisesRegex(RuntimeError, observations[-1]["reason"]):
                            game.execute(step)
                expected = ["map", ("drag", (*pan, .7)), ("wait", .6), "locate"]
                if len(observations) == 2:
                    expected.extend([("wait", .3), "locate"])
                    messages = [call.args[0] for call in auto.logger.info.call_args_list]
                    self.assertIn(str(insufficient["quality"]), messages[0])
                    self.assertIn(f"status={observations[-1]['status']}", messages[1])
                self.assertEqual(events, expected + ["main"])
                self.assertEqual(game._locate_map.call_count, len(observations))
                self.assertEqual(auto.presses, [])
                self.assertFalse(auto.input_handler.held)

    def test_interact_requires_exact_prompt_and_skips_completed_destination(self):
        step = {"type": "interact", "text": "传送", "crop": (.5, .25, .45, .5),
                "expect": {"text": "目的地", "crop": (0, 0, 1, 1)}, "timeout": 1}
        for prompt in ("进入ROTATE", "传送说明", None):
            with self.subTest(prompt=prompt):
                auto = FakeAuto(prompt=prompt)
                with self.assertRaisesRegex(RuntimeError, "未找到指定交互"):
                    self.make_game(auto).execute(step)
                self.assertEqual(auto.input_handler.clicks, [])
        auto = FakeAuto(prompt="目的地")
        self.make_game(auto).execute(step)
        self.assertEqual(auto.input_handler.clicks, [])

    def test_interact_waits_for_destination_without_repeating_input(self):
        for arrives in (True, False):
            with self.subTest(arrives=arrives):
                auto = FakeAuto(prompt="传送", prompt_after="传送")
                game = self.make_game(auto)
                game.condition_visible = Mock(side_effect=[False, False, arrives])
                game.wait = Mock()
                step = {"type": "interact", "text": "传送", "crop": (.5, .25, .45, .5),
                        "expect": {"text": "目的地", "crop": (0, 0, 1, 1)}, "timeout": 1}
                with patch("tasks.exploration.treasure.time.monotonic", side_effect=[0, .1, .3, 1.1]):
                    if arrives:
                        game.execute(step)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "未确认目标状态"):
                            game.execute(step)
                self.assertEqual(auto.input_handler.clicks, [(140, 220)])
                self.assertEqual(auto.presses, [])
                self.assertFalse(auto.input_handler.held)

    def test_jump_checks_launch_and_landing_and_releases_before_observation(self):
        auto = FakeAuto()
        now, shots = [0.0], []
        def click(seconds, **kwargs):
            self.assertFalse(kwargs["pause"])
            self.assertGreaterEqual(kwargs["deadline"], now[0])
            shots.append(now[0])
            now[0] += seconds
            return True
        auto.input_handler.press_mouse = Mock(side_effect=click)
        game = self.make_game(auto)
        game.condition_visible = Mock(side_effect=[False, True, True])
        with patch("tasks.exploration.treasure.time.perf_counter", side_effect=lambda: now[0]), patch(
                "tasks.exploration.treasure.time.sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)):
            game.execute({"type": "jump", "key": "d", "seconds": .3, "count": 2,
                          "when": {"image": "launch.png"}, "expect": {"image": "landing.png"}, "timeout": 1})
        self.assertEqual(auto.input_handler.press_mouse.call_count, 2)
        self.assertEqual(shots, [0, .18])
        self.assertAlmostEqual(now[0], .3)
        self.assertFalse(auto.input_handler.held)
        auto.input_handler.press_mouse.reset_mock()
        game.condition_visible.side_effect = [False, False]
        with self.assertRaisesRegex(RuntimeError, "起跳位置不匹配"):
            game.execute({"type": "jump", "when": {}, "expect": {}})
        auto.input_handler.press_mouse.assert_not_called()

    def test_rejected_jump_releases_direction_without_remaining_movement(self):
        auto = FakeAuto()
        auto.input_handler.press_mouse = Mock(return_value=False)
        game = self.make_game(auto)
        game.condition_visible = Mock(side_effect=[False, True])
        with patch("tasks.exploration.treasure.time.perf_counter", return_value=0), patch(
                "tasks.exploration.treasure.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "跳跃输入未完成"):
                game.execute({"type": "jump", "key": "d", "seconds": 1, "count": 2,
                              "when": {}, "expect": {}, "timeout": 1})
        self.assertFalse(auto.input_handler.held)
        sleep.assert_called_once_with(0)
        auto.input_handler.press_mouse.assert_called_once()

    def test_gold_balloon_checks_entry_and_requires_confirmed_success(self):
        game = self.make_game(FakeAuto())
        step = {"type": "gold_balloon", "when": {"text": "玩法"},
                "expect": {"text": "挑战成功"}, "timeout": 10, "max_attempts": 2}
        with patch("utils.treasure_balloon.run", return_value=False) as run:
            game.condition_visible = Mock(side_effect=[True, False])
            with self.assertRaisesRegex(RuntimeError, "未确认成功"):
                game.execute(step)
            self.assertEqual(run.call_args.kwargs["timeout"], 10)
            self.assertEqual(run.call_args.kwargs["max_attempts"], 2)
            self.assertIs(run.call_args.kwargs["evidence"], game.last_balloon_result)
            run.reset_mock()
            game.condition_visible.side_effect = [False]
            with self.assertRaisesRegex(RuntimeError, "玩法状态不匹配"):
                game.execute(step)
            run.assert_not_called()

    def test_balloon_generic_state_does_not_claim_hit_or_reward(self):
        game = self.make_game(FakeAuto())
        for kind in ("state", "hit", "reward"):
            game.condition_visible = Mock(side_effect=[True, False])
            with patch("utils.treasure_balloon.run", return_value=True):
                result = game.execute({"type": "gold_balloon", "when": {}, "expect": {},
                                       "timeout": 10, "max_attempts": 2, "expect_kind": kind})
            self.assertEqual(result["hit_confirmed"], kind == "hit")
            self.assertEqual(result["reward_confirmed"], kind == "reward")

    def test_world_frame_prompt_reuses_crop_and_restores_full_frame(self):
        auto = FakeAuto(prompt=None)
        original, position = auto.screenshot, auto.screenshot_pos
        auto.screenshot_pos = position = (30, 40, 192, 108)
        def inspect(*args, **kwargs):
            self.assertEqual(auto.screenshot.size, (86, 54))
            self.assertEqual(auto.screenshot_pos[:2], (990, 310))
            self.assertFalse(kwargs["take_screenshot"])
            return None
        auto.find_element = inspect
        self.assertEqual(self.make_game(auto).open_chest(), "not_found")
        self.assertIs(auto.screenshot, original)
        self.assertEqual(auto.screenshot_pos, position)

    def test_stopped_move_releases_key(self):
        auto = FakeAuto()
        auto.move_error = StopRequested()
        with self.assertRaises(StopRequested):
            self.make_game(auto).execute({"type": "move", "key": "w", "seconds": 1})
        self.assertFalse(auto.input_handler.held)

    @patch("tasks.exploration.treasure.time.sleep")
    def test_patrol_scan_callback_runs_after_wait_and_press(self, _sleep):
        auto = FakeAuto(prompt=None)
        game = self.make_game(auto)
        scan = Mock(return_value="opened")
        self.assertEqual(game.execute({"type": "wait", "seconds": 0.1}, after_segment=scan), "opened")
        self.assertEqual(game.execute({"type": "press", "key": "f", "seconds": 0.1}, after_segment=scan), "opened")
        self.assertEqual(scan.call_count, 2)

    def test_lift_clicks_only_the_requested_direction(self):
        for direction, prompt, found in (
            ("up", "上升", True), ("down", "下降", True),
            ("up", "下降", False), ("down", "上升", False),
            ("up", "上升说明", False), ("up", None, False),
        ):
            with self.subTest(direction=direction, prompt=prompt):
                auto = FakeAuto(prompt=prompt)
                game = self.make_game(auto)
                step = {"type": "lift", "direction": direction}
                if found:
                    game.execute(step)
                    self.assertEqual(auto.input_handler.clicks, [(140, 220)])
                else:
                    with self.assertRaisesRegex(RuntimeError, "未找到升降台交互"):
                        game.execute(step)
                    self.assertEqual(auto.input_handler.clicks, [])
                self.assertFalse(auto.input_handler.held)

    def test_lift_rejected_input_does_not_click(self):
        auto = FakeAuto(prompt="上升")
        auto.input_handler.key_rejected = True
        with self.assertRaisesRegex(RuntimeError, "升降台交互失败"):
            self.make_game(auto).execute({"type": "lift", "direction": "up"})
        self.assertEqual(auto.input_handler.clicks, [])
        self.assertFalse(auto.input_handler.held)


class FakeRouteGame:
    def __init__(self, outcomes, missing_landmark=None):
        self.outcomes = iter(outcomes)
        self.missing_landmark = missing_landmark
        self.open_calls = 0
        self.events = []

    def execute(self, step):
        self.events.append(("execute", step))

    def check_region(self, template):
        self.events.append(("region", template))

    def require_world(self):
        self.events.append(("world",))

    def matches(self, template):
        self.events.append(("match", template))
        return template != self.missing_landmark

    def open_chest(self, reward_template):
        self.open_calls += 1
        return next(self.outcomes)


class TestTreasureRouteProgress(unittest.TestCase):
    def setUp(self):
        self.route = {
            "name": "test route", "setup": [],
            "region_template": "region", "start_template": "start", "reward_template": "reward",
            "chests": [{"id": name, "steps": [], "landmark": name}
                       for name in ("a", "b", "c")],
        }
        self.snapshots = []

    def progress(self, result):
        self.snapshots.append(copy.deepcopy(result))

    def test_navigation_checks_start_and_landmarks_without_opening_rewards(self):
        game = FakeRouteGame([])
        result = run_route(self.route, game, lambda _: None, navigate_to="b")
        self.assertEqual(result["navigation_status"], "arrived")
        self.assertEqual(result["target"], "b")
        self.assertEqual(game.open_calls, 0)
        self.assertIn(("region", "region"), game.events)
        self.assertIn(("match", "start"), game.events)
        self.assertIn(("match", "b"), game.events)
        self.assertNotIn(("match", "c"), game.events)
        self.assertFalse(result["collection_complete"])
        for missing in ("start", "b"):
            with self.assertRaises(RuntimeError):
                run_route(self.route, FakeRouteGame([], missing), lambda _: None, navigate_to="b")

    def test_unknown_navigation_target_stops_before_input(self):
        game = FakeRouteGame([])
        with self.assertRaises(ValueError):
            run_route(self.route, game, lambda _: None, navigate_to="missing")
        self.assertEqual(game.events, [])

    def test_route_completion_never_claims_full_map_collection(self):
        for outcomes, complete in (
            (["opened", "opened", "opened"], True),
            (["opened", "not_found", "opened"], True),
            (["opened", "opened", "unconfirmed"], False),
        ):
            with self.subTest(outcomes=outcomes):
                self.snapshots.clear()
                result = run_route(self.route, FakeRouteGame(outcomes), lambda _: None, self.progress)
                self.assertEqual(result["route_complete"], complete)
                self.assertEqual(result["pending"], [])
                self.assertEqual(self.snapshots[-1], result)
                self.assertTrue(all(not snapshot["collection_complete"] for snapshot in self.snapshots))

    def test_missing_chest_remains_unresolved_and_route_continues(self):
        result = run_route(self.route, FakeRouteGame(["opened", "not_found", "opened"]),
                           lambda _: None, self.progress)
        self.assertEqual(result["opened"], ["a", "c"])
        self.assertEqual(result["unresolved"], [{"id": "b", "status": "not_found"}])
        self.assertFalse(result["collection_complete"])
        self.assertEqual(result["pending"], [])
        self.assertEqual([snapshot["pending"] for snapshot in self.snapshots],
                         [["a", "b", "c"], ["b", "c"], ["c"], []])

    def test_landmark_failure_keeps_previous_progress(self):
        game = FakeRouteGame(["opened"], missing_landmark="b")
        with self.assertRaisesRegex(RuntimeError, "b.*地标"):
            run_route(self.route, game, lambda _: None, self.progress)
        self.assertEqual(game.open_calls, 1)
        self.assertEqual(self.snapshots[-1]["opened"], ["a"])
        self.assertEqual(self.snapshots[-1]["pending"], ["b", "c"])

    def test_unconfirmed_interaction_stops_with_remaining_chests_pending(self):
        game = FakeRouteGame(["unconfirmed"])
        result = run_route(self.route, game, lambda _: None, self.progress)
        self.assertEqual(game.open_calls, 1)
        self.assertEqual(result["opened"], [])
        self.assertEqual(result["unresolved"], [{"id": "a", "status": "unconfirmed"}])
        self.assertFalse(result["collection_complete"])
        self.assertEqual(result["pending"], ["b", "c"])
        self.assertEqual(self.snapshots[-1], result)

    def test_wrong_route_start_stops_before_chest_movement(self):
        move = {"type": "move", "key": "w", "seconds": 1}
        self.route["chests"][0]["steps"] = [move]
        game = FakeRouteGame([], missing_landmark="start")
        with self.assertRaisesRegex(RuntimeError, "起点不匹配"):
            run_route(self.route, game, lambda _: None, self.progress)
        self.assertNotIn(("execute", move), game.events)
        self.assertEqual(game.open_calls, 0)
        self.assertEqual(self.snapshots[-1]["pending"], ["a", "b", "c"])

    def test_segment_setup_and_start_are_checked_before_movement(self):
        setup = {"type": "click_image", "image": "second-anchor.png"}
        move = {"type": "move", "key": "s", "seconds": 1}
        self.route["chests"][1].update(setup=[setup], start_template="second-start", steps=[move])
        for missing in (None, "second-start"):
            with self.subTest(missing=missing):
                game = FakeRouteGame(["opened", "opened", "opened"], missing_landmark=missing)
                if missing:
                    with self.assertRaisesRegex(RuntimeError, "b.*起点不匹配"):
                        run_route(self.route, game, lambda _: None, self.progress)
                    self.assertNotIn(("execute", move), game.events)
                    self.assertEqual(game.open_calls, 1)
                else:
                    run_route(self.route, game, lambda _: None, self.progress)
                    self.assertLess(game.events.index(("match", "second-start")),
                                    game.events.index(("execute", move)))
                prepared = game.events.index(("execute", setup))
                checked = game.events.index(("match", "second-start"))
                self.assertLess(prepared, checked)
                self.assertIn(("region", "region"), game.events[prepared:checked])
                self.assertIn(("world",), game.events[prepared:checked])

    def test_patrol_route_scans_during_movement(self):
        class PatrolGame:
            def __init__(self):
                self.steps = []
                self.outcomes = iter(("opened", "opened", "not_found"))

            def execute(self, step, after_segment=None):
                self.steps.append(step)
                return after_segment() if after_segment else None

            def open_chest(self, reward_template):
                self.reward_template = reward_template
                return next(self.outcomes)

        route = {
            "name": "patrol", "setup": [], "patrol": True,
            "patrol_steps": [{"type": "move", "key": "w", "seconds": 1}],
            "patrol_segments": [{"setup": [], "steps": [{"type": "move", "key": "w", "seconds": 1}]}],
            "chests": [], "reward_template": "custom-reward",
        }
        game = PatrolGame()
        with patch("utils.treasure_route.time.monotonic", side_effect=(0, .1)):
            result = run_route(route, game, lambda _: None)
        self.assertEqual(result["opened"], ["patrol-0001", "patrol-0002"])
        self.assertEqual(result["pending"], [])
        self.assertFalse(result["collection_complete"])
        self.assertTrue(result["route_complete"])
        self.assertEqual(game.steps, route["patrol_steps"])
        self.assertEqual(game.reward_template, "custom-reward")


class TestTreasureRouteLoading(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.image = self.root / "landmark.png"
        self.image.write_bytes(base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
            "+A8AAQUBAScY42YAAAAASUVORK5CYII="
        ))
        self.path = self.root / "route.json"
        self.data = {
            "schema": 1, "name": "test route", "region": "test region",
            "region_template": {"image": "landmark.png"},
            "start_template": {"image": "landmark.png"},
            "reward_template": {"image": "landmark.png"},
            "chests": [{"id": "a", "steps": [{"type": "move", "key": "w", "seconds": 1}],
                        "landmark": {"image": "landmark.png"}}],
        }

    def load(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        return load_route(self.path)

    def test_assets_are_relative_to_route_file(self):
        route = self.load()
        self.assertEqual(route["region_template"]["image"], str(self.image.resolve()))
        self.assertEqual(route["start_template"]["image"], str(self.image.resolve()))
        self.assertEqual(route["reward_template"]["image"], str(self.image.resolve()))
        self.assertEqual(route["chests"][0]["landmark"]["image"], str(self.image.resolve()))

    def test_map_arrival_can_replace_world_landmark_only_as_final_step(self):
        metadata = self.root / "map.json"
        metadata.write_text("{}", encoding="utf-8")
        chest = self.data["chests"][0]
        del chest["landmark"]
        chest["steps"] = [{
            "type": "map_move", "image": "landmark.png", "metadata": "map.json",
            "waypoints": [[4015, 4795]], "directions": {"w": [34, 26], "d": [-17, 26]},
        }]
        route = self.load()
        self.assertIsNone(route["chests"][0]["landmark"])
        self.assertEqual(route["chests"][0]["steps"][0]["metadata"], str(metadata.resolve()))
        result = run_route(route, FakeRouteGame(["opened"]), lambda _: None)
        self.assertEqual(result["opened"], ["a"])
        chest["steps"].append({"type": "move", "key": "w", "seconds": 1})
        with self.assertRaisesRegex(ValueError, "地标"):
            self.load()

    def test_map_move_rejects_unusable_direction_calibration(self):
        metadata = self.root / "map.json"
        metadata.write_text("{}", encoding="utf-8")
        self.data["chests"][0]["steps"] = [{
            "type": "map_move", "image": "landmark.png", "metadata": "map.json",
            "waypoints": [[4015, 4795]], "directions": {"w": [1, 1], "d": [2, 2]},
        }]
        with self.assertRaisesRegex(ValueError, "共线"):
            self.load()

    def test_chest_types_default_selection_and_invalid_values(self):
        self.assertEqual(self.load()["chest_types"], ["basic"])
        self.data["chest_types"] = ["basic", "bountiful", "precious"]
        self.assertEqual(self.load()["chest_types"], self.data["chest_types"])
        for invalid in ([], "basic", None, ["unknown"], [None]):
            with self.subTest(chest_types=invalid):
                self.data["chest_types"] = invalid
                with self.assertRaisesRegex(ValueError, "chest_types"):
                    self.load()

    def test_optional_reward_template_uses_default_reward_detection(self):
        del self.data["reward_template"]
        route = self.load()
        self.assertIsNone(route["reward_template"])
        game = FakeRouteGame(["opened"])
        with patch.object(game, "open_chest", wraps=game.open_chest) as open_chest:
            run_route(route, game, lambda _: None)
        open_chest.assert_called_once_with(None)

    def test_special_steps_normalize_conditions_and_reject_ambiguous_transition(self):
        self.data["chests"][0]["steps"] = [
            {"type": "interact", "text": "传送", "expect": {"image": "landmark.png"}},
            {"type": "jump", "key": "d", "seconds": .4,
             "when": {"text": "JUMP"}, "expect": {"image": "landmark.png"}},
            {"type": "wait_for", "expect": {"text": "挑战成功"}},
            {"type": "gold_balloon", "when": {"text": "发射"}, "expect": {"text": "挑战成功"}},
        ]
        steps = self.load()["chests"][0]["steps"]
        self.assertEqual(steps[0]["expect"]["image"], str(self.image.resolve()))
        self.assertEqual(steps[0]["crop"], (.5, .25, .45, .5))
        self.assertEqual(steps[1]["count"], 1)
        self.assertEqual(steps[2]["expect"]["crop"], (0, 0, 1, 1))
        self.assertEqual(steps[3]["max_attempts"], 3)
        for invalid in (
            {"type": "interact", "text": "传送", "expect": {"text": "传送"}},
            {"type": "interact", "text": "传送"},
            {"type": "wait_for", "expect": {"text": ""}},
            {"type": "wait_for", "expect": {"text": "成功", "image": "landmark.png"}},
            {**steps[1], "seconds": 3},
            {**steps[1], "when": steps[1]["expect"]},
            {**steps[3], "max_attempts": 4},
        ):
            with self.subTest(invalid=invalid):
                self.data["chests"][0]["steps"] = [invalid]
                with self.assertRaises(ValueError):
                    self.load()

    def test_missing_asset_illegal_step_and_duplicate_id_are_rejected(self):
        original = copy.deepcopy(self.data)
        for invalid in ("missing_asset", "illegal_step", "duplicate_id"):
            with self.subTest(invalid=invalid):
                self.data = copy.deepcopy(original)
                if invalid == "missing_asset":
                    self.data["region_template"]["image"] = "missing.png"
                elif invalid == "illegal_step":
                    self.data["chests"][0]["steps"] = [{"type": "move", "key": "f", "seconds": 1}]
                else:
                    self.data["chests"].append(copy.deepcopy(self.data["chests"][0]))
                with self.assertRaises(ValueError):
                    self.load()

    def test_route_and_independent_segment_require_start_template(self):
        original = copy.deepcopy(self.data)
        for missing in ("route", "segment"):
            with self.subTest(missing=missing):
                self.data = copy.deepcopy(original)
                if missing == "route":
                    del self.data["start_template"]
                else:
                    self.data["chests"][0]["setup"] = [{"type": "screen", "target": "map"}]
                with self.assertRaisesRegex(ValueError, "start_template"):
                    self.load()

    def test_segment_setup_loads_its_own_start_template(self):
        self.data["chests"][0].update(
            setup=[{"type": "screen", "target": "map"}],
            start_template={"image": "landmark.png"},
        )
        point = self.load()["chests"][0]
        self.assertEqual(point["setup"], [{"type": "screen", "target": "map"}])
        self.assertEqual(point["start_template"]["image"], str(self.image.resolve()))

    def test_screen_steps_accept_only_main_and_map(self):
        steps = [{"type": "screen", "target": target} for target in ("map", "main")]
        self.data["chests"][0]["steps"] = steps
        self.assertEqual(self.load()["chests"][0]["steps"], steps)
        self.data["chests"][0]["steps"] = [{"type": "screen", "target": "bag_consumables"}]
        with self.assertRaisesRegex(ValueError, "仅支持主界面和地图"):
            self.load()

    def test_setup_drag_validates_coordinates_and_delegates_to_input(self):
        drag = {"type": "drag", "start": [.65, .2], "end": [.2, .2], "seconds": 1.5}
        self.data["setup"] = [drag]
        self.data["chests"][0].update(setup=[drag], start_template={"image": "landmark.png"})
        route = self.load()
        auto = Mock()
        auto.drag_mouse.return_value = True
        game = TreasureGame(auto, Mock(), Mock())
        game.execute(route["setup"][0])
        auto.drag_mouse.assert_called_once_with((.65, .2), (.2, .2), 1.5)
        self.assertEqual(route["chests"][0]["setup"], route["setup"])
        auto.drag_mouse.return_value = False
        with self.assertRaisesRegex(RuntimeError, "准备步骤拖动失败"):
            game.execute(route["setup"][0])
        for fields in ({"start": [1.1, .2]}, {"end": [.2, float("nan")]}, {"seconds": 2.1}):
            with self.subTest(fields=fields):
                self.data["setup"] = [{**drag, **fields}]
                with self.assertRaises(ValueError):
                    self.load()
        self.data["setup"] = [drag]
        self.data["chests"][0]["steps"] = [drag]
        with self.assertRaisesRegex(ValueError, "不支持的路线步骤"):
            self.load()

    def test_image_click_uses_template_point_and_requires_a_match(self):
        self.data["setup"] = [{"type": "click_image", "image": "landmark.png", "point": [.8, .8]}]
        step = self.load()["setup"][0]
        auto = Mock()
        auto.find_element.return_value = ((100, 200), (300, 400))
        auto.mouse_click.return_value = True
        game = TreasureGame(auto, Mock(), Mock())
        game.execute(step)
        auto.mouse_click.assert_called_once_with(260, 360)
        auto.mouse_click.reset_mock()
        auto.find_element.return_value = None
        with self.assertRaisesRegex(RuntimeError, "准备步骤未找到目标"):
            game.execute(step)
        auto.mouse_click.assert_not_called()
        self.data["setup"][0]["point"] = [1.1, .8]
        with self.assertRaises(ValueError):
            self.load()
        del self.data["setup"][0]["point"]
        self.assertEqual(self.load()["setup"][0]["point"], (.5, .5))

    def test_lift_loads_in_steps_and_setup_and_rejects_other_directions(self):
        self.data["setup"] = [{"type": "lift", "direction": "up"}]
        self.data["chests"][0]["steps"] = [{"type": "lift", "direction": "down"}]
        route = self.load()
        self.assertEqual(route["setup"][0]["direction"], "up")
        self.assertEqual(route["chests"][0]["steps"][0]["direction"], "down")
        self.data["chests"][0]["steps"][0]["direction"] = "left"
        with self.assertRaisesRegex(ValueError, "升降台方向"):
            self.load()

    def test_fhoe_start_is_converted_to_automatic_setup(self):
        fhoe_root = self.root / "fhoe"
        (fhoe_root / "picture" / "map_ui").mkdir(parents=True)
        (fhoe_root / "picture" / "map_points").mkdir(parents=True)
        for name in ("transfer", "map_point", "orientation_1", "orientation_2"):
            (fhoe_root / "picture" / ("map_ui" if name == "transfer" else "map_points") / f"{name}.png").write_bytes(b"png")
        fhoe_map = fhoe_root / "map.json"
        fhoe_map.write_text(json.dumps({"start": [
            {"map": 1}, {"picture\\map_point.png": 1.5},
            {"picture\\transfer.png": 1.5}, {"await": 2}
        ], "map": [{"w": 1.25}, {"fighting": 2}]}), encoding="utf-8")
        self.data["fhoe_start"] = str(fhoe_map.relative_to(self.root))
        route = self.load()
        self.assertEqual([step["type"] for step in route["setup"]],
                         ["screen", "screen", "click_image", "wait", "click_image", "wait", "wait", "screen", "wait"])
        self.assertTrue(route["setup"][2]["image"].endswith("map_point.png"))
        self.assertTrue(route["setup"][4]["image"].endswith("transfer.png"))

        fhoe_map.write_text(json.dumps({"start": [
            {"map": 1}, {"picture\\orientation_1.png": 1.5},
            {"picture\\orientation_2.png": 1.5},
        ], "map": []}), encoding="utf-8")
        orientation = self.load()["setup"]
        self.assertTrue(orientation[2]["optional"])
        self.assertEqual(orientation[5]["map_directions"], "horizontal")
        self.assertTrue(orientation[5]["search_map"])

        self.data.pop("fhoe_start")
        fhoe_map.write_text(json.dumps({"start": [
            {"map": 1}, {"picture\\map_point.png": 1.5},
            {"picture\\transfer.png": 1.5}, {"await": 2}
        ], "map": [{"w": 1.25}, {"fighting": 2}]}), encoding="utf-8")
        self.data["fhoe_map"] = str(fhoe_map.relative_to(self.root))
        patrol = self.load()
        self.assertTrue(patrol["patrol"])
        self.assertEqual(len(patrol["patrol_segments"]), 1)
        steps = patrol["patrol_segments"][0]["steps"]
        self.assertEqual([step["type"] for step in steps], ["move", "fight"])

        fhoe_map.write_text(json.dumps({"start": [{"map": 1}], "map": [
            {"f": 15}, {"1": 2}, {"esc": 1}
        ]}), encoding="utf-8")
        patrol = self.load()
        steps = patrol["patrol_segments"][0]["steps"]
        self.assertEqual([step["type"] for step in steps],
                         ["press", "wait", "wait", "press", "press", "wait"])
        self.assertEqual(steps[0], {"type": "press", "key": "f", "seconds": .1})
        self.assertEqual(steps[3], {"type": "press", "key": "1", "seconds": .3})
        self.assertEqual(steps[4], {"type": "press", "key": "esc", "seconds": .12})


if __name__ == "__main__":
    unittest.main()
