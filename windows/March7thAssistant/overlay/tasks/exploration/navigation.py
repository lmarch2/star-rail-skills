"""活动、宝箱和 CLI 共用的导航适配器；地图和方向均在运行时自动建立。"""
import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from utils.navigation import NAVIGATION_OBSERVE_BUDGET, HeldMovement, navigate
from utils.navigation_map import BLOCKED, NavigationMap
from utils.navigation_tracking import MapTracker, read_camera_heading, read_map_scope
from utils.navigation_survey import MapSurvey, recover_player_map
from utils.navigation_scene import scene_directions


def _frame(game):
    if game.auto.take_screenshot() is False:
        raise RuntimeError("导航截图失败")
    return cv2.cvtColor(np.asarray(game.auto.screenshot), cv2.COLOR_RGB2BGR)


def _cancel_checkpoint(game, step):
    if not step.get("cancel_file"):
        return game.checkpoint
    cancel_file = Path(step["cancel_file"])

    def checkpoint():
        game.checkpoint()
        if cancel_file.exists():
            raise RuntimeError("导航已按取消标记停止")
    return checkpoint


def run_navigation(game, step, after_segment=None, on_progress=None):
    """target 为首次开图时全画面归一化位置，或缓存地图像素坐标。

    纯目的地配置不需要路线、底图或 directions；地图与位移在本轮采集。
    """
    task_started = time.monotonic()
    game.last_navigation_result = None
    target_floor = step.get("target_floor")
    if target_floor is not None:
        from utils.navigation_levels import normalize_floor, level_navigation_status
        from utils.navigation_tracking import read_level_state

        target_floor = normalize_floor(target_floor)
        if target_floor is None:
            raise ValueError("目标楼层须为 1F、2层或 B1F 等有效楼层")
    reference_path = Path(step["map_reference"]) if step.get("map_reference") else None
    if step.get("target_space", "screen") == "map" and reference_path is None:
        raise ValueError("地图坐标须指定 map_reference，不能将旧坐标解释为新截图坐标")
    if reference_path is not None and not reference_path.is_file():
        raise ValueError(f"地图参考缓存不存在：{reference_path}")
    checkpoint = _cancel_checkpoint(game, step)
    checkpoint()
    game.require_world()
    driver = HeldMovement(game.auto, game.checkpoint, after_segment)
    recenter_camera = (step.get("recenter_camera", True)
                       and getattr(game.auto.input_handler, "supports_camera_move", False))
    debug_dir = Path(step["debug_dir"]) if step.get("debug_dir") else None
    capture_index = 0
    debug_initial = None
    debug_frames = deque(maxlen=8)
    debug_records = []
    debug_blocked_events = []
    debug_blocked_frames = []
    scene_index = 0
    last_map_frame = None
    floor_labels = []
    floor_shape = None
    skip_cache_write = False
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    class FloorChanged(RuntimeError):
        def __init__(self, status, state):
            super().__init__(status)
            self.status, self.state = status, state

    def capture():
        nonlocal capture_index, debug_initial
        checkpoint()
        image = _frame(game)
        capture_index += 1
        if debug_dir is not None:
            if capture_index == 1:
                debug_initial = (capture_index, image)
            else:
                debug_frames.append((capture_index, image))
        return image

    def record(observation):
        if debug_dir is not None:
            debug_records.append({"frame": capture_index, "observation": observation})

    def floor_state(image, remember_labels=False):
        nonlocal floor_labels, floor_shape
        if hasattr(game.auto, "perform_ocr"):
            game.auto.perform_ocr()
            lines = game.auto.ocr_result
        else:
            lines = []
        if remember_labels:
            floor_shape = image.shape[:2]
            dimensions = np.array(image.shape[1::-1]) / [1920, 1080]
            for record in lines:
                if isinstance(record, dict):
                    box, text = record["box"], record.get("txt", record.get("text", ""))
                else:
                    box, (text, _) = record
                center = np.asarray(box, float).mean(axis=0) / dimensions
                if normalize_floor(text) is not None and 25 <= center[0] <= 110 and 180 <= center[1] <= 1020:
                    floor_labels.append(record)
        return read_level_state(image, lines)

    def capture_map():
        nonlocal last_map_frame
        image = capture()
        if debug_dir is not None:
            last_map_frame = (capture_index, image)
        if target_floor is not None:
            state = (read_level_state(image, floor_labels) if image.shape[:2] == floor_shape
                     else {"display_floor": None, "player_floor": None})
            problem = level_navigation_status(state, target_floor)
            if problem is not None:
                driver.stop()
                raise FloorChanged(problem, state)
        return image

    cache_root = Path(step.get("cache_dir", ".cache/navigation"))
    cache_root.mkdir(parents=True, exist_ok=True)
    game._navigation_screen("map")
    try:
        initial = capture()
        if debug_dir is not None:
            last_map_frame = (capture_index, initial)
        initial_floor = None
        if target_floor is not None:
            initial_floor = floor_state(initial, remember_labels=True)
            floor_status = level_navigation_status(initial_floor, target_floor)
            if floor_status is not None:
                result = {"status": floor_status, "moves": 0, "replans": 0,
                          "calibration_probes": 0, "map_opens": 1,
                          "target": list(step["target"]), "target_space": step.get("target_space", "screen"),
                          "target_floor": target_floor, "initial_level_state": initial_floor,
                          "floor_verified": False, "arrival_verified": False,
                          "position": None, "position_confirmed": False}
                game.last_navigation_result = result
                if on_progress:
                    on_progress(result)
                return result
        viewport = step.get("viewport")
        minimap = step.get("minimap")
        tracker = MapTracker(initial, viewport=viewport, minimap=minimap)
        first = tracker.locate_map(initial)
        record(first)
        if first["status"] != "localized":
            raise RuntimeError(f"首次地图定位失败：{first.get('reason')}")
        player = first["player"]["reference"]
        navigation_map = NavigationMap.from_screenshot(
            tracker.reference, cell_size=step.get("cell_size", 4),
            clearance=step.get("clearance", 3), player=player,
        )
        # 区域/楼层可由任务层显式隔离；未提供时仅复用有充分视觉配准的底图。
        scope = step.get("scope", "auto")
        known_scope = scope != "auto"
        if not known_scope and hasattr(game.auto, "perform_ocr"):
            # 只在初始化读一次地图栏文字，不把整屏OCR放入移动循环。
            if initial_floor is None:
                game.auto.perform_ocr()
            identity = read_map_scope(initial, game.auto.ocr_result)
            if identity is not None:
                scope = "/".join(identity[key] for key in ("planet", "region", "floor"))
                known_scope = True
        scope_parts = scope.split("/")
        if known_scope and len(scope_parts) == 3:
            scope_parts[1] = scope_parts[1].lstrip(" ·•↑")
            scope = "/".join(scope_parts)
        if known_scope and len(scope_parts) >= 2 and target_floor is not None:
            scope_floor = normalize_floor(scope_parts[-1])
            if scope_floor is not None and scope_floor != target_floor:
                raise ValueError("scope_floor_mismatch：地图缓存所在层与目标/实际所在层不符")
        prefix = hashlib.sha256(scope.encode("utf-8")).hexdigest()[:12]
        prefixes = [prefix]
        if known_scope and len(scope_parts) == 3:
            # 已有缓存可能把地区行左装饰↑并入名称；兼容同一地区/楼层的旧命名。
            legacy_scope = "/".join([scope_parts[0], "↑" + scope_parts[1], scope_parts[2]])
            prefixes.append(hashlib.sha256(legacy_scope.encode("utf-8")).hexdigest()[:12])
        cache_file = None
        if reference_path is not None:
            if not known_scope or not any(reference_path.name.startswith(f"{value}-") for value in prefixes):
                raise RuntimeError("当前区域或楼层与地图参考缓存不符，未执行移动")
            candidates = [reference_path]
        else:
            candidates = [path for value in prefixes for path in cache_root.glob(f"{value}-*.npz")] if known_scope else []
        for candidate in sorted(candidates,
                                key=lambda path: path.stat().st_mtime, reverse=True)[:8]:
            saved = NavigationMap.load(candidate)
            cached_tracker = MapTracker(saved.image, viewport=(0, 0, *saved.image.shape[1::-1]),
                                        minimap=minimap)
            cached_tracker.update_reference(saved.image, saved.origin)
            # 匹配全截图时仍使用当前地图视口，不将整幅UI加入特征。
            cached_tracker.viewport = tracker.viewport
            registered = cached_tracker.locate_map(initial)
            if registered["status"] == "localized":
                cached_appearance, current_appearance = saved.appearance, navigation_map.appearance
                if (cached_appearance and current_appearance
                        and (cached_appearance["floor_value"] < 128) != (current_appearance["floor_value"] < 128)
                        and (cached_appearance["max_value"] < current_appearance["min_value"]
                             or current_appearance["max_value"] < cached_appearance["min_value"])):
                    # 配准只确认坐标，不能让旧缓存的纸面色阶覆盖本轮角色邻域地面。
                    if reference_path is not None:
                        raise RuntimeError("cache_appearance_mismatch：地图参考缓存地面极性与当前画面不符，未执行移动")
                    continue
                navigation_map, tracker, first = saved, cached_tracker, registered
                inverse = cv2.invertAffineTransform(np.asarray(first["matrix_reference_to_screen"]))
                navigation_map.integrate(initial, inverse, viewport=tracker.map_box(initial),
                                         player=first["player"]["screen"])
                tracker.update_reference(navigation_map.image, navigation_map.origin)
                cache_file = candidate
                break
        if cache_file is None:
            if reference_path is not None:
                raise RuntimeError("指定地图参考缓存无法配准，未将旧目标切换到新坐标系")
            digest = hashlib.sha256(cv2.resize(tracker.reference, (64, 40)).tobytes()).hexdigest()[:12]
            cache_file = cache_root / f"{prefix}-{digest}.npz"
        navigation_map.clear_temporary()
        target = np.asarray(step["target"], dtype=float)
        if step.get("target_space", "screen") == "screen":
            screen_point = target * initial.shape[1::-1]
            inverse = cv2.invertAffineTransform(np.asarray(first["matrix_reference_to_screen"]))
            target = inverse[:, :2] @ screen_point + inverse[:, 2]
        navigation_map.fill_target_marker(target)
        game._navigation_screen("main")
        tracking = {"map_opens": 1, "minimap_frames": 0, "fallbacks": 0}
        survey = MapSurvey(tracker, navigation_map, capture_map,
                           game.auto.drag_mouse, game.wait, checkpoint)
        initial_observation = dict(first, mode="map", captured_at=time.monotonic())
        initial_observation.update(driver.motion_snapshot(initial_observation["captured_at"]))

        def align_camera():
            checkpoint()
            # 每次定位已读出参考地图中的人物朝向；停键后回正不会改变人物位置或朝向。
            heading = tracker.last_observation.get("heading")
            if heading is None:
                return None
            if game.auto.press_key("capslock", .2) is False:
                raise RuntimeError("导航镜头回正输入未完成")
            game.wait(.15)
            return heading

        def inspect_scene():
            nonlocal scene_index
            checkpoint()
            driver.stop()
            image = _frame(game)
            scene_index += 1
            if debug_dir is not None:
                debug_blocked_frames.append((f"scene-{scene_index:02d}-main.png", image))
            height, width = image.shape[:2]
            # Reuse the visual navigator's scene crop, excluding HUD and feet.
            scene = image[round(height * .16):round(height * .88),
                          round(width * .08):round(width * .92)]
            return scene_directions(scene, near_sides=True)

        def locate_open_map(image):
            return recover_player_map(tracker, capture_map, game.auto.drag_mouse,
                                      game.wait, checkpoint, initial_image=image)

        def observe_map():
            nonlocal initial_observation
            driver.stop()
            if initial_observation is not None:
                observation = initial_observation
                initial_observation = None
                if recenter_camera:
                    observation["camera_heading"] = align_camera()
                    if observation["camera_heading"] is None:
                        raise RuntimeError("导航无法确认回正后的人物朝向")
                    tracking["initial_camera_reset"] = True
                return observation
            game._navigation_screen("map")
            tracking["map_opens"] += 1
            try:
                image = capture_map()
                captured = time.monotonic()
                observation = locate_open_map(image)
                record(observation)
                observation.update(mode="map", captured_at=captured,
                                   motion_seconds=driver.last_motion_seconds)
                observation.update(driver.motion_snapshot(captured))
                return observation
            finally:
                game._navigation_screen("main")

        def observe():
            if step.get("tracking", "map") == "map":
                return observe_map()
            captured = time.monotonic()
            image = capture()
            observation = tracker.locate_minimap(image)
            observation["observation_seconds"] = time.monotonic() - captured
            record(observation)
            if observation.get("status") == "localized":
                if observation["observation_seconds"] > NAVIGATION_OBSERVE_BUDGET:
                    # 慢观测先松键并重采静止位置；更慢的计算另有持键超时约束。
                    driver.stop()
                    captured = time.monotonic()
                    image = capture()
                    observation = tracker.locate_minimap(image)
                    observation["observation_seconds"] = time.monotonic() - captured
                    record(observation)
                    observation["motion_seconds"] = driver.last_motion_seconds
                if observation.get("status") == "localized":
                    observation.update(mode="minimap", captured_at=captured)
                    observation["motion_seconds"] = driver.motion_seconds(captured)
                    observation.update(driver.motion_snapshot(captured))
                    tracking["minimap_frames"] += 1
                    return observation
            driver.stop()
            tracking["fallbacks"] += 1
            return observe_map()

        def refresh(position, goal):
            driver.stop()
            gx, gy = np.floor(np.asarray(goal) - navigation_map.origin).astype(int)
            if (0 <= gy < navigation_map.states.shape[0]
                    and 0 <= gx < navigation_map.states.shape[1]
                    and navigation_map.states[gy, gx] == BLOCKED):
                return False
            # A collision that closes a previously planned goal needs local
            # recovery; panning remote map views cannot remove that contact.
            if navigation_map.failed_segments and not navigation_map.is_walkable(goal):
                return False
            game._navigation_screen("map")
            tracking["map_opens"] += 1
            try:
                expanded = survey.expand(position, goal)
                navigation_map.fill_target_marker(target)
                tracking["survey_pans"] = survey.pans
                path = navigation_map.plan(position, target)
                if survey.incomplete_reason is not None and not path:
                    tracking["survey_incomplete_reason"] = survey.incomplete_reason
                    return f"survey_limit:{survey.incomplete_reason}"
                return bool(expanded or path)
            finally:
                game._navigation_screen("main")

        def progress(evidence):
            evidence.update(tracking)
            evidence["map_reference"] = str(cache_file.resolve())
            evidence["scope"] = scope if known_scope else None
            evidence["total_seconds"] = time.monotonic() - task_started
            if target_floor is not None:
                evidence.update(target_floor=target_floor, initial_level_state=initial_floor)
            # 二维到点之后仍须独立确认实际楼层，先不对外发布 arrived。
            published = (dict(evidence, status="verifying_floor", arrival_verified=False)
                         if target_floor is not None and evidence["status"] == "arrived" else evidence)
            game.last_navigation_result = published
            if on_progress:
                on_progress(published)

        def capture_blocked(evidence):
            if debug_dir is None:
                return
            index = len(debug_blocked_events) + 1
            event = dict(evidence, event=index, map_reference=str(cache_file.resolve()),
                         scope=scope if known_scope else None, target=target.tolist(),
                         target_floor=target_floor)
            try:
                driver.stop()
                main_image = _frame(game)
                debug_blocked_frames.append((f"blocked-{index:02d}-main.png", main_image))
                if last_map_frame is not None:
                    frame_index, map_image = last_map_frame
                    event["map_frame"] = frame_index
                    debug_blocked_frames.append((f"blocked-{index:02d}-map.png", map_image))
            except Exception as error:
                event["capture_error"] = repr(error)
            debug_blocked_events.append(event)

        def verify_floor_result(result):
            nonlocal skip_cache_write
            if target_floor is None or result["status"] != "arrived":
                return result
            driver.stop()
            game.last_navigation_result = dict(result, status="verifying_floor", arrival_verified=False)
            game._navigation_screen("map")
            tracking["map_opens"] += 1
            try:
                arrived_floor = floor_state(capture())
            finally:
                game._navigation_screen("main")
            floor_status = level_navigation_status(arrived_floor, target_floor)
            result.update(tracking)
            result.update(target_floor=target_floor, initial_level_state=initial_floor,
                          arrival_level_state=arrived_floor, floor_verified=floor_status is None,
                          arrival_verified=floor_status is None)
            if floor_status is not None:
                result["status"] = floor_status
                result["position_confirmed"] = False
                skip_cache_write = True
            game.last_navigation_result = result
            if on_progress:
                on_progress(result)
            return result

        result = navigate(
            target, navigation_map, observe, driver.move, checkpoint, stop=driver.stop,
            refresh=refresh, relocalize=observe_map,
            tolerance=step.get("tolerance", 6), max_moves=step.get("max_moves", 300),
            report=game.auto.logger.info if game.auto.logger else None, on_progress=progress,
            on_blocked=capture_blocked if debug_dir is not None else None,
            align_camera=align_camera if recenter_camera else None,
            inspect_scene=inspect_scene if recenter_camera else None,
        )
        result = verify_floor_result(result)
    except FloorChanged as error:
        skip_cache_write = True
        result = dict(game.last_navigation_result or {})
        result.update(status=error.status, target_floor=target_floor,
                      initial_level_state=initial_floor, interrupted_level_state=error.state,
                      position_confirmed=False, floor_verified=False, arrival_verified=False)
        game.last_navigation_result = result
        if on_progress:
            on_progress(result)
    finally:
        driver.stop()
        if (not skip_cache_write and "navigation_map" in locals()
                and "cache_file" in locals() and cache_file is not None):
            navigation_map.save(cache_file)
        if debug_dir is not None:
            # 先结束控制，再编码初帧和最近8帧，避免PNG写盘改变待诊断的观测时序。
            frames = ([debug_initial] if debug_initial is not None else []) + list(debug_frames)
            for index, image in frames:
                ok, encoded = cv2.imencode(".png", image)
                if not ok:
                    raise RuntimeError("导航诊断截图编码失败")
                (debug_dir / f"frame-{index:04d}.png").write_bytes(encoded.tobytes())
            (debug_dir / "observations.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in debug_records), encoding="utf-8")
            for name, image in debug_blocked_frames:
                ok, encoded = cv2.imencode(".png", image)
                if not ok:
                    raise RuntimeError("导航受阻诊断截图编码失败")
                (debug_dir / name).write_bytes(encoded.tobytes())
            if debug_blocked_events:
                (debug_dir / "blocked-events.json").write_text(
                    json.dumps(debug_blocked_events, ensure_ascii=False, indent=2), encoding="utf-8")
        if game.last_navigation_result is not None:
            game.last_navigation_result["total_seconds"] = time.monotonic() - task_started
            if debug_dir is not None:
                (debug_dir / "navigation-result.json").write_text(
                    json.dumps(game.last_navigation_result, ensure_ascii=False, indent=2),
                    encoding="utf-8")
        # Preserve evidence even if returning from the map times out.
        game._navigation_screen("main")

    if result["status"] == "no_path" and step.get("visual_fallback"):
        # 地图通路不足时，可识别的同一目的地仍可交给主画面接近。
        # 此时已保存地图、关闭地图并松键；实际到达由视觉任务的独立条件确认。
        visual_step = dict(step["visual_fallback"])
        if step.get("cancel_file"):
            visual_step["cancel_file"] = step["cancel_file"]
        visual = run_visual_navigation(game, visual_step, after_segment)
        visual["map_result"] = result
        visual = verify_floor_result(visual)
        visual["total_seconds"] = time.monotonic() - task_started
        game.last_navigation_result = visual
        return visual
    return result


def run_visual_navigation(game, step, after_segment=None):
    from utils.navigation_scene import explore_to_landmark

    game.last_navigation_result = None
    if "when" in step:
        if not game.condition_visible(step["when"]):
            raise RuntimeError("视觉探索的活动状态不匹配")
    else:
        game.require_world()
    driver = HeldMovement(game.auto, game.checkpoint, after_segment)
    checkpoint = _cancel_checkpoint(game, step)

    position_observations = []
    position_options = {}
    if step.get("map_reference"):
        from utils.navigation_levels import normalize_floor, level_navigation_status
        from utils.navigation_tracking import MAP_VIEWPORT, read_level_state

        target_floor = normalize_floor(step.get("target_floor"))
        if target_floor is None:
            raise ValueError("视觉导航地图定位须绑定有效 target_floor")
        saved = NavigationMap.load(Path(step["map_reference"]))
        position_tracker = MapTracker(saved.image, viewport=(0, 0, *saved.image.shape[1::-1]))
        position_tracker.update_reference(saved.image, saved.origin)
        position_tracker.viewport = step.get("viewport", MAP_VIEWPORT)
        position_labels = None
        position_shape = None

        def locate_position():
            nonlocal position_labels, position_shape
            driver.stop()
            checkpoint()
            game._navigation_screen("map")
            try:
                image = _frame(game)
                if position_labels is None:
                    game.auto.perform_ocr()
                    position_shape = image.shape[:2]
                    dimensions = np.asarray(image.shape[1::-1]) / [1920, 1080]
                    position_labels = []
                    for record in game.auto.ocr_result:
                        if isinstance(record, dict):
                            box, text = record["box"], record.get("txt", record.get("text", ""))
                        else:
                            box, (text, _) = record
                        center = np.asarray(box, float).mean(axis=0) / dimensions
                        if (normalize_floor(text) is not None and 25 <= center[0] <= 110
                                and 180 <= center[1] <= 1020):
                            position_labels.append(record)
                state = (read_level_state(image, position_labels) if image.shape[:2] == position_shape
                         else {"display_floor": None, "player_floor": None})
                observation = {"level_state": state}
                position_observations.append(observation)
                problem = level_navigation_status(state, target_floor)
                if problem is None:
                    location = position_tracker.locate_map(image)
                    observation["location"] = location
                    if location["status"] == "localized":
                        return location["player"]["reference"]
                    problem = "motion_map_unlocalized"
                game.last_navigation_result = {"status": problem, "arrival_verified": False,
                                               "position_observations": position_observations}
                raise RuntimeError(f"视觉导航地图定位未确认：{problem}")
            finally:
                game._navigation_screen("main")

        position_options["locate_position"] = locate_position

    last_arrival_check = float("-inf")

    def verify_arrival(frame):
        nonlocal last_arrival_check
        now = time.monotonic()
        if now - last_arrival_check < .75:
            return False
        last_arrival_check = now
        return game.condition_visible(step["expect"])

    def observe():
        checkpoint()
        image = _frame(game)
        heading = read_camera_heading(image, step.get("minimap"))
        return {"image": image, "camera_heading": math.degrees(heading) if heading is not None else None}

    def look(delta):
        driver.stop()
        checkpoint()
        if game.auto.camera_move(delta, 0) is False:
            return False
        game.wait(.1)
        checkpoint()
        return True

    def move(key, seconds):
        result = driver.move(key, seconds)
        # 主画面运动核验使用停步后的背景，避开角色起步及镜头跟随的过渡帧。
        game.wait(.3)
        checkpoint()
        return result

    try:
        result = explore_to_landmark(
            step["image"], observe,
            move, checkpoint,
            memory_path=step.get("memory_path"), scene_crop=step.get("crop", (.08, .16, .84, .72)),
            max_moves=step.get("max_moves", 120), step_seconds=step.get("step_seconds", .25),
            camera_locked=step.get("camera_locked", False),
            threshold=step.get("threshold", .86),
            align_target=step.get("align_target", False),
            verify_arrival=verify_arrival if "expect" in step else None,
            report=game.auto.logger.info if game.auto.logger else None,
            look=look if getattr(game.auto.input_handler, "supports_camera_move", False) else None,
            stop=driver.stop,
            **position_options,
        )
        if position_observations:
            result["position_observations"] = position_observations
        game.last_navigation_result = result
        return result
    finally:
        driver.stop()
