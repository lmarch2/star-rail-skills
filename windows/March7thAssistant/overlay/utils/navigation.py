"""地图导航闭环：自动估计键位位移、跟随规划路径并把受阻反馈给地图。

不导入游戏、GUI 或 OCR；observe/move 由运行任务提供，便于离线回放。
"""
import math
import time
import threading

import numpy as np


OPPOSITE = {"w": "s", "s": "w", "a": "d", "d": "a"}
NAVIGATION_OBSERVE_BUDGET = .18
NAVIGATION_HOLD_LEASE = NAVIGATION_OBSERVE_BUDGET + .05


class MotionModel:
    """仅从成功移动学习当前镜头下的速度，不要求路线提供 directions。"""

    MIN_SAMPLE_DISTANCE = 4.

    def __init__(self):
        self.velocity = {}
        self.camera_heading = None

    def update(self, keys, displacement, seconds):
        displacement = np.asarray(displacement, dtype=float)
        if seconds <= 0 or np.linalg.norm(displacement) < self.MIN_SAMPLE_DISTANCE:
            return False
        self.velocity[keys] = displacement / seconds
        if len(keys) == 1:
            self.velocity[OPPOSITE[keys]] = -self.velocity[keys]
        return True

    def independent_axes(self):
        """W/D 同沿墙边滑行不能算已量到两个轴；不要求地图投影正交。"""
        if "w" not in self.velocity or "d" not in self.velocity:
            return False
        w, d = self.velocity["w"], self.velocity["d"]
        sine = abs(w[0] * d[1] - w[1] * d[0]) / (np.linalg.norm(w) * np.linalg.norm(d))
        return bool(sine >= .4)

    def orient(self, heading):
        if heading is None:
            return
        if self.camera_heading is not None:
            change = math.atan2(math.sin(heading - self.camera_heading),
                                math.cos(heading - self.camera_heading))
            rotation = np.array([[math.cos(change), -math.sin(change)],
                                 [math.sin(change), math.cos(change)]])
            self.velocity = {key: rotation @ vector for key, vector in self.velocity.items()}
        self.camera_heading = heading

    def commands(self):
        result = dict(self.velocity)
        for keys in ("wa", "wd", "sa", "sd"):
            if keys not in result and all(key in self.velocity for key in keys):
                result[keys] = sum(self.velocity[key] for key in keys) / math.sqrt(2)
        return result

    def choose(self, position, target, navigation_map, max_seconds=.55):
        delta = np.asarray(target) - position
        choices = []
        for keys, vector in self.commands().items():
            norm = float(vector @ vector)
            if norm < 1:
                continue
            seconds = min(max_seconds, float(delta @ vector) / norm * .8)
            if seconds < .008:
                continue
            endpoint = position + vector * seconds
            while seconds >= .016 and not navigation_map.line_clear(position, endpoint):
                seconds *= .5
                endpoint = position + vector * seconds
            # 检查整段人物足迹；斜向按键也不能穿过障碍。
            if navigation_map.line_clear(position, endpoint):
                error = float(np.linalg.norm(target - endpoint))
                # 只知道一个轴时，近乎垂直的投影会产生无限缩小的短按。
                # 没有实际可分辨的收敛就交回校准分支，不能把这种小步当作撞墙。
                minimum_progress = min(.2, float(np.linalg.norm(delta)) * .25)
                if np.linalg.norm(delta) - error >= minimum_progress:
                    choices.append((error, keys, seconds, endpoint))
        return min(choices, default=None, key=lambda choice: choice[0])


def navigate(target, navigation_map, observe, move, checkpoint, *, stop=lambda: None,
             refresh=None, relocalize=None, tolerance=6, max_moves=300, report=None,
             on_progress=None, on_blocked=None, align_camera=None, inspect_scene=None):
    """只指定目的地的地图导航。

    move(keys, seconds, hold=False) 接受 w/a/s/d 及双键，返回 False 表示拒绝输入。
    observe 返回 player.reference，持续跟踪时另含 mode='minimap'、captured_at。
    refresh(position,target) 返回 True 表示有新信息，False 表示已无新信息；
    返回 survey_limit:<原因> 表示扩图受限，不能将其视为已证无路。
    relocalize() 可停步开大地图提供独立可靠位置，用于初始定位、速度校准和异常复核。
    未提供时沿用单一 observe 回路；提供后，异常小地图结果不会先写入运动模型。
    on_blocked(event) 仅在确认受阻后、写入临时阻挡前调用，可用于诊断取证。
    align_camera() 在每次路线选键前停步回正，返回参考地图坐标中的新镜头朝向（弧度）。
    方向探测与碰撞复核保持原观测条件；回正后更新模型再选键，不在 move 内改变镜头。
    inspect_scene() 在确认碰撞后返回实况方向候选；保持原镜头连续短侧移，
    直到重新看见前方地面且实测 W 自由移动后才交回正常路线。
    """
    started = time.monotonic()
    target = np.asarray(target, dtype=float)
    model = MotionModel()
    evidence = {"status": "running", "moves": 0, "replans": 0,
                "blocked_segments": 0, "localizations": 0, "localization_ms": 0.,
                "relocalizations": 0, "rejected_observations": 0,
                "calibration_probes": 0, "calibration_escapes": 0,
                "camera_resets": 0, "scene_checks": 0, "scene_moves": 0,
                "position": None, "position_confirmed": False, "target": target.tolist(), "trace": []}

    def publish(status=None):
        if status:
            evidence["status"] = status
        evidence["elapsed_seconds"] = time.monotonic() - started
        if on_progress:
            on_progress(evidence)
        return evidence

    def blocked_event(reason, source, contact, planned_end, keys, seconds, displacement, position):
        if on_blocked is None:
            return
        distance = float(np.linalg.norm(np.asarray(planned_end) - source))
        count = max(1, int(math.ceil(distance / max(1, navigation_map.cell_size / 2))))
        samples = []
        last_cell = None
        for fraction in np.linspace(0, 1, count + 1):
            point = np.asarray(source) + (np.asarray(planned_end) - source) * fraction
            cell = navigation_map._cell(point)
            if cell == last_cell:
                continue
            last_cell = cell
            x, y = cell
            in_bounds = 0 <= y < navigation_map.states.shape[0] and 0 <= x < navigation_map.states.shape[1]
            samples.append({"cell": list(map(int, cell)), "point": point.tolist(),
                            "raw_state": int(navigation_map.states[y, x]) if in_bounds else None,
                            "clearance_walkable": bool(navigation_map._free_cell(cell))})
        on_blocked({"reason": reason, "blocked_segments": evidence["blocked_segments"],
                    "moves": evidence["moves"], "from": np.asarray(source).tolist(),
                    "contact": np.asarray(contact).tolist(),
                    "planned_end": np.asarray(planned_end).tolist(),
                    "position": np.asarray(position).tolist(), "keys": keys,
                    "seconds": float(seconds), "displacement": np.asarray(displacement).tolist(),
                    "attempt": {"keys": keys, "seconds": float(seconds),
                                "input_status": "sent", "displacement": np.asarray(displacement).tolist()},
                    "map_samples_before_block_write": samples,
                    "verification_attempt": (dict(evidence["trace"][-1])
                                              if reason == "reverse_asymmetry" and evidence["trace"]
                                              else None)})

    def sample(reliable=False):
        checkpoint()
        reliable = reliable and relocalize is not None
        if reliable:
            stop()
            evidence["relocalizations"] += 1
        observation = dict((relocalize if reliable else observe)())
        observation["_relocalized"] = bool(reliable)
        evidence["localizations"] += 1
        evidence["localization_ms"] += observation.get("elapsed_ms", 0.)
        position = (np.asarray(observation["player"]["reference"], dtype=float)
                    if observation.get("status") == "localized" else None)
        return observation, position

    def commit(observation, position):
        if observation.get("status") != "localized":
            raise RuntimeError(f"导航定位失败：{observation.get('reason', 'unknown')}")
        evidence["position"] = position.tolist()
        evidence["position_confirmed"] = True
        model.orient(observation.get("camera_heading"))
        return observation, position

    def read(reliable=False):
        return commit(*sample(reliable))

    def trusted(observation):
        return observation.get("_relocalized") or observation.get("mode") == "map"

    def arrived(position):
        return (np.linalg.norm(target - position) <= tolerance
                and navigation_map.line_clear(position, target, precise=True))

    def confirm_arrival(observation, position):
        if not arrived(position):
            return False, observation, position
        if relocalize is not None and not trusted(observation):
            observation, position = read(reliable=True)
        return arrived(position), observation, position

    def elapsed_motion(current, previous, seconds, hold):
        if current.get("motion_total") is not None and previous.get("motion_total") is not None:
            return max(0., float(current["motion_total"]) - float(previous["motion_total"]))
        if current.get("motion_seconds") is not None:
            return float(current["motion_seconds"])
        if hold and "captured_at" in current and "captured_at" in previous:
            return current["captured_at"] - previous["captured_at"]
        return seconds

    def inconsistent(position, actual, vector, dt, check_direction=True):
        displacement = actual - position
        expected = vector * max(0., dt)
        actual_length = float(np.linalg.norm(displacement))
        expected_length = float(np.linalg.norm(expected))
        # 与当前地图像素精度、实测速度和本次真实持键时间关联，不用固定跳点上限。
        allowance = max(2., tolerance * 1.5)
        if actual_length > expected_length * 1.8 + allowance:
            return "motion_distance"
        if check_direction and actual_length >= 1.5 and expected_length >= 1.5:
            alignment = float(displacement @ expected) / (actual_length * expected_length)
            if alignment < .25:
                return "motion_direction"
        return None

    def act(keys, seconds, observation, position, hold=False, calibrate=False, escape=False,
            scene=False):
        checkpoint()
        if evidence["moves"] >= max_moves:
            raise RuntimeError("导航已达到本轮移动上限")
        entry = {"from": position.tolist(), "to": None, "keys": keys,
                 "seconds": seconds, "input_status": "pending", "calibration": calibrate,
                 "camera_heading": observation.get("camera_heading")}
        if escape:
            entry["calibration_escape"] = True
        if scene:
            entry["scene_recovery"] = True
            entry["scene_check"] = evidence["scene_checks"]
            entry["scene_directions"] = dict(evidence["last_scene"]["directions"])
        evidence["trace"].append(entry)
        evidence["position_confirmed"] = False
        publish()
        try:
            completed = move(keys, seconds, hold=hold)
        except BaseException:
            entry["input_status"] = "unconfirmed"
            raise
        if completed is False:
            entry["input_status"] = "unconfirmed"
            raise RuntimeError("导航输入未完成")
        entry["input_status"] = "sent"
        evidence["moves"] += 1
        evidence["calibration_probes"] += int(calibrate)
        evidence["scene_moves"] += int(scene)
        mixed_motion = bool(observation.get("motion_active")
                            and set(observation.get("motion_keys", "")) != set(keys))
        # 未知速度不能通过未经独立配准的小地图学习；已有速度时才允许快速观测。
        current, actual = sample(reliable=calibrate or scene)
        dt = elapsed_motion(current, observation, seconds, hold)
        if relocalize is not None and not trusted(current):
            commands = model.commands()
            vector = commands.get(keys)
            if mixed_motion and vector is not None:
                previous_keys = "".join(key for key in "wsad" if key in observation.get("motion_keys", ""))
                previous_vector = commands.get(previous_keys)
                if previous_vector is not None and np.linalg.norm(previous_vector) > np.linalg.norm(vector):
                    vector = previous_vector
            reason = (current.get("reason", "not_localized") if actual is None else
                      inconsistent(position, actual, vector, dt, not mixed_motion)
                      if vector is not None else "unknown_velocity")
            if reason:
                evidence["rejected_observations"] += 1
                entry["rejected_observation"] = {"reason": reason,
                                                   "position": actual.tolist() if actual is not None else None}
                current, actual = sample(reliable=True)
                dt = elapsed_motion(current, observation, dt, False)
        current, actual = commit(current, actual)
        current["_mixed_motion"] = mixed_motion
        displacement = actual - position
        entry["to"] = actual.tolist()
        entry["motion_seconds"] = dt
        entry["localization_source"] = current.get("mode", current.get("source"))
        entry["relocalized"] = current["_relocalized"]
        entry["mixed_motion"] = mixed_motion
        publish()
        return current, actual, displacement, dt

    def view_turned(before, after):
        if before is None or after is None:
            return before is not after
        return abs(math.atan2(math.sin(after - before), math.cos(after - before))) > .15

    def inspect_stopped_scene():
        stop()
        scene = inspect_scene()
        evidence["scene_checks"] += 1
        scores = scene.get("directions", {})
        evidence["last_scene"] = {"status": scene.get("status"), "directions": dict(scores)}
        return scores

    def scene_controls():
        # 回正后的镜头方向仍有效；沿墙的实际位移可能污染普通模型的 W 方向。
        heading = model.camera_heading
        units = ({"w": np.array([math.cos(heading), math.sin(heading)]),
                  "a": np.array([math.sin(heading), -math.cos(heading)]),
                  "d": np.array([-math.sin(heading), math.cos(heading)])}
                 if heading is not None else {})
        controls = {}
        for key, vector in model.commands().items():
            if key not in "wad":
                continue
            speed = float(np.linalg.norm(vector))
            if speed > 0:
                controls[key] = units.get(key, vector / speed) * speed
        return controls

    def scene_progress(displacement, vector, observation, minimum_alignment=.75):
        length = float(np.linalg.norm(displacement))
        alignment = float(displacement @ vector) / max(1e-6, length * np.linalg.norm(vector))
        return (length >= 1.5 and alignment > minimum_alignment
                and not observation["_mixed_motion"])

    def probe_axes(observation, position, seconds):
        # 正常场地只需 W/D；缺合格轴或二者共线时必须真正试 S/A，不能把推断当实测。
        full_probe = ("w" in model.velocity and "d" in model.velocity and not model.independent_axes())
        assessed = {key for key in "wd" if key in model.velocity}
        measured = {}
        learned = False
        reached = False
        camera_changed = False
        for key in "wdsa":
            if key in model.velocity and not full_probe:
                continue
            if relocalize is not None and not trusted(observation):
                observation, position = read(reliable=True)
            origin = position.copy()
            elapsed = 0.
            increments = []
            for duration in (seconds, .25):
                if evidence["moves"] >= max_moves:
                    break
                previous = position.copy()
                heading = observation.get("camera_heading")
                observation, position, displacement, dt = act(key, duration, observation, position, calibrate=True)
                current_heading = observation.get("camera_heading")
                camera_changed |= view_turned(heading, current_heading)
                elapsed += dt
                increments.append(displacement)
                candidate, candidate_seconds = position - origin, elapsed
                if len(increments) > 1:
                    # 起步或贴边的弱段不稀释后续充分自由移动的样本。
                    if np.linalg.norm(displacement) >= model.MIN_SAMPLE_DISTANCE:
                        candidate, candidate_seconds = displacement, dt
                    else:
                        first, second = increments
                        lengths = np.linalg.norm(first), np.linalg.norm(second)
                        stable = (min(lengths) >= 1.5
                                  and float(first @ second) >= lengths[0] * lengths[1] * .8)
                        if not stable:
                            candidate = np.zeros(2)
                accepted = (not observation["_mixed_motion"]
                            and model.update(key, candidate, candidate_seconds))
                evidence["trace"][-1]["calibration_accepted"] = accepted
                if np.linalg.norm(displacement) >= 1.5:
                    navigation_map.mark_traversed(previous, position)
                if accepted:
                    measured[key] = candidate / candidate_seconds
                    learned = True
                reached, observation, position = confirm_arrival(observation, position)
                if accepted or reached:
                    break
            if key in "wd":
                assessed.add(key)
            if len(assessed) == 2 and not model.independent_axes():
                full_probe = True
            if reached:
                break
        if camera_changed:
            # 一轮中途转镜头的样本不混在一起挑逃逸方向；不能沿过期向量退让。
            measured.clear()
        if full_probe:
            # 同时试过相反方向后，优先采用自由移动更充分的样本，替换被实体边缘约束的轴。
            # 仅比较本轮同长度探测的实测速度，不把历史高速状态永久覆盖当前行走速度。
            for pair in (("w", "s"), ("d", "a")):
                candidates = [key for key in pair if key in measured]
                if candidates:
                    key = max(candidates, key=lambda candidate: float(np.linalg.norm(measured[candidate])))
                    model.velocity[key] = measured[key]
                    model.velocity[OPPOSITE[key]] = -measured[key]
        # 只重测到同一旧轴，仍不足以执行所需二维转向，不当作校准进展反复重试。
        return observation, position, learned and model.independent_axes(), reached, measured

    try:
        observation, position = read(reliable=True)
        if arrived(position):
            return publish("arrived")
        # 先确认地图上有候选通路，再做方向探测，未知/无路目标不触发行走。
        while not navigation_map.plan(position, target):
            evidence["replans"] += 1
            publish()
            refreshed = refresh(position.tolist(), target.tolist()) if refresh else False
            if isinstance(refreshed, str) and refreshed.startswith("survey_limit:"):
                evidence["survey_incomplete_reason"] = refreshed.partition(":")[2]
                return publish("survey_limit")
            if refreshed:
                observation, position = read(reliable=True)
            else:
                return publish("no_path")
        observation, position, _, reached, _ = probe_axes(observation, position, .2)
        if reached:
            return publish("arrived")
        if evidence["moves"] >= max_moves:
            return publish("move_limit")
        if not model.velocity:
            raise RuntimeError("未检测到有效位移，请检查输入、移动状态或当前位置")

        path = []
        failed = {}
        scene_pending = False
        scene_side = None
        scene_vectors = None
        scene_forward_blocked = False
        while evidence["moves"] < max_moves:
            checkpoint()
            reached, observation, position = confirm_arrival(observation, position)
            if reached:
                stop()
                return publish("arrived")
            if scene_pending:
                # 反向复核可能已让人物转身；此处不能再回正，把原 W 翻到离开底座的一侧。
                scores = inspect_stopped_scene()
                if scene_vectors is None:
                    scene_vectors = scene_controls()
                if scene_side is not None and "w" in scores and not scene_forward_blocked:
                    vector = scene_vectors.get("w")
                    if vector is not None and navigation_map.line_clear(position, position + vector * .4):
                        previous = position.copy()
                        observation, position, displacement, dt = act(
                            "w", .4, observation, position, scene=True)
                        free = scene_progress(displacement, vector, observation, .9)
                        learned = free and model.update("w", displacement, dt)
                        if free:
                            navigation_map.mark_traversed(previous, position)
                        if free and not learned and evidence["moves"] < max_moves:
                            # 低速自由移动可累计一次同向短段；学习门槛仍是 4px。
                            scores = inspect_stopped_scene()
                            if "w" in scores and navigation_map.line_clear(position, position + vector * .25):
                                previous = position.copy()
                                observation, position, second, second_dt = act(
                                    "w", .25, observation, position, scene=True)
                                stable = (scene_progress(second, vector, observation, .9)
                                          and float(displacement @ second)
                                          >= np.linalg.norm(displacement) * np.linalg.norm(second) * .8)
                                if stable:
                                    navigation_map.mark_traversed(previous, position)
                                    learned = model.update("w", displacement + second, dt + second_dt)
                        if learned:
                            model.velocity = {key: value for key, value in model.velocity.items()
                                              if len(key) == 1}
                            failed.clear()
                            path = []
                            scene_pending = False
                            scene_side, scene_vectors = None, None
                            continue
                        # 前方仍受约束时，下一段必须先继续同侧，不能原地重复 W。
                        scene_forward_blocked = True
                        continue
                candidates = ([scene_side] if scene_side is not None else
                              sorted((key for key in "ad" if key in scores and key in scene_vectors),
                                     key=lambda key: (float(np.linalg.norm(target - position - scene_vectors[key] * .4)),
                                                      -scores[key])))
                key = next((key for key in candidates if key in scores and key in scene_vectors
                            and navigation_map.line_clear(position, position + scene_vectors[key] * .4)), None)
                if key is None:
                    return publish("needs_scene_route")
                scene_side = key
                previous = position.copy()
                observation, position, displacement, dt = act(
                    key, .4, observation, position, scene=True)
                if not scene_progress(displacement, scene_vectors[key], observation):
                    if evidence["moves"] >= max_moves:
                        break
                    return publish("needs_scene_route")
                navigation_map.mark_traversed(previous, position)
                model.update(key, displacement, dt)
                scene_forward_blocked = False
                continue
            while (path and np.linalg.norm(np.asarray(path[0]) - position) <= max(2, tolerance * .6)
                   and (len(path) == 1 or navigation_map.line_clear(position, path[1]))):
                path.pop(0)
            if not path or not navigation_map.line_clear(position, path[0]):
                stop()
                path = navigation_map.plan(position, target)
                evidence["replans"] += 1
                while path and np.linalg.norm(np.asarray(path[0]) - position) < 2:
                    path.pop(0)
                if not path:
                    publish()
                    refreshed = refresh(position.tolist(), target.tolist()) if refresh else False
                    if isinstance(refreshed, str) and refreshed.startswith("survey_limit:"):
                        evidence["survey_incomplete_reason"] = refreshed.partition(":")[2]
                        return publish("survey_limit")
                    if refreshed:
                        observation, position = read(reliable=True)
                        continue
                    return publish("no_path")
            subgoal = np.asarray(path[0], dtype=float)
            if align_camera is not None:
                stop()
                heading = align_camera()
                if heading is None:
                    return publish("camera_unresolved")
                model.orient(heading)
                observation = dict(observation, camera_heading=heading)
                evidence["camera_resets"] += 1
            # 到转角和终点使用较短控制段；通畅直线保持输入直到下一次观测。
            choice = model.choose(position, subgoal, navigation_map)
            if choice is None:
                stop()
                # 狭长通道起步可能只量到一个轴；在新位置重新探测另一轴。
                observation, position, learned, reached, measured = probe_axes(observation, position, .15)
                if reached:
                    return publish("arrived")
                while (not learned and not model.independent_axes()
                       and evidence["calibration_escapes"] < 2 and evidence["moves"] < max_moves):
                    # 只沿本轮真正测得的单向自由键退让；不把推断反向当作出路。
                    # 相反两键均自由的无限窄缝，不通过来回漂移重复找同一个轴。
                    candidates = [key for key in measured if OPPOSITE[key] not in measured]
                    if not candidates:
                        break
                    key = max(candidates, key=lambda candidate: np.linalg.norm(measured[candidate]))
                    vector = measured[key]
                    previous, heading = position.copy(), observation.get("camera_heading")
                    observation, position = read(reliable=True)
                    if (not trusted(observation) or np.linalg.norm(position - previous) > 2
                            or view_turned(heading, observation.get("camera_heading"))):
                        break
                    expected = vector * .25
                    if not navigation_map.line_clear(position, position + expected):
                        break
                    previous = position.copy()
                    evidence["calibration_escapes"] += 1
                    observation, position, displacement, dt = act(
                        key, .25, observation, position, calibrate=True, escape=True)
                    length = float(np.linalg.norm(displacement))
                    alignment = float(displacement @ expected) / max(1e-6, length * np.linalg.norm(expected))
                    reached, observation, position = confirm_arrival(observation, position)
                    if reached:
                        return publish("arrived")
                    if (length < model.MIN_SAMPLE_DISTANCE or alignment < .75
                            or view_turned(heading, observation.get("camera_heading"))
                            or not navigation_map.line_clear(previous, position)):
                        break
                    navigation_map.mark_traversed(previous, position)
                    # 在新位置保留这次退让的实测轴，再补测独立轴才能恢复二维转向。
                    model.velocity.clear()
                    model.update(key, displacement, dt)
                    if evidence["moves"] >= max_moves:
                        break
                    observation, position, learned, reached, measured = probe_axes(observation, position, .15)
                    if reached:
                        return publish("arrived")
                if learned:
                    path = []
                    continue
                if evidence["moves"] >= max_moves:
                    break
                return publish("control_unresolved")
            _, keys, seconds, expected_end = choice
            previous = position.copy()
            previous_heading = observation.get("camera_heading")
            expected = expected_end - previous
            observation_seconds = observation.get("observation_seconds", observation.get("elapsed_ms", 0) / 1000)
            hold = (align_camera is None and observation.get("mode") == "minimap"
                    and observation_seconds <= NAVIGATION_OBSERVE_BUDGET
                    and np.linalg.norm(subgoal - position) > np.linalg.norm(expected) * 2 + tolerance)
            observation, position, displacement, dt = act(keys, seconds, observation, position, hold)
            actual_length = float(np.linalg.norm(displacement))
            expected_length = float(np.linalg.norm(expected))
            if observation["_mixed_motion"]:
                # 两帧间同时包含上个方向的持键尾段，净位移不能当作纯新方向速度或撞墙证据。
                if actual_length >= 1.5:
                    navigation_map.mark_traversed(previous, position)
                else:
                    stop()
                failed.clear()
                continue
            if (actual_length < 1.5 and actual_length > .2
                    and np.linalg.norm(subgoal - position) < np.linalg.norm(subgoal - previous) - .2):
                # 终点/窄角附近的小步收敛仍然有效，不能按速度估计的最小样本门槛判撞墙。
                continue
            if actual_length >= 1.5:
                # 速度下降、Ctrl 行走或镜头变化先用新位移纠正；不直接标障碍。
                alignment = float(displacement @ expected) / max(1e-6, actual_length * expected_length)
                if alignment > .75:
                    model.update(keys, displacement, dt)
                    navigation_map.mark_traversed(previous, position)
                    if actual_length >= model.MIN_SAMPLE_DISTANCE:
                        failed.clear()
                    continue
                stop()
                # 位移与预计方向不符时重新测量当前键位，不能把旧方向写成墙。
                if actual_length < model.MIN_SAMPLE_DISTANCE:
                    cell = tuple(np.round(position / max(3, tolerance)).astype(int)) + (keys,)
                    failed[cell] = failed.get(cell, 0) + 1
                    if failed[cell] < 2:
                        path = []
                        continue
                heading = observation.get("camera_heading")
                heading_changed = (heading is not None and previous_heading is not None
                                   and abs(math.atan2(math.sin(heading - previous_heading),
                                                      math.cos(heading - previous_heading))) > .15)
                if not heading_changed and evidence["moves"] < max_moves:
                    # 滑墙与镜头变化都会偏离旧速度；先核验位置，再实测反向区分。
                    # 自由移动的往返方向应相反，墙面只约束向内的一程。
                    contact = position.copy()
                    observation, position = read(reliable=True)
                    if np.linalg.norm(position - contact) > 2:
                        path = []
                        continue
                    reverse = "".join(OPPOSITE[key] for key in keys)
                    observation, position, retreat, retreat_dt = act(
                        reverse, .2, observation, position, calibrate=True)
                    evidence["trace"][-1]["collision_check"] = True
                    retreat_length = float(np.linalg.norm(retreat))
                    now_heading = observation.get("camera_heading")
                    reverse_changed = (heading is not None and now_heading is not None
                                       and abs(math.atan2(math.sin(now_heading - heading),
                                                          math.cos(now_heading - heading))) > .15)
                    if (retreat_length < model.MIN_SAMPLE_DISTANCE and not reverse_changed
                            and evidence["moves"] < max_moves):
                        # 停步后的短反向仍可能处于起步阶段；补一次有界长段，
                        # 用充分位移区分自由退让和滑墙，再决定是否丢弃已知轴。
                        reverse_heading = now_heading
                        observation, position, retreat, retreat_dt = act(
                            reverse, .4, observation, position, calibrate=True)
                        evidence["trace"][-1]["collision_check"] = True
                        retreat_length = float(np.linalg.norm(retreat))
                        reverse_changed = view_turned(reverse_heading, observation.get("camera_heading"))
                    if retreat_length >= model.MIN_SAMPLE_DISTANCE and not reverse_changed:
                        symmetry = -float(retreat @ displacement) / (retreat_length * actual_length)
                        missing = -retreat / retreat_dt - displacement / dt
                        # 去掉已走通的切向分量，只记录没有发生的法向移动。
                        tangent = displacement / actual_length
                        missing -= tangent * float(missing @ tangent)
                        if symmetry < .9 and float(missing @ expected) > 0:
                            evidence["blocked_segments"] += 1
                            blocked_event("reverse_asymmetry", previous, contact, expected_end,
                                          keys, seconds, displacement, position)
                            navigation_map.mark_traversed(previous, contact)
                            navigation_map.mark_traversed(contact, position)
                            normal = missing / np.linalg.norm(missing)
                            touch_start = previous + normal * float((contact - previous) @ normal)
                            count = max(1, math.ceil(np.linalg.norm(contact - touch_start)
                                                    / navigation_map.cell_size))
                            for point in np.linspace(touch_start, contact, count + 1):
                                # missing 是速度；接触面只在已走轨迹的足迹边缘，
                                # 不能按速度向量将障碍投到更远的目标位置。
                                navigation_map.block_segment(
                                    point, point + normal * navigation_map.clearance,
                                    occupied=position)
                            model.velocity = {key: vector for key, vector in model.velocity.items()
                                              if len(key) == 1}
                            model.update(reverse, retreat, retreat_dt)
                            failed.clear()
                            path = []
                            scene_pending = inspect_scene is not None
                            scene_side, scene_vectors = None, None
                            scene_forward_blocked = False
                            continue
                    model.velocity.clear()
                    model.camera_heading = observation.get("camera_heading")
                    model.update(reverse, retreat, retreat_dt)
                    path = []
                    continue
                model.velocity.clear()
                model.camera_heading = observation.get("camera_heading")
                model.update(keys, displacement, dt)
                path = []
                continue
            stop()
            cell = tuple(np.round(position / max(3, tolerance)).astype(int)) + (keys,)
            failed[cell] = failed.get(cell, 0) + 1
            if failed[cell] < 2:
                continue
            # 再观测一次排除单帧配准偏差，再将短段受阻反馈到规划层。
            confirmed_observation, confirmed = read(reliable=True)
            if np.linalg.norm(confirmed - position) > 2:
                observation, position = confirmed_observation, confirmed
                path = []
                continue
            expected_end = expected_end + confirmed - position
            observation, position = confirmed_observation, confirmed
            evidence["blocked_segments"] += 1
            blocked_event("confirmed_no_progress", previous, position, expected_end,
                          keys, seconds, displacement, position)
            navigation_map.block_segment(position, expected_end)
            path = []
            scene_pending = inspect_scene is not None
            scene_side, scene_vectors = None, None
            scene_forward_blocked = False
            if report:
                report(f"导航受阻，记录短段并改路：{position.round(1).tolist()} → {expected_end.round(1).tolist()}")
        reached, observation, position = confirm_arrival(observation, position)
        return publish("arrived" if reached else "move_limit")
    except BaseException:
        publish("interrupted")
        raise
    finally:
        stop()


class HeldMovement:
    """复用现有输入后端，直线段保持按下；暂停/停止和异常最终释放。"""

    def __init__(self, auto, checkpoint, after_segment=None):
        self.auto = auto
        self.checkpoint = checkpoint
        self.after_segment = after_segment
        self.held = set()
        self._timer = None
        self._lock = threading.RLock()
        self.last_motion_seconds = 0.
        self._started_at = None
        self._generation = 0
        self._motion_started = None
        self._motion_keys = frozenset()
        self._motion_elapsed = 0.
        self._motion_intervals = []
        pause_owner = getattr(checkpoint, "__self__", None)
        if pause_owner is not None and hasattr(pause_owner, "register_input"):
            pause_owner.register_input(self)

    def stop(self):
        with self._lock:
            self._generation += 1
            released_at = time.monotonic()
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            for key in tuple(self.held):
                released_at = time.monotonic()
                self.auto.input_handler.press_key_up(key, pause=False)
                self.held.discard(key)
                self._set_motion(self._motion_keys - {key}, released_at)
            if self._started_at is not None:
                self.last_motion_seconds = released_at - self._started_at
                self._started_at = None

    def motion_seconds(self, captured_at):
        with self._lock:
            return (max(.001, captured_at - self._started_at) if self._started_at is not None
                    else self.last_motion_seconds)

    def _set_motion(self, keys, at):
        """由输入状态改变时调用；同键连续段不重置累计起点。调用者持有_lock。"""
        keys = frozenset(keys)
        if keys == self._motion_keys:
            return
        if self._motion_started is not None:
            ended = max(at, self._motion_started)
            self._motion_intervals.append((self._motion_started, ended, self._motion_elapsed, self._motion_keys))
            self._motion_elapsed += ended - self._motion_started
        self._motion_keys = keys
        self._motion_started = at if keys else None

    def motion_snapshot(self, captured_at):
        """返回截图时刻的累计持键时间和键位；即使查询时定时器已停，也不计入截图后的尾段。"""
        with self._lock:
            at = min(float(captured_at), time.monotonic())
            if self._motion_started is not None and at >= self._motion_started:
                total = self._motion_elapsed + at - self._motion_started
                keys = self._motion_keys
            else:
                total, keys = 0., frozenset()
                for started, ended, before, held_keys in reversed(self._motion_intervals):
                    if at >= ended:
                        total = before + ended - started
                        break
                    if at >= started:
                        total, keys = before + at - started, held_keys
                        break
            return {"motion_total": total, "motion_active": bool(keys), "motion_keys": "".join(sorted(keys))}

    def motion_total(self, captured_at):
        return self.motion_snapshot(captured_at)["motion_total"]

    def _sync_keys(self, desired):
        with self._lock:
            self._generation += 1
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            released = self.held - desired
            pressed = desired - self.held
        for key in released:
            released_at = time.monotonic()
            self.auto.input_handler.press_key_up(key, pause=False)
            with self._lock:
                self.held.discard(key)
                self._set_motion(self._motion_keys - {key}, released_at)
        for key in pressed:
            with self._lock:
                # 某后端可能先按下再抛出异常，先登记以保证finally覆盖部分失败。
                self.held.add(key)
            # pause_guard可能等待恢复，调用时不能持有暂停释放路径也需要的锁。
            if self.auto.press_key_down(key, pause=False) is False:
                raise RuntimeError("导航方向键按下失败")
            with self._lock:
                self.held.add(key)
                # 发键准备可能等待激活窗口或暂停恢复，成功返回后才开始计时。
                confirmed_at = time.monotonic()
                if not self._motion_keys:
                    self._started_at = confirmed_at
                self._set_motion(self._motion_keys | {key}, confirmed_at)

    def _expire(self, generation):
        with self._lock:
            if generation == self._generation:
                self.stop()

    def release_all(self):
        self.stop()

    def _checkpoint(self):
        owner = getattr(self.checkpoint, "__self__", None)
        paused = owner is not None and hasattr(owner, "is_paused") and owner.is_paused()
        if paused:
            self.stop()
        started = time.monotonic() if paused else 0
        self.checkpoint()
        return time.monotonic() - started if paused else 0

    def move(self, keys, seconds, hold=False):
        desired = set(keys)
        try:
            self._checkpoint()
            self._started_at = time.monotonic()
            self._sync_keys(desired)
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                deadline += self._checkpoint()
                self._sync_keys(desired)
                time.sleep(min(.05, max(0, deadline - time.monotonic())))
            if not hold or self.after_segment:
                self.stop()
            else:
                # 总观测预算后再留50ms决策余量；超时仍自动停键。
                with self._lock:
                    self._timer = threading.Timer(NAVIGATION_HOLD_LEASE, self._expire, args=(self._generation,))
                    self._timer.daemon = True
                    self._timer.start()
            if self.after_segment:
                status = self.after_segment()
                if status == "unconfirmed":
                    raise RuntimeError("导航途中交互尚未确认")
            return True
        except BaseException:
            self.stop()
            raise
