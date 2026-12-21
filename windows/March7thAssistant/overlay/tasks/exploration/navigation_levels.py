"""将同一建筑的已知楼层连接接入现有导航与任务交互。"""
from utils.navigation_connections import navigate_levels
from utils.navigation_levels import level_navigation_status, normalize_floor
from utils.navigation_tracking import MapTracker, floor_label_position, read_level_state
from tasks.exploration.navigation import _cancel_checkpoint, _frame, run_navigation, run_visual_navigation
from utils.navigation_connection_evidence import record_candidate, record_verified


CONNECTION_STEP_TYPES = {"interact", "lift", "wait_for", "wait", "press"}


def _stable_target(step):
    if step.get("type", "navigate") == "vision_navigate":
        if not step.get("image") or not step.get("expect"):
            raise ValueError("楼层连接的视觉入口需要图片和独立 expect 条件")
    elif step.get("target_space") != "map" or not step.get("map_reference"):
        raise ValueError("跨层导航的入口和最终地图坐标必须绑定 map_reference，target_space 为 map")


def run_level_navigation(game, step, after_segment=None, on_transition_verified=None):
    """连接数据由任务提供；不自动发现楼梯，不复用上一层的方向标定。"""
    if normalize_floor(step.get("target_floor")) is None:
        raise ValueError("已知连接导航必须指定有效 target_floor")
    _stable_target(step)
    connections = step.get("level_connections", [])
    for connection in connections:
        _stable_target(connection["entry"])
        if any(action["type"] not in CONNECTION_STEP_TYPES for action in connection["steps"]):
            raise ValueError("楼层连接只接受 interact/lift/wait_for/wait/press 任务步骤")
    checkpoint = _cancel_checkpoint(game, step)
    observations, segments, evidence_results = [], [], []
    game.last_navigation_result = None

    def stop():
        # 普通导航在自己的 finally 中释放持键；开图前也显式解除移动输入。
        for key in "wasd":
            if game.auto.input_handler.press_key_up(key, pause=False) is False:
                raise RuntimeError("跨层导航释放移动键失败")

    def observe():
        stop()
        checkpoint()
        game._navigation_screen("map")
        try:
            image = _frame(game)
            game.auto.perform_ocr()
            state = read_level_state(image, game.auto.ocr_result)
            state["position_confirmed"] = False
            if state["player_floor"] is None:
                state["status"] = "floor_unconfirmed"
                observations.append(state)
                return state
            actual_floor = state["player_floor"]
            if state["display_floor"] != actual_floor:
                position = floor_label_position(image, game.auto.ocr_result, actual_floor)
                if position is None:
                    state["status"] = "display_floor_mismatch"
                    observations.append(state)
                    return state
                state["display_switch_attempted"] = True
                state["display_switch_position"] = list(position)
                if game.auto.mouse_click(*position) is False:
                    state["status"] = "input_unconfirmed"
                    observations.append(state)
                    return state
                game.wait(.25)
                checkpoint()
                image = _frame(game)
                game.auto.perform_ocr()
                refreshed = read_level_state(image, game.auto.ocr_result)
                refreshed["display_switch_attempted"] = True
                refreshed["display_switch_position"] = list(position)
                refreshed["display_sync"] = {
                    "before": {"player_floor": actual_floor, "display_floor": state["display_floor"]},
                    "label_position": list(position),
                    "after": {"player_floor": refreshed["player_floor"],
                              "display_floor": refreshed["display_floor"]},
                }
                if refreshed["player_floor"] != actual_floor:
                    refreshed["status"] = ("floor_unconfirmed" if refreshed["player_floor"] is None
                                            else "floor_changed_during_display_switch")
                    refreshed["position_confirmed"] = False
                    observations.append(refreshed)
                    return refreshed
                state = refreshed
            problem = level_navigation_status(state, state["player_floor"])
            if problem is None:
                tracker = MapTracker(image, viewport=step.get("viewport"), minimap=step.get("minimap"))
                location = tracker.locate_map(image)
                state["position_confirmed"] = location["status"] == "localized"
                state["status"] = "localized" if state["position_confirmed"] else "position_unconfirmed"
                if state["position_confirmed"]:
                    state["position"] = location["player"]["screen"]
                else:
                    state["reason"] = location.get("reason")
            else:
                state["status"] = problem
            observations.append(state)
            return state
        finally:
            game._navigation_screen("main")

    def navigate(target):
        checkpoint()
        target = dict(target)
        target.pop("level_connections", None)
        if step.get("cancel_file"):
            target["cancel_file"] = step["cancel_file"]
        runner = run_visual_navigation if target.get("type") == "vision_navigate" else run_navigation
        segment = runner(game, target, after_segment=after_segment)
        segments.append(segment)
        status = segment["status"]
        if status in {"input_unconfirmed", "move_unconfirmed", "look_unconfirmed",
                      "backtrack_unconfirmed", "known_path_unconfirmed", "look_restore_unconfirmed"}:
            # 视觉回退的这些状态也可能由拒绝输入产生，不能改记为可重试连接。
            return {"status": "input_unconfirmed"}
        # 非到达结果仍须由协调器重新实测位置和原层，才可换另一入口。
        return {"status": "arrived" if status == "arrived" else "failed"}

    def execute(actions):
        for action in actions:
            checkpoint()
            status = game.execute(action, after_segment=after_segment)
            if status is False or status == "unconfirmed":
                return {"status": "input_unconfirmed"}
            if status == "failed":
                return {"status": "failed"}
        return {"status": "completed"}

    def verify_exit(condition, state):
        checkpoint()
        # observe 已关图，出口条件读主画面，不能使用地图页签或交互返回值。
        return game.condition_visible(condition)

    def evidence_event(event):
        event = dict(event)
        event["scope"] = step.get("connection_evidence_scope", event.get("scope"))
        references = dict(step.get("level_map_references", {}))
        target_floor = normalize_floor(step.get("target_floor"))
        if target_floor and step.get("map_reference"):
            references.setdefault(target_floor, step["map_reference"])
        for edge in connections:
            source = normalize_floor(edge.get("from_floor"))
            entry = edge.get("entry", {})
            if source and entry.get("type", "navigate") == "navigate" and entry.get("map_reference"):
                references.setdefault(source, entry["map_reference"])
        event["map_references"] = references
        return event

    def transition_candidate(event):
        evidence_path = step.get("connection_evidence_path")
        if not evidence_path:
            return
        result = record_candidate(evidence_path, evidence_event(event))
        evidence_results.append(dict(result, status="candidate", to_floor=event["to_floor"],
                                     expected_to_floor=event["expected_to_floor"]))
        if not result["recorded"] and result["reason"] != "duplicate":
            if (event["to_floor"] != event["expected_to_floor"]
                    and result["reason"] == "map_reference_invalid"):
                # An unexpected actual floor stops the route. Without that
                # floor's own reference it cannot become reusable evidence.
                return
            raise ValueError(f"层间连接候选证据未保存：{result['reason']}")

    def transition_verified(event):
        if on_transition_verified is not None:
            on_transition_verified(event)
        evidence_path = step.get("connection_evidence_path")
        if evidence_path:
            result = record_verified(evidence_path, evidence_event(event))
            if not result["recorded"] and result["reason"] != "duplicate":
                raise ValueError(f"层间连接证据未保存：{result['reason']}")

    result = navigate_levels(step, connections, observe=observe, navigate=navigate,
                             execute=execute, verify_exit=verify_exit, stop=stop,
                             on_transition_candidate=transition_candidate,
                             on_transition_verified=transition_verified)
    if result["status"] in {"floor_unconfirmed", "position_unconfirmed"} and observations:
        result["status"] = observations[-1]["status"]
    result.update(target_floor=normalize_floor(step["target_floor"]),
                  level_observations=observations, segments=segments)
    if evidence_results:
        result["connection_evidence_results"] = evidence_results
    game.last_navigation_result = result
    return result
