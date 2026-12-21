"""同一建筑内任务提供的有向楼层连接；不自动发现楼梯或反用连接。"""
from collections import deque

from utils.navigation_levels import normalize_floor


def _connections(connections):
    normalized = []
    ids = set()
    for connection in connections:
        source = normalize_floor(connection["from_floor"])
        target = normalize_floor(connection["to_floor"])
        identity = connection["id"]
        if source is None or target is None:
            raise ValueError("连接的起止楼层必须可识别")
        if not isinstance(identity, str) or not identity or identity in ids:
            raise ValueError("楼层连接 id 必须是非空且不重复的字符串")
        ids.add(identity)
        normalized.append(dict(connection, from_floor=source, to_floor=target))
    return normalized


def find_level_path(connections, from_floor, target_floor, failed=()):
    """返回最少换层的有向连接列表；同层为 []，无路为 None。

    connections 只代表本次调用的建筑，failed 只排除本轮失败连接。
    同层不代表已到目的地，调用方仍须执行最终点位导航。
    """
    source, target = normalize_floor(from_floor), normalize_floor(target_floor)
    if source is None or target is None:
        raise ValueError("选路需要明确的实际层和目标层")
    edges = _connections(connections)
    excluded = set(failed)
    pending = deque([(source, [])])
    visited = {source}
    while pending:
        floor, path = pending.popleft()
        if floor == target:
            return path
        for edge in edges:
            following = edge["to_floor"]
            if edge["from_floor"] != floor or edge["id"] in excluded or following in visited:
                continue
            visited.add(following)
            pending.append((following, path + [edge]))
    return None


def navigate_levels(target, connections, *, observe, navigate, execute, verify_exit,
                    stop=lambda: None, on_transition_candidate=None,
                    on_transition_verified=None):
    """按已知连接换层，随后调用普通导航到最终点位。

    target 是含 target_floor 的导航步骤。每条连接为
    {id, from_floor, to_floor, entry, steps, exit}；entry 应绑定 map_reference
    的地图坐标或带独立 expect 的地标，不能持久复用一次截图的屏幕比例坐标。

    observe() -> {player_floor, position_confirmed, ...}，只提供实际层，不能用显示层代替；
    navigate(step) -> {status: arrived/failed/input_unconfirmed}；
    execute(steps) -> {status: completed/failed/input_unconfirmed}；
    verify_exit(condition, observation) -> True/False/None，须独立确认连接出口。
    回调负责自己的暂停检查；异常原样抛出，并释放按键。

    只有失败后重新确认仍在原层，才排除连接重选。未确认输入/位置，或换层
    后出口未确认，均停止。player_floor 为当前可靠观测，动作后尚无新观测时
    为 None；last_observed_floor 保留最后实测层，不将预测当作当前层。
    """
    target_floor = normalize_floor(target.get("target_floor"))
    if target_floor is None:
        raise ValueError("跨层导航必须指定有效 target_floor")
    edges = _connections(connections)
    for edge in edges:
        # 在发出输入前检查任务提供了完整连接，不引入新的交互步骤类型。
        if not isinstance(edge["entry"], dict) or not isinstance(edge["steps"], list) or edge["exit"] is None:
            raise ValueError("楼层连接需要 entry 导航步骤、steps 交互列表和独立 exit 条件")
    state = {"player_floor": None, "position_confirmed": False}
    last_floor = None
    failed, completed, trace = [], [], []

    def result(status):
        return {"status": status, "player_floor": state["player_floor"],
                "position_confirmed": state.get("position_confirmed") is True,
                "last_observed_floor": last_floor, "failed_connections": list(failed),
                "completed_connections": list(completed), "trace": trace}

    def read():
        nonlocal state, last_floor
        stop()
        state = dict(observe())
        state["player_floor"] = normalize_floor(state.get("player_floor"))
        if state["player_floor"] is not None:
            last_floor = state["player_floor"]
        trace.append({"event": "observe", "player_floor": state["player_floor"],
                      "position_confirmed": state.get("position_confirmed") is True})
        if state["player_floor"] is None:
            return "floor_unconfirmed"
        if state.get("status") in {"input_unconfirmed", "display_floor_mismatch",
                                    "floor_changed_during_display_switch"}:
            return state["status"]
        if state.get("position_confirmed") is not True:
            return "position_unconfirmed"
        return None

    def act(callback, argument, allowed, event, connection=None):
        nonlocal state
        state = {"player_floor": None, "position_confirmed": False}
        status = callback(argument)["status"]
        stop()
        trace.append({"event": event, "connection": connection, "status": status})
        if status not in allowed:
            raise ValueError(f"{event} 回调未提供约定状态：{status}")
        return status

    try:
        problem = read()
        if problem:
            return result(problem)
        while state["player_floor"] != target_floor:
            path = find_level_path(edges, state["player_floor"], target_floor, failed)
            if path is None:
                return result("no_level_path")
            edge = path[0]
            source, destination, identity = edge["from_floor"], edge["to_floor"], edge["id"]
            status = act(navigate, dict(edge["entry"], target_floor=source),
                         ("arrived", "failed", "input_unconfirmed"), "entry", identity)
            if status == "input_unconfirmed":
                return result(status)
            problem = read()
            if problem:
                return result(problem)
            if state["player_floor"] != source:
                return result("entry_floor_mismatch")
            if status == "failed":
                failed.append(identity)
                continue
            before_transition = dict(state)
            status = act(execute, edge["steps"], ("completed", "failed", "input_unconfirmed"),
                         "transition", identity)
            if status == "input_unconfirmed":
                return result(status)
            problem = read()
            if problem:
                return result(problem)
            if state["player_floor"] == source:
                failed.append(identity)
                continue
            if status != "completed":
                return result("transition_unconfirmed")
            transition_event = {
                "id": identity,
                "task_connection_id": edge.get("task_connection_id"),
                "scope": edge.get("scope", target.get("scope")),
                "from_floor": source,
                # Preserve the observed destination, even if it differs from
                # the route's expected floor. A candidate records evidence;
                # it never makes the unexpected edge executable.
                "to_floor": state["player_floor"],
                "expected_to_floor": destination,
                "entry": edge["entry"],
                "steps": edge["steps"],
                "exit": edge["exit"],
                "before": before_transition,
                "action": {"status": status, "input_confirmed": True},
                "after": dict(state),
                "exit_confirmed": None,
            }
            if on_transition_candidate is not None:
                on_transition_candidate(dict(transition_event))
            if state["player_floor"] != destination:
                return result("transition_unconfirmed")
            exit_confirmed = verify_exit(edge["exit"], state)
            trace.append({"event": "exit", "connection": identity,
                          "confirmed": exit_confirmed is True})
            if exit_confirmed is not True:
                return result("exit_unconfirmed")
            if on_transition_verified is not None:
                transition_event["exit_confirmed"] = True
                on_transition_verified(transition_event)
            completed.append(identity)

        status = act(navigate, dict(target, target_floor=target_floor),
                     ("arrived", "failed", "input_unconfirmed"), "target")
        if status == "input_unconfirmed":
            return result(status)
        problem = read()
        if problem:
            return result(problem)
        if state["player_floor"] != target_floor:
            return result("target_floor_mismatch")
        return result("arrived" if status == "arrived" else "target_navigation_failed")
    finally:
        stop()
