"""已知跨层连接的有向选路与任务回调协调，不发送游戏输入。"""
import pytest

from utils.navigation_connections import find_level_path, navigate_levels
from utils.navigation_levels import normalize_floor


def connection(identity, source, destination):
    return {"id": identity, "from_floor": source, "to_floor": destination,
            "entry": {"type": "navigate", "target": [120, 80], "target_space": "map",
                      "map_reference": f"maps/{identity}-entry.npz"},
            "steps": [{"type": "interact", "key": "f"}],
            "exit": {"text": f"{identity}独立出口"}}


def ids(path):
    return None if path is None else [edge["id"] for edge in path]


def test_directed_multi_hop_and_explicit_return_edges():
    edges = [connection("up12", "1层", "F2"), connection("up23", "2F", "3层"),
             connection("down32", "3F", "2F"), connection("down21", "2F", "1F")]
    assert ids(find_level_path(edges, "1F", "F3")) == ["up12", "up23"]
    assert ids(find_level_path(edges, 3, 1)) == ["down32", "down21"]
    assert edges[0]["from_floor"] == "1层"  # 不改写任务数据。


def test_connections_are_one_way_and_scoped_to_the_supplied_building():
    first = [connection("up", "B1F", "1F")]
    other = [connection("up", "1F", "2F")]
    assert find_level_path(first, "1F", "B1") is None
    assert find_level_path(first, "地下1层", "2F") is None
    assert ids(find_level_path(other, "1F", "2F")) == ["up"]
    assert find_level_path(other, "1F", "1层") == []


def test_shortest_connection_count_and_failed_edges_allow_a_known_alternative():
    edges = [connection("via2", 1, 2), connection("up23", 2, 3), connection("direct", 1, 3)]
    assert ids(find_level_path(edges, 1, 3)) == ["direct"]
    assert ids(find_level_path(edges, 1, 3, failed={"direct"})) == ["via2", "up23"]
    assert find_level_path(edges, 1, 3, failed={"direct", "up23"}) is None
    assert ids(find_level_path(edges, 1, 3)) == ["direct"]  # 失败集合不泄漏到下轮。


@pytest.mark.parametrize("edges,source,target", [
    ([connection("up", 1, "夹层")], 1, 2),
    ([connection("same-id", 1, 2), connection("same-id", 2, 3)], 1, 3),
    ([connection("up", 1, 2)], None, 2),
])
def test_unknown_floor_or_ambiguous_connection_id_is_a_configuration_error(edges, source, target):
    with pytest.raises(ValueError):
        find_level_path(edges, source, target)


class Building:
    def __init__(self, edges, floor="1F"):
        self.edges = edges
        self.floor = floor
        self.display = floor
        self.position_confirmed = True
        self.exit = None
        self.events = []
        self.outcomes = {}
        self.entry_failures = set()
        self.final_status = "arrived"
        self.final_floor = None

    def observe(self):
        self.events.append(("observe", self.floor))
        return {"player_floor": self.floor, "display_floor": self.display,
                "position_confirmed": self.position_confirmed, "exit": self.exit}

    def navigate(self, step):
        identity = next((edge["id"] for edge in self.edges if step.get("map_reference") ==
                         edge["entry"]["map_reference"]), "target")
        self.events.append(("navigate", identity, step["target_floor"]))
        if identity == "target":
            if self.final_floor is not None:
                self.floor = self.final_floor
            return {"status": self.final_status}
        return {"status": "failed" if identity in self.entry_failures else "arrived"}

    def execute(self, steps):
        edge = next(edge for edge in self.edges if edge["steps"] is steps)
        self.events.append(("execute", edge["id"]))
        status, floor, exit_seen = self.outcomes.get(
            edge["id"], ("completed", edge["to_floor"], edge["exit"]["text"]))
        self.floor, self.exit = floor, exit_seen
        return {"status": status}

    def verify_exit(self, condition, state):
        self.events.append(("exit", condition["text"]))
        return state["exit"] == condition["text"]

    def stop(self):
        self.events.append(("stop",))

    def run(self, target_floor, **callbacks):
        target = {"type": "navigate", "target_floor": target_floor, "target": [310, 220],
                  "target_space": "map", "map_reference": "maps/final.npz"}
        hooks = dict(observe=self.observe, navigate=self.navigate, execute=self.execute,
                     verify_exit=self.verify_exit, stop=self.stop)
        hooks.update(callbacks)
        return navigate_levels(target, self.edges, **hooks)


def actions(building):
    return [event for event in building.events if event[0] in ("navigate", "execute", "exit")]


def test_multi_level_execution_requires_each_exit_before_next_navigation_and_final_target():
    building = Building([connection("up12", "1层", "2层"), connection("up23", "F2", "3F")])
    result = building.run("3层")
    assert result["status"] == "arrived"
    assert result["player_floor"] == "3F"
    assert result["completed_connections"] == ["up12", "up23"]
    assert actions(building) == [
        ("navigate", "up12", "1F"), ("execute", "up12"), ("exit", "up12独立出口"),
        ("navigate", "up23", "2F"), ("execute", "up23"), ("exit", "up23独立出口"),
        ("navigate", "target", "3F")]
    assert building.events[-1] == ("stop",)


def test_verified_transition_callback_receives_confirmed_one_way_evidence_only():
    building = Building([connection("up", 1, 2)])
    events = []
    result = building.run("2F", on_transition_verified=events.append)
    assert result["status"] == "arrived"
    assert len(events) == 1
    event = events[0]
    assert (event["from_floor"], event["to_floor"]) == ("1F", "2F")
    assert event["before"]["position_confirmed"] is True
    assert event["after"]["player_floor"] == "2F"
    assert event["action"] == {"status": "completed", "input_confirmed": True}
    assert event["exit_confirmed"] is True
    assert event["scope"] is None  # No inferred building identity.

    failed = Building([connection("up", 1, 2)])
    failed.outcomes["up"] = ("completed", "2F", "wrong exit")
    events.clear()
    assert failed.run("2F", on_transition_verified=events.append)["status"] == "exit_unconfirmed"
    assert events == []


def test_transition_candidate_is_emitted_only_after_confirmed_actual_floor_change():
    building = Building([connection("up", 1, 2)])
    building.outcomes["up"] = ("completed", "2F", "wrong exit")
    candidates, verified = [], []
    result = building.run("2F", on_transition_candidate=candidates.append,
                          on_transition_verified=verified.append)
    assert result["status"] == "exit_unconfirmed"
    assert len(candidates) == 1
    assert candidates[0]["before"]["player_floor"] == "1F"
    assert candidates[0]["after"]["player_floor"] == "2F"
    assert candidates[0]["exit_confirmed"] is None
    assert verified == []

    stayed = Building([connection("up", 1, 2)])
    stayed.outcomes["up"] = ("completed", "1F", None)
    candidates.clear()
    stayed.run("2F", on_transition_candidate=candidates.append)
    assert candidates == []


def test_unexpected_but_confirmed_floor_change_is_only_a_candidate():
    building = Building([connection("up", 1, 2)])
    building.outcomes["up"] = ("completed", "3F", "unexpected exit")
    candidates, verified = [], []

    result = building.run("2F", on_transition_candidate=candidates.append,
                          on_transition_verified=verified.append)

    assert result["status"] == "transition_unconfirmed"
    assert result["player_floor"] == "3F"
    assert len(candidates) == 1
    assert candidates[0]["before"]["player_floor"] == "1F"
    assert candidates[0]["after"]["player_floor"] == "3F"
    assert candidates[0]["to_floor"] == "3F"
    assert candidates[0]["expected_to_floor"] == "2F"
    assert candidates[0]["exit_confirmed"] is None
    assert verified == []
    assert actions(building) == [("navigate", "up", "1F"), ("execute", "up")]


def test_same_floor_still_requires_final_navigation_and_independent_arrival():
    building = Building([], "2层")
    building.final_status = "failed"
    result = building.run("2F")
    assert result["status"] == "target_navigation_failed"
    assert actions(building) == [("navigate", "target", "2F")]
    assert result["completed_connections"] == []


@pytest.mark.parametrize("failure", ["entry", "interaction", "display-only"])
def test_failure_can_reselect_only_after_confirming_the_player_stayed_on_source_floor(failure):
    building = Building([connection("first", 1, 2), connection("alternate", 1, 2)])
    if failure == "entry":
        building.entry_failures.add("first")
    else:
        building.outcomes["first"] = ("failed" if failure == "interaction" else "completed", "1F", None)
        building.display = "2F"  # 切地图页不等于角色换层。
    result = building.run(2)
    assert result["status"] == "arrived"
    assert result["failed_connections"] == ["first"]
    assert result["completed_connections"] == ["alternate"]
    assert ("navigate", "alternate", "1F") in actions(building)


def test_no_working_connection_returns_no_path_without_running_final_navigation():
    building = Building([connection("only", 1, 2)])
    building.outcomes["only"] = ("completed", "1F", "only独立出口")
    result = building.run(2)
    assert result["status"] == "no_level_path"
    assert result["player_floor"] == "1F"
    assert result["failed_connections"] == ["only"]
    assert not any(event[:2] == ("navigate", "target") for event in building.events)


@pytest.mark.parametrize("outcome,expected", [
    (("completed", "2F", "别处"), "exit_unconfirmed"),
    (("failed", "2F", "up独立出口"), "transition_unconfirmed"),
    (("completed", "3F", "up独立出口"), "transition_unconfirmed"),
])
def test_changed_floor_or_claimed_success_cannot_bypass_independent_exit_confirmation(outcome, expected):
    building = Building([connection("up", 1, 2), connection("alternate", 1, 2)])
    building.outcomes["up"] = outcome
    result = building.run(2)
    assert result["status"] == expected
    assert result["player_floor"] == normalize_floor(outcome[1])
    assert result["completed_connections"] == []
    assert not any(event[:2] in (("navigate", "target"), ("navigate", "alternate"))
                   for event in building.events)


@pytest.mark.parametrize("floor,confirmed,expected", [
    (None, True, "floor_unconfirmed"), ("1F", False, "position_unconfirmed"),
])
def test_unknown_start_floor_or_position_stops_before_input(floor, confirmed, expected):
    building = Building([connection("up", 1, 2)], floor)
    building.position_confirmed = confirmed
    result = building.run(2)
    assert result["status"] == expected
    assert actions(building) == []


def test_post_transition_position_loss_stops_instead_of_trying_another_entrance():
    building = Building([connection("up", 1, 2), connection("alternate", 1, 2)])

    def execute(steps):
        building.position_confirmed = False
        return {"status": "failed"}

    result = building.run(2, execute=execute)
    assert result["status"] == "position_unconfirmed"
    assert actions(building) == [("navigate", "up", "1F")]


@pytest.mark.parametrize("stage", ["entry", "transition", "target"])
def test_unconfirmed_input_stops_and_does_not_report_the_old_position_as_current(stage):
    building = Building([connection("up", 1, 2)], "2F" if stage == "target" else "1F")
    callbacks = ({"execute": lambda steps: {"status": "input_unconfirmed"}} if stage == "transition"
                 else {"navigate": lambda step: {"status": "input_unconfirmed"}})
    result = building.run(2, **callbacks)
    assert result["status"] == "input_unconfirmed"
    assert result["player_floor"] is None
    assert result["last_observed_floor"] == ("2F" if stage == "target" else "1F")
    assert result["position_confirmed"] is False
    assert result["failed_connections"] == []
    assert building.events[-1] == ("stop",)


def test_final_2d_arrival_on_the_wrong_actual_floor_is_not_arrived():
    building = Building([], "2F")
    building.final_floor = "1F"
    result = building.run(2)
    assert result["status"] == "target_floor_mismatch"
    assert result["player_floor"] == "1F"


def test_callback_exception_is_not_reclassified_as_a_retryable_connection_failure():
    building = Building([connection("up", 1, 2), connection("alternate", 1, 2)])

    def execute(steps):
        raise RuntimeError("任务取消：不应按文本猜测重试")

    with pytest.raises(RuntimeError, match="任务取消"):
        building.run(2, execute=execute)
    assert building.events[-1] == ("stop",)
    assert not any(event[:2] == ("navigate", "alternate") for event in building.events)
