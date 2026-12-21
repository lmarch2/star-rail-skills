import json
from pathlib import Path

from utils.navigation_connection_evidence import (
    load_verified_connections, observation_node, record_candidate, record_verified, verify_transition,
)
from utils.treasure_route import load_route


def observation(node, position=True):
    value = {"position_confirmed": position}
    if node.startswith("floor:"):
        value["player_floor"] = node.split(":", 1)[1]
    else:
        value["region_id"] = node.split(":", 1)[1]
    return value


def event(tmp_path, source="floor:1F", destination="floor:2F", **changes):
    source_reference = tmp_path / f"{source.replace(':', '-')}.npz"
    destination_reference = tmp_path / f"{destination.replace(':', '-')}.npz"
    source_reference.touch(exist_ok=True)
    destination_reference.touch(exist_ok=True)
    value = {"scope": "测试建筑", "id": "lift", "entry": {"target": [1, 2]},
             "steps": [{"type": "interact", "key": "f"}],
             "exit": {"text": "出口"}, "before": observation(source),
             "action": {"status": "completed", "input_confirmed": True},
             "after": observation(destination), "exit_confirmed": True,
             "map_references": {source.removeprefix("floor:"): str(source_reference),
                                destination.removeprefix("floor:"): str(destination_reference)}}
    value["entry"].update(type="navigate", target_space="map",
                          map_reference=str(source_reference))
    value.update(changes)
    return value


def test_map_display_switch_does_not_create_transition():
    before = {**observation("floor:1F"), "display_floor": "1F"}
    after = {**observation("floor:1F"), "display_floor": "2F"}
    assert observation_node(before) == observation_node(after) == "floor:1F"
    assert verify_transition(before, {"status": "completed", "input_confirmed": True},
                             after, True) == (False, "node_unchanged")


def test_verified_transition_persists_directed_edge_and_deduplicates(tmp_path):
    path = tmp_path / "connections.json"
    first = record_verified(path, event(tmp_path))
    duplicate = record_verified(path, event(tmp_path))
    assert first["recorded"] is True
    assert duplicate["reason"] == "duplicate"
    store = json.loads(path.read_text(encoding="utf-8"))
    assert len(store["connections"]) == 1
    assert store["connections"][0]["status"] == "verified"
    assert store["connections"][0]["from"] == "floor:1F"
    assert store["connections"][0]["to"] == "floor:2F"
    assert store["connections"][0]["directed"] is True
    assert store["nodes"]["floor:2F"]["kind"] == "floor"


def test_unlabelled_region_is_stored_without_fake_floor_and_reverse_is_separate(tmp_path):
    path = tmp_path / "connections.json"
    result = record_verified(path, event(tmp_path, "region:mezzanine", "floor:2F"))
    assert result["recorded"] is True
    store = json.loads(path.read_text(encoding="utf-8"))
    assert store["nodes"]["region:mezzanine"]["kind"] == "region"
    assert store["nodes"]["region:mezzanine"]["height_label"] is None
    reverse = record_verified(path, event(tmp_path, "floor:2F", "region:mezzanine"))
    assert reverse["recorded"] is True
    assert len(json.loads(path.read_text(encoding="utf-8"))["connections"]) == 2


def test_floor_node_id_cannot_become_region_without_actual_floor(tmp_path):
    path = tmp_path / "connections.json"
    item = event(tmp_path)
    item["before"] = {"node_id": "floor:1F", "position_confirmed": True}
    assert record_verified(path, item)["reason"] == "node_unconfirmed"


def test_distinct_regions_on_the_same_floor_keep_directed_transition_evidence(tmp_path):
    path = tmp_path / "connections.json"
    item = event(tmp_path, "region:lower-platform", "region:upper-platform")
    item["before"]["player_floor"] = "1F"
    item["after"] = {"node_id": "region:upper-platform", "player_floor": "1F",
                     "position_confirmed": True}
    assert record_verified(path, item)["recorded"] is True
    assert record_verified(path, item)["reason"] == "duplicate"
    store = json.loads(path.read_text(encoding="utf-8"))
    assert len(store["connections"]) == 1
    assert (store["connections"][0]["from"], store["connections"][0]["to"]) == (
        "region:lower-platform", "region:upper-platform")
    assert set(store["nodes"]) == {"region:lower-platform", "region:upper-platform"}
    for node in store["nodes"].values():
        assert node["kind"] == "region"
        assert node["label"] == node["height_label"] == "1F"
        assert node["height_relation"] == "unknown"
    assert load_verified_connections(path, item["scope"], item["map_references"]) == []

    reverse = event(tmp_path, "region:upper-platform", "region:lower-platform")
    reverse["before"]["player_floor"] = reverse["after"]["player_floor"] = "1F"
    assert record_verified(path, reverse)["recorded"] is True
    store = json.loads(path.read_text(encoding="utf-8"))
    assert len(store["connections"]) == 2
    assert (store["connections"][1]["from"], store["connections"][1]["to"]) == (
        "region:upper-platform", "region:lower-platform")


def test_corrupt_store_is_rejected_without_overwriting(tmp_path):
    path = tmp_path / "connections.json"
    for corrupt in ([], {"schema": 1, "scope": "测试建筑", "nodes": [], "connections": {}}):
        path.write_text(json.dumps(corrupt), encoding="utf-8")
        assert record_verified(path, event(tmp_path))["reason"] == "store_invalid"
        assert json.loads(path.read_text(encoding="utf-8")) == corrupt


def test_only_verified_labelled_edges_load_for_the_exact_scope(tmp_path):
    path = tmp_path / "connections.json"
    record_verified(path, event(tmp_path))
    record_verified(path, event(tmp_path, "region:mezzanine", "floor:2F", id="mezzanine"))
    store = json.loads(path.read_text(encoding="utf-8"))
    store["connections"].append({**store["connections"][0], "id": "candidate", "status": "candidate"})
    path.write_text(json.dumps(store), encoding="utf-8")
    map_references = {"1F": str(tmp_path / "floor-1F.npz"),
                      "2F": str(tmp_path / "floor-2F.npz")}
    edges = load_verified_connections(path, "测试建筑", map_references)
    assert len(edges) == 1
    assert (edges[0]["from_floor"], edges[0]["to_floor"]) == ("1F", "2F")
    assert edges[0]["scope"] == "测试建筑"
    replay = event(tmp_path, id=edges[0]["id"])
    replay["task_connection_id"] = edges[0]["task_connection_id"]
    assert record_verified(path, replay)["reason"] == "duplicate"
    assert len(json.loads(path.read_text(encoding="utf-8"))["connections"]) == 3
    wrong_destination = tmp_path / "other-floor.npz"
    wrong_destination.touch()
    assert load_verified_connections(path, "测试建筑", {"1F": map_references["1F"],
                                                         "2F": str(wrong_destination)}) == []
    import pytest
    with pytest.raises(ValueError, match="scope"):
        load_verified_connections(path, "另一个建筑", map_references)


def test_replaced_map_reference_content_invalidates_saved_edge(tmp_path):
    path = tmp_path / "connections.json"
    item = event(tmp_path)
    references = item["map_references"]
    assert record_verified(path, item)["recorded"] is True
    Path(references["2F"]).write_bytes(b"replaced map")
    assert load_verified_connections(path, "测试建筑", references) == []


def test_candidate_is_auditable_and_promotes_without_becoming_a_reverse_edge(tmp_path):
    path = tmp_path / "connections.json"
    item = event(tmp_path, id="lift")
    item["exit_confirmed"] = None
    candidate = record_candidate(path, item)
    assert candidate["recorded"] is True
    store = json.loads(path.read_text(encoding="utf-8"))
    assert store["connections"][0]["status"] == "candidate"
    assert store["connections"][0]["evidence"]["exit_confirmed"] is None
    assert load_verified_connections(path, "测试建筑", item["map_references"]) == []
    promoted = record_verified(path, {**item, "exit_confirmed": True})
    assert promoted["promoted"] is True
    store = json.loads(path.read_text(encoding="utf-8"))
    assert len(store["connections"]) == 1
    assert store["connections"][0]["status"] == "verified"


def test_unknown_position_input_or_exit_never_persists(tmp_path):
    path = tmp_path / "connections.json"
    for changes in (
        {"before": observation("floor:1F", False)},
        {"action": {"status": "unknown"}},
        {"action": {"status": "completed"}},
        {"exit_confirmed": None},
        {"after": observation("floor:2F", False)},
    ):
        assert record_verified(path, event(tmp_path, **changes))["recorded"] is False
    assert not path.exists()


def test_route_resolves_optional_evidence_path_and_scope(tmp_path):
    reference = tmp_path / "map.npz"
    reference.write_bytes(b"map")
    destination_reference = tmp_path / "destination-map.npz"
    destination_reference.write_bytes(b"map2")
    route_file = tmp_path / "route.json"
    route_file.write_text(json.dumps({
        "schema": 1, "name": "证据", "region": "测试建筑",
        "chests": [{"id": "goal", "steps": [{
            "type": "navigate", "target": [1, 2], "target_space": "map",
            "map_reference": "destination-map.npz", "target_floor": "2F",
            "connection_evidence_path": "state/connections.json",
            "connection_evidence_scope": "测试建筑/影院/路径A",
            "level_map_references": {"1F": "map.npz", "2F": "destination-map.npz"},
        }]}]
    }), encoding="utf-8")
    loaded = load_route(route_file)["chests"][0]["steps"][0]
    assert loaded["scope"] == "测试建筑"
    assert loaded["connection_evidence_path"] == str((tmp_path / "state/connections.json").resolve())
    assert loaded["connection_evidence_scope"] == "测试建筑/影院/路径A"
    evidence = event(tmp_path)
    evidence["scope"] = "测试建筑/影院/路径A"
    evidence["entry"] = {"type": "navigate", "target": [1, 2], "target_space": "map",
                          "map_reference": str(reference)}
    evidence["map_references"] = {"1F": str(reference), "2F": str(destination_reference)}
    evidence["steps"] = [{"type": "press", "key": "f", "seconds": .1}]
    assert record_verified(tmp_path / "state/connections.json", evidence)["recorded"] is True
    loaded = load_route(route_file)["chests"][0]["steps"][0]
    assert len(loaded["level_connections"]) == 1
    assert loaded["level_connections"][0]["task_connection_id"] == "lift"

    wrong_scope = json.loads(route_file.read_text(encoding="utf-8"))
    wrong_scope["chests"][0]["steps"][0]["connection_evidence_scope"] = "其他建筑/影院/路径A"
    route_file.write_text(json.dumps(wrong_scope), encoding="utf-8")
    import pytest
    with pytest.raises(ValueError, match="scope"):
        load_route(route_file)


def test_missing_entry_asset_is_not_reused(tmp_path):
    path = tmp_path / "connections.json"
    item = event(tmp_path)
    assert record_verified(path, item)["recorded"] is True
    store = json.loads(path.read_text(encoding="utf-8"))
    store["connections"][0]["entry"]["map_reference"] = str(tmp_path / "gone.npz")
    path.write_text(json.dumps(store), encoding="utf-8")
    assert load_verified_connections(path, "测试建筑", item["map_references"]) == []
