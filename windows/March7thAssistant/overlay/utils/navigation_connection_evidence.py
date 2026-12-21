"""Persist independently verified directed navigation transitions.

This evidence store is deliberately separate from executable task routes. A
transition is recorded only after both endpoint observations, the input
result, and an independent exit condition are confirmed.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from utils.navigation_levels import normalize_floor


def observation_node(observation):
    """Return a stable floor/region node id, or ``None`` when it is unknown."""
    if not isinstance(observation, dict):
        return None
    # 同一地图层标可包含多个已确认区域，明确区域不能被层标折叠。
    region = observation.get("region_id")
    if not isinstance(region, str) or not region.strip():
        explicit = observation.get("node_id")
        if isinstance(explicit, str) and explicit.strip().startswith("region:"):
            region = explicit.strip().removeprefix("region:")
    if isinstance(region, str) and region.strip():
        return f"region:{region.strip()}"
    floor = normalize_floor(observation.get("player_floor"))
    if floor is not None:
        return f"floor:{floor}"
    return None


def _verify_endpoints(before, action, after):
    if not isinstance(before, dict) or before.get("position_confirmed") is not True:
        return False, "before_position_unconfirmed"
    if not isinstance(after, dict) or after.get("position_confirmed") is not True:
        return False, "after_position_unconfirmed"
    if not isinstance(action, dict) or action.get("status") != "completed":
        return False, "input_unconfirmed"
    if action.get("input_confirmed") is not True:
        return False, "input_unconfirmed"
    source, destination = observation_node(before), observation_node(after)
    if source is None or destination is None:
        return False, "node_unconfirmed"
    if source == destination:
        return False, "node_unchanged"
    return True, "verified"


def verify_transition(before, action, after, exit_confirmed):
    """Validate the minimum evidence needed to promote a transition."""
    if exit_confirmed is not True:
        return False, "exit_unconfirmed"
    return _verify_endpoints(before, action, after)


def _node_record(node_id, observation):
    floor = normalize_floor((observation or {}).get("player_floor"))
    if node_id.startswith("floor:"):
        return {"id": node_id, "kind": "floor", "label": floor,
                "height_label": floor, "height_relation": "labelled"}
    # 保留实际层标，不据此推断两个区域的高低关系。
    return {"id": node_id, "kind": "region", "label": floor,
            "height_label": floor, "height_relation": "unknown"}


def _reference_identity(path):
    path = Path(path).resolve()
    if not path.is_file():
        return None
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _connection_id(event, source, destination):
    identity = event.get("task_connection_id") or event.get("id") or event.get("connection_id")
    payload = json.dumps([identity, source, destination],
                         ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _write_store(path, store):
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                     dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(store, output, ensure_ascii=False, indent=2, sort_keys=True)
            output.write("\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _record_transition(store_path, event, status):
    """Atomically add or promote one directed transition evidence record."""
    if status not in {"candidate", "verified"}:
        return {"recorded": False, "reason": "status_invalid"}

    if not isinstance(event, dict):
        return {"recorded": False, "reason": "event_invalid"}
    exit_evidence = event.get("exit_confirmed")
    if status == "verified" and exit_evidence is not True:
        return {"recorded": False, "reason": "exit_unconfirmed"}
    valid, reason = _verify_endpoints(event.get("before"), event.get("action"),
                                      event.get("after"))
    if not valid:
        return {"recorded": False, "reason": reason}
    scope = event.get("scope")
    if not isinstance(scope, str) or not scope.strip():
        return {"recorded": False, "reason": "scope_missing"}
    source = observation_node(event["before"])
    destination = observation_node(event["after"])
    references = event.get("map_references")
    if not isinstance(references, dict):
        return {"recorded": False, "reason": "map_references_missing"}
    endpoint_references = {}
    for node in (source, destination):
        label = node.removeprefix("floor:") if node.startswith("floor:") else node
        reference = _reference_identity(references.get(label)) if references.get(label) else None
        if reference is None:
            return {"recorded": False, "reason": "map_reference_invalid"}
        endpoint_references[node] = reference
    entry = event.get("entry")
    if isinstance(entry, dict) and entry.get("type", "navigate") == "navigate":
        entry_reference = _reference_identity(entry.get("map_reference", ""))
        if entry_reference != endpoint_references[source]:
            return {"recorded": False, "reason": "entry_map_reference_mismatch"}
    connection_id = _connection_id(event, source, destination)
    path = Path(store_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            store = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"recorded": False, "reason": "store_invalid"}
    else:
        store = {"schema": 1, "scope": scope, "nodes": {},
                 "connections": [], "observations": []}
    if (not isinstance(store, dict) or store.get("schema") != 1
            or not isinstance(store.get("nodes"), dict)
            or not isinstance(store.get("connections"), list)
            or any(not isinstance(item, dict) for item in store["connections"])):
        return {"recorded": False, "reason": "store_invalid"}
    if store.get("scope") != scope:
        return {"recorded": False, "reason": "store_scope_mismatch"}
    store.setdefault("nodes", {})
    store.setdefault("connections", [])
    store.setdefault("observations", [])
    store["nodes"].setdefault(source, _node_record(source, event["before"]))
    store["nodes"].setdefault(destination, _node_record(destination, event["after"]))
    record = {
        "id": connection_id,
        "status": status,
        "from": source,
        "to": destination,
        "expected_to_floor": normalize_floor(event.get("expected_to_floor")),
        "directed": True,
        "task_connection_id": event.get("task_connection_id", event.get("id")),
        "entry": event.get("entry"),
        "steps": event.get("steps", []),
        "exit": event.get("exit"),
        "evidence": {
            "before": event["before"],
            "action": event["action"],
            "after": event["after"],
            "exit_confirmed": True if status == "verified" else event.get("exit_confirmed"),
            "map_references": endpoint_references,
        },
    }
    existing = next((item for item in store["connections"] if item.get("id") == connection_id), None)
    if existing is not None:
        if status == "verified" and existing.get("status") == "candidate":
            existing.update(record)
            _write_store(path, store)
            return {"recorded": True, "promoted": True, "id": connection_id,
                    "from": source, "to": destination}
        return {"recorded": False, "reason": "duplicate", "id": connection_id}
    store["connections"].append(record)
    _write_store(path, store)
    return {"recorded": True, "id": connection_id, "from": source, "to": destination}


def record_candidate(store_path, event):
    """Save a confirmed directed floor change whose independent exit is pending."""
    if not isinstance(event, dict) or event.get("exit_confirmed") is True:
        return {"recorded": False, "reason": "candidate_invalid"}
    return _record_transition(store_path, event, "candidate")


def record_verified(store_path, event):
    """Save, or promote, a transition after independent exit confirmation."""
    return _record_transition(store_path, event, "verified")


def load_verified_connections(store_path, scope, map_references=None):
    """Load previously verified labelled-floor edges for one exact scope.

    Unlabelled region evidence stays available in the store but is not exposed
    to the floor-only route planner. Every returned edge is still re-observed
    and exit-checked by ``navigate_levels`` before use.
    """
    path = Path(store_path)
    if not path.exists():
        return []
    try:
        store = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("连接证据存储无法读取") from exc
    if (not isinstance(store, dict) or store.get("schema") != 1
            or not isinstance(store.get("nodes"), dict)
            or not isinstance(store.get("connections"), list)
            or any(not isinstance(item, dict) for item in store["connections"])):
        raise ValueError("连接证据存储格式错误")
    if store.get("scope") != scope:
        raise ValueError("连接证据 scope 与路线地区不匹配")
    map_references = map_references or {}
    result = []
    for item in store["connections"]:
        if item.get("status") != "verified" or item.get("directed") is not True:
            continue
        source, destination = item.get("from"), item.get("to")
        if not (isinstance(source, str) and source.startswith("floor:")
                and isinstance(destination, str) and destination.startswith("floor:")):
            continue
        entry, steps, exit_condition = item.get("entry"), item.get("steps"), item.get("exit")
        if (not isinstance(item.get("id"), str) or not item["id"]
                or not isinstance(entry, dict) or not isinstance(steps, list)
                or exit_condition is None):
            continue
        entry_type = entry.get("type", "navigate")
        asset = entry.get("map_reference") if entry_type == "navigate" else entry.get("image")
        if not isinstance(asset, str) or not Path(asset).is_file():
            continue
        evidence = item.get("evidence")
        if not isinstance(evidence, dict):
            continue
        recorded_references = evidence.get("map_references", {})
        if not isinstance(recorded_references, dict):
            continue
        endpoint_nodes = (source, destination)
        stored_refs = tuple(recorded_references.get(node) for node in endpoint_nodes)
        requested_refs = tuple(_reference_identity(map_references.get(
            node.removeprefix("floor:") if node.startswith("floor:") else node)) for node in endpoint_nodes)
        if (any(reference is None for reference in stored_refs)
                or any(reference is None for reference in requested_refs)
                or stored_refs != requested_refs):
            continue
        if entry_type == "navigate" and _reference_identity(asset) != stored_refs[0]:
            continue
        result.append({"id": item["id"], "from_floor": source.removeprefix("floor:"),
                       "to_floor": destination.removeprefix("floor:"), "entry": entry,
                       "steps": steps, "exit": exit_condition, "scope": scope,
                       "task_connection_id": item.get("task_connection_id")})
    return result
