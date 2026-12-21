"""普通宝箱的固定路线与执行结果；不依赖游戏、OCR 或 GUI。"""
import json
import math
import time
from functools import lru_cache
from pathlib import Path


def _duration(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("步骤时长必须是大于零的有限数值")
    return seconds


def _point(value):
    if len(value) != 2 or any(not isinstance(v, (int, float)) or not math.isfinite(v)
                              or not 0 <= v <= 1 for v in value):
        raise ValueError("位置须为归一化的 [x, y]，各坐标在 0 到 1 之间")
    return tuple(value)


def _crop(crop):
    if (len(crop) != 4 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in crop)
            or min(crop) < 0 or crop[2] <= 0 or crop[3] <= 0
            or crop[0] + crop[2] > 1 or crop[1] + crop[3] > 1):
        raise ValueError("截图区域须为归一化的 [左, 上, 宽, 高]")
    return tuple(crop)


def _template(data, root):
    path = (root / data["image"]).resolve()
    if not path.is_file():
        raise ValueError(f"缺少路线截图素材：{path}")
    return {"image": str(path), "crop": _crop(data.get("crop", [0, 0, 1, 1]))}


def _condition(data, root):
    if ("image" in data) == ("text" in data):
        raise ValueError("状态条件须指定 image 或精确 text 之一")
    if "image" in data:
        return _template(data, root)
    if not isinstance(data["text"], str) or not data["text"].strip():
        raise ValueError("状态文字不能为空")
    return {"text": data["text"], "crop": _crop(data.get("crop", [0, 0, 1, 1]))}


@lru_cache(maxsize=4)
def _fhoe_asset_index(fhoe_root):
    root = Path(fhoe_root)
    priority = {"webp": 0, "png": 1, "jpg": 2, "jpeg": 3}
    index = {}
    for path in root.joinpath("picture").rglob("*"):
        if path.is_file():
            stem = path.stem.lower()
            if stem not in index or priority.get(path.suffix.lower().lstrip('.'), 9) < priority.get(Path(index[stem]).suffix.lower().lstrip('.'), 9):
                index[stem] = str(path.resolve())
    return index


def _fhoe_asset(reference, fhoe_root):
    """Resolve a Fhoe-Rail ``picture\\...`` reference to its checked-in asset."""
    relative = Path(str(reference).replace("\\", "/"))
    direct = Path(fhoe_root).joinpath(*relative.parts)
    if direct.is_file():
        return str(direct.resolve())
    name = relative.stem.lower()
    path = _fhoe_asset_index(str(fhoe_root)).get(name)
    if not path:
        raise ValueError(f"缺少 Fhoe-Rail 路线图片素材：{reference}")
    return path


def _fhoe_start(path):
    """Convert Fhoe-Rail's automatic map start section into treasure setup steps."""
    fhoe_path = Path(path).resolve()
    with fhoe_path.open(encoding="utf-8-sig") as file:
        data = json.load(file)
    if not isinstance(data.get("start"), list) or not data["start"]:
        raise ValueError("Fhoe-Rail 路线缺少可执行的 start 传送步骤")
    fhoe_root = next((ancestor for ancestor in fhoe_path.parents
                      if (ancestor / "picture").is_dir()), None)
    if fhoe_root is None:
        raise ValueError("Fhoe-Rail 路线目录缺少 picture 素材目录")
    # Fhoe routes are normally launched from the world screen.  Explicitly
    # normalize to it so one segment can follow another without manual input.
    result = [{"type": "screen", "target": "main"}]
    for raw in data["start"]:
        if not isinstance(raw, dict) or not raw:
            raise ValueError("Fhoe-Rail start 步骤格式错误")
        key, value = next(iter(raw.items()))
        options = raw
        if key == "map":
            result.append({"type": "screen", "target": "map"})
        elif key == "main":
            result.append({"type": "screen", "target": "main"})
        elif key in {"await", "wait"}:
            result.append({"type": "wait", "seconds": _duration(value)})
        elif key in {"w", "a", "s", "d"}:
            seconds = _duration(value)
            result.append({"type": "move", "key": key, "seconds": seconds,
                           "fhoe_sprint": seconds > 2})
        elif key in {"f", "space", "b"}:
            result.append({"type": "press", "key": key if key != "b" else "b", "seconds": _duration(value)})
        elif key == "floor":
            floors, target = value
            floor_name = "b1floor" if target == -1 else f"{target}floor"
            result.append({
                "type": "click_image",
                "image": _fhoe_asset(f"picture\\{floor_name}.png", fhoe_root),
                "crop": [0, 0, 1, 1],
                "point": [.5, .5],
            })
        elif key in {"check", "need_allow_map_buy", "need_allow_snack_buy",
                     "need_allow_memory_token", "scene", "click_offset", "clicks",
                     "drag", "drag_offset", "forbid_retry"}:
            continue
        elif key.startswith("picture") or "\\" in key or "/" in key:
            image = _fhoe_asset(key, fhoe_root)
            stem = Path(image).stem.lower()
            is_orientation_button = stem == "orientation_1"
            is_planet_target = stem.startswith("orientation_") and not is_orientation_button
            result.append({
                "type": "click_image",
                "image": image,
                "crop": [0, 0, 1, 1],
                # Fhoe skips the star-map entry button when already on the
                # requested planet.  The adapter cannot inspect Fhoe's cached
                # planet id, so an absent entry button is a safe no-op; the
                # following planet target still gets located and clicked.
                "optional": stem.startswith("fanhui_") or is_orientation_button,
                # Planet targets use Fhoe's star-map search (left/right only),
                # even when the JSON does not carry the optional drag flag.
                "search_map": bool(options.get("drag")) or is_planet_target,
                "map_directions": "horizontal" if is_planet_target else None,
                "drag_offset": options.get("drag_offset"),
                "scene": bool(options.get("scene")),
                "click_offset": options.get("click_offset", [0, 0]),
                "clicks": int(options.get("clicks", 1)),
            })
            if isinstance(value, (int, float)) and value > 0:
                result.append({"type": "wait", "seconds": min(float(value), .8)})
            if stem == "orientation_1":
                result.append({"type": "wait", "seconds": 2.0})
            if stem == "transfer":
                result.extend((
                    {"type": "wait", "seconds": 5.0},
                    {"type": "screen", "target": "main"},
                ))
        else:
            raise ValueError(f"不支持的 Fhoe-Rail start 步骤：{key}")
    return result


def _fhoe_map(path):
    """Convert recorded Fhoe-Rail movement into a patrol route."""
    fhoe_path = Path(path).resolve()
    with fhoe_path.open(encoding="utf-8-sig") as file:
        data = json.load(file)
    result = []
    for raw in data.get("map", []):
        if not isinstance(raw, dict) or len(raw) != 1:
            raise ValueError("Fhoe-Rail map 步骤格式错误")
        key, value = next(iter(raw.items()))
        if key in {"w", "a", "s", "d"}:
            result.append({
                "type": "move", "key": key, "seconds": _duration(value),
                # Fhoe-Rail 默认在超过 2 秒的地图移动中启用疾跑。
                "fhoe_sprint": _duration(value) > 2,
            })
        elif key in {"await", "wait"}:
            result.append({"type": "wait", "seconds": _duration(value)})
        elif key == "f":
            result.extend((
                {"type": "press", "key": "f", "seconds": .1},
                {"type": "wait", "seconds": _duration(value)},
            ))
        elif key == "esc":
            result.extend((
                {"type": "press", "key": "esc", "seconds": .12},
                {"type": "wait", "seconds": 3.0},
            ))
        elif key == "main":
            result.append({"type": "screen", "target": "main"})
        elif key == "fighting":
            # Fhoe-Rail 的路线通常依赖游戏内自动战斗；等待战斗结束后继续扫描宝箱。
            result.append({"type": "fight", "mode": "battle" if value == 1 else "obstacle",
                           "seconds": 8.0 if value == 1 else 0.5})
        elif key in {"space", "r", "e"}:
            result.append({"type": "press", "key": key, "seconds": _duration(value)})
        elif key == "1":
            result.extend((
                {"type": "wait", "seconds": _duration(value)},
                {"type": "press", "key": key, "seconds": .3},
            ))
        elif key in {"view_reset", "view_set", "view_rotate", "scroll"}:
            # 这些是锄地路线的相机/战斗辅助动作；巡回宝箱时跳过，继续按路线移动。
            continue
        else:
            raise ValueError(f"不支持的 Fhoe-Rail map 步骤：{key}")
    return result


def _fhoe_sort_key(path):
    parts = path.stem.removeprefix("map_").replace("-", "_").split("_")
    try:
        return tuple(int(part) for part in parts)
    except ValueError:
        return (999, 999, 999)


def _fhoe_paths(root, value):
    patterns = value if isinstance(value, list) else [value]
    paths = []
    for pattern in patterns:
        paths.extend(root.glob(pattern))
    paths = sorted({path.resolve() for path in paths}, key=_fhoe_sort_key)
    if not paths:
        raise ValueError("Fhoe-Rail 路线未匹配到任何地图 JSON")
    return paths


def _level_connections(connections, root):
    from utils.navigation_levels import normalize_floor

    if not isinstance(connections, list):
        raise ValueError("level_connections 须为同一建筑的已知连接列表")
    result, ids = [], set()
    for raw in connections:
        connection = dict(raw)
        identity = connection["id"]
        if not isinstance(identity, str) or not identity or identity in ids:
            raise ValueError("楼层连接 id 必须非空且不重复")
        ids.add(identity)
        for field in ("from_floor", "to_floor"):
            connection[field] = normalize_floor(connection[field])
            if connection[field] is None:
                raise ValueError("楼层连接的起止层须为有效楼层")
        entry = dict(connection["entry"])
        entry.setdefault("type", "navigate")
        if entry["type"] not in {"navigate", "vision_navigate"} or "level_connections" in entry:
            raise ValueError("楼层入口须为单层 navigate 或 vision_navigate")
        if ("target_floor" in entry and
                normalize_floor(entry["target_floor"]) != connection["from_floor"]):
            raise ValueError("连接入口目标层须等于连接起始层")
        entry["target_floor"] = connection["from_floor"]
        entry = _steps([entry], root)[0]
        if entry["type"] == "navigate":
            if entry["target_space"] != "map" or "map_reference" not in entry:
                raise ValueError("持久连接入口须用绑定 map_reference 的地图坐标")
        elif "expect" not in entry:
            raise ValueError("视觉连接入口须有独立 expect 到达条件")
        if any(action["type"] not in {"interact", "lift", "wait_for", "wait", "press"}
               for action in connection["steps"]):
            raise ValueError("楼层连接不接受时长移动路线，只接受现有连接交互步骤")
        connection.update(entry=entry, steps=_steps(connection["steps"], root),
                          exit=_condition(connection["exit"], root))
        result.append(connection)
    return result


def _steps(steps, root, setup=False):
    result = []
    for raw in steps:
        step = dict(raw)
        kind = step["type"]
        if kind == "move":
            if step["key"] not in {"w", "a", "s", "d"}:
                raise ValueError("移动步骤只接受 w/a/s/d；开箱交互由程序识别后执行")
            step["seconds"] = _duration(step["seconds"])
        elif kind == "navigate":
            target = step["target"]
            space = step.get("target_space", "screen")
            if (space not in {"screen", "map"} or len(target) != 2 or
                    any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in target)):
                raise ValueError("导航目标须为有限的二维坐标，target_space 为 screen 或 map")
            if space == "screen":
                step["target"] = _point(target)
            if "map_reference" in step:
                reference = (root / step["map_reference"]).resolve()
                if not reference.is_file():
                    raise ValueError(f"地图参考缓存不存在：{reference}")
                step["map_reference"] = str(reference)
            elif space == "map":
                raise ValueError("地图坐标须指定 map_reference")
            step["target_space"] = space
            step["tolerance"] = _duration(step.get("tolerance", 6))
            if not isinstance(step.get("max_moves", 300), int) or step.get("max_moves", 300) <= 0:
                raise ValueError("导航移动上限须为正整数")
            if step.get("tracking", "map") not in {"auto", "map"}:
                raise ValueError("导航跟踪模式仅支持 auto 或 map")
            if "target_floor" in step:
                from utils.navigation_levels import normalize_floor

                step["target_floor"] = normalize_floor(step["target_floor"])
                if step["target_floor"] is None:
                    raise ValueError("目标楼层须为 1F、2层或 B1F 等有效楼层")
            if "visual_fallback" in step:
                fallback = dict(step["visual_fallback"], type="vision_navigate")
                step["visual_fallback"] = _steps([fallback], root)[0]
            if "level_connections" in step:
                if "target_floor" not in step:
                    raise ValueError("已知连接导航必须指定 target_floor")
                if space != "map" or "map_reference" not in step:
                    raise ValueError("跨层最终目标须用绑定 map_reference 的地图坐标")
                step["level_connections"] = _level_connections(step["level_connections"], root)
            if "connection_evidence_path" in step:
                if "target_floor" not in step or space != "map" or "map_reference" not in step:
                    raise ValueError("连接证据复用须绑定明确目标楼层和地图参考")
                evidence_path = (root / step["connection_evidence_path"]).resolve()
                if evidence_path.exists() and not evidence_path.is_file():
                    raise ValueError("连接证据路径必须是文件")
                step["connection_evidence_path"] = str(evidence_path)
                evidence_scope = step.get("connection_evidence_scope")
                if not isinstance(evidence_scope, str) or not evidence_scope.strip():
                    raise ValueError("连接证据须指定稳定的 connection_evidence_scope")
                step["connection_evidence_scope"] = evidence_scope.strip()
                raw_references = step.get("level_map_references", {})
                if not isinstance(raw_references, dict):
                    raise ValueError("level_map_references 须为楼层到地图参考文件的对象")
                from utils.navigation_levels import normalize_floor

                references = {}
                for floor, reference in raw_references.items():
                    normalized = normalize_floor(floor)
                    path = (root / reference).resolve()
                    if normalized is None or not path.is_file():
                        raise ValueError("层间复用地图参考必须是有效楼层及存在的文件")
                    references[normalized] = str(path)
                if step.get("target_floor") and step.get("map_reference"):
                    references.setdefault(step["target_floor"], step["map_reference"])
                for edge in step.get("level_connections", []):
                    entry = edge.get("entry", {})
                    if entry.get("type", "navigate") == "navigate" and entry.get("map_reference"):
                        references.setdefault(edge["from_floor"], entry["map_reference"])
                step["level_map_references"] = references
        elif kind == "vision_navigate":
            # 与视觉导航器保持一致；通用模板的全屏默认会把 HUD 当作场景地面和背景。
            step.setdefault("crop", [.08, .16, .84, .72])
            step.update(_template(step, root))
            if "map_reference" in step:
                reference = (root / step["map_reference"]).resolve()
                if not reference.is_file():
                    raise ValueError("视觉运动核验的地图参考不存在")
                step["map_reference"] = str(reference)
            step["step_seconds"] = _duration(step.get("step_seconds", .25))
            if step["step_seconds"] > .5:
                raise ValueError("无地图探索每段移动不能超过 0.5 秒")
            if not isinstance(step.get("max_moves", 120), int) or step.get("max_moves", 120) <= 0:
                raise ValueError("视觉探索移动上限须为正整数")
            if "memory_path" in step:
                step["memory_path"] = str((root / step["memory_path"]).resolve())
            if "expect" in step:
                step["expect"] = _condition(step["expect"], root)
            if "when" in step:
                step["when"] = _condition(step["when"], root)
        elif kind == "map_move" or (kind == "map_marker" and setup):
            for field in ("image", "metadata"):
                asset = (root / step[field]).resolve()
                if not asset.is_file():
                    raise ValueError(f"缺少地图定位素材：{asset}")
                step[field] = str(asset)
            if "registration_pan" in step:
                if len(step["registration_pan"]) != 2:
                    raise ValueError("注册拖图必须包含起点与终点")
                step["registration_pan"] = [_point(p) for p in step["registration_pan"]]
            if kind == "map_marker":
                metadata = json.loads(Path(step["metadata"]).read_text(encoding="utf-8-sig"))
                if not any(p["id"] == step["marker"] and p["kind"] == "anchor" for p in metadata["points"]):
                    raise ValueError("锚点编号必须对应底图中已有的传送锚点")
                result.append(step)
                continue
            points = step["waypoints"]
            vectors = step["directions"]
            if not points or any(len(p) != 2 or any(
                    not isinstance(v, (int, float)) or not math.isfinite(v) for v in p)
                    for p in [*points, vectors["w"], vectors["d"]]):
                raise ValueError("地图路点与方向必须是有限的二维底图像素坐标")
            w, d = vectors["w"], vectors["d"]
            if abs(w[0] * d[1] - w[1] * d[0]) < 1e-6:
                raise ValueError("地图移动的 w/d 标定方向不能共线")
            step["tolerance"] = _duration(step.get("tolerance", 12))
        elif kind == "wait":
            step["seconds"] = _duration(step["seconds"])
        elif kind in {"interact", "wait_for", "jump", "gold_balloon"}:
            step["expect"] = _condition(step["expect"], root)
            step["timeout"] = _duration(step.get("timeout", 60 if kind == "gold_balloon" else 8))
            if kind == "interact":
                prompt = _condition({"text": step["text"],
                                     "crop": step.get("crop", [.5, .25, .45, .5])}, root)
                step.update(prompt)
                if step["expect"].get("text") == step["text"]:
                    raise ValueError("交互结果须使用能区分前后状态的文字或图片，不能重复交互名称")
            elif kind in {"jump", "gold_balloon"}:
                step["when"] = _condition(step["when"], root)
                if step["when"] == step["expect"]:
                    raise ValueError("操作前后状态条件不能相同")
                if kind == "jump":
                    step["seconds"] = _duration(step["seconds"])
                    step["count"] = step.get("count", 1)
                    if (step["key"] not in {"a", "d"} or step["count"] not in (1, 2)
                            or step["seconds"] > 2 or (step["count"] == 2 and step["seconds"] <= .18)):
                        raise ValueError("Jump 只接受 a/d、1 或 2 次跳跃及不超过 2 秒的短移；双跳须超过 0.18 秒")
                else:
                    step["max_attempts"] = step.get("max_attempts", 3)
                    if step["max_attempts"] not in (1, 2, 3):
                        raise ValueError("金气球最多允许 3 次发射")
                    step["expect_kind"] = step.get("expect_kind", "state")
                    if step["expect_kind"] not in {"state", "hit", "reward"}:
                        raise ValueError("金气球 expect_kind 仅支持 state/hit/reward；平台到站请使用 wait_for")
        elif kind == "lift":
            if step["direction"] not in {"up", "down"}:
                raise ValueError("升降台方向仅支持 up 或 down")
        elif kind == "press":
            if step["key"] not in {"f", "space", "r", "b", "e", "1", "esc"}:
                raise ValueError("交互步骤只接受 f/space/r/b/e/1/esc")
            step["seconds"] = _duration(step["seconds"])
        elif kind == "fight":
            step["seconds"] = _duration(step["seconds"])
        elif kind == "use_sensor":
            pass
        elif kind == "screen":
            if step["target"] not in {"main", "map"}:
                raise ValueError("界面步骤仅支持主界面和地图")
        elif kind == "click_image" and setup:
            step.update(_template(step, root))
            step["point"] = _point(step.get("point", [.5, .5]))
            step["optional"] = bool(step.get("optional", False))
        elif kind == "drag" and setup:
            for field in ("start", "end"):
                step[field] = _point(step[field])
            step["seconds"] = _duration(step["seconds"])
            if step["seconds"] > 2:
                raise ValueError("准备步骤拖动时长不能超过 2 秒")
        else:
            raise ValueError(f"不支持的路线步骤：{kind}")
        result.append(step)
    return result


def load_route(path):
    """在发出任何输入前检查全部步骤，并以路线文件所在目录解析截图路径。"""
    if not path:
        raise ValueError("请在工具箱选择已标定的普通宝箱路线，或使用 --treasure-route 指定路线 JSON")
    route_path = Path(path)
    with route_path.open(encoding="utf-8-sig") as file:
        data = json.load(file)
    try:
        chest_types = data.get("chest_types", ["basic"])
        if (not isinstance(chest_types, list) or not chest_types
                or any(kind not in ("basic", "bountiful", "precious") for kind in chest_types)):
            raise ValueError("chest_types 须为非空列表，只接受 basic、bountiful、precious")
        patrol = bool(data.get("fhoe_map") or data.get("fhoe_maps"))
        if data["schema"] != 1 or not data["name"] or not data["region"] or (not data.get("chests") and not patrol):
            raise ValueError("路线须包含 schema=1、名称、区域及宝箱点位或 Fhoe-Rail 巡回路线")
        root = route_path.parent
        route = {
            "name": data["name"], "region": data["region"],
            "chest_types": chest_types,
            "region_template": (_template(data["region_template"], root)
                                if data.get("region_template") else None),
            "start_template": (_template(data["start_template"], root)
                                if data.get("start_template") else None),
            "reward_template": (_template(data["reward_template"], root)
                                if data.get("reward_template") is not None else None),
            "setup": _steps(data.get("setup", []), root, setup=True),
            "patrol": patrol,
            "patrol_steps": [],
            "patrol_segments": [],
            "chests": [],
        }
        if data.get("fhoe_start"):
            route["setup"] = _fhoe_start((root / data["fhoe_start"]).resolve()) + route["setup"]
        fhoe_maps = _fhoe_paths(root, data["fhoe_maps"]) if data.get("fhoe_maps") else []
        if data.get("fhoe_map"):
            fhoe_maps = [(root / data["fhoe_map"]).resolve()]
        if fhoe_maps:
            route["patrol_segments"] = [
                {"setup": _fhoe_start(path), "steps": _fhoe_map(path)}
                for path in fhoe_maps
            ]
            route["patrol_steps"] = [
                step for segment in route["patrol_segments"] for step in segment["steps"]
            ]
        seen = set()
        navigation_types = {"navigate", "vision_navigate"}
        automatic_navigation = bool(data.get("chests")) and all(
            chest.get("steps")
            and chest["steps"][0].get("type") in navigation_types
            and chest["steps"][-1].get("type") in navigation_types
            and all(step.get("type") in navigation_types | {"interact", "lift", "wait_for"}
                    for step in chest["steps"])
            for chest in data["chests"]
        )
        if (not patrol and not automatic_navigation
                and (route["region_template"] is None or route["start_template"] is None)):
            raise ValueError("普通宝箱路线须包含 region_template 和 start_template")
        for chest in data.get("chests", []):
            chest_id = chest["id"]
            if not isinstance(chest_id, str) or not chest_id or chest_id in seen:
                raise ValueError("宝箱点位 ID 必须是非空且不重复的字符串")
            seen.add(chest_id)
            point = {
                "id": chest_id, "steps": _steps(chest["steps"], root),
                "landmark": _template(chest["landmark"], root) if chest.get("landmark") else None,
                "setup": _steps(chest.get("setup", []), root, setup=True),
            }
            for navigation_step in point["steps"]:
                if (navigation_step.get("type") == "navigate"
                        and ("level_connections" in navigation_step
                             or "connection_evidence_path" in navigation_step)):
                    navigation_step.setdefault("scope", data["region"])
            for navigation_step in point["steps"]:
                evidence_path = navigation_step.get("connection_evidence_path")
                if navigation_step.get("type") != "navigate" or not evidence_path:
                    continue
                from utils.navigation_connection_evidence import load_verified_connections

                evidence_scope = navigation_step["connection_evidence_scope"]
                discovered = load_verified_connections(
                    evidence_path, evidence_scope, navigation_step.get("level_map_references"))
                if discovered:
                    connections = navigation_step.get("level_connections", [])
                    configured_ids = {connection["id"] for connection in connections}
                    combined = connections + [edge for edge in discovered
                                               if edge["id"] not in configured_ids
                                               and edge.get("task_connection_id") not in configured_ids]
                    navigation_step["level_connections"] = _level_connections(combined, root)
            if point["landmark"] is None and (not point["steps"] or point["steps"][-1]["type"] not in {"map_move", "navigate", "vision_navigate"}):
                raise ValueError("宝箱点位须提供地标，或以地图闭环到点步骤结束")
            if point["setup"]:
                point["start_template"] = _template(chest["start_template"], root)
            route["chests"].append(point)
        return route
    except (KeyError, TypeError) as exc:
        raise ValueError(f"路线字段缺失或格式错误：{exc}") from exc


def run_route(route, game, log, on_progress=None, *, navigate_to=None):
    """没有看见宝箱不等于已经领取；未确认的点位单独报告。"""
    if navigate_to is not None and (route.get("patrol") or
            navigate_to not in {chest["id"] for chest in route["chests"]}):
        raise ValueError("导航目标必须是普通路线中已有的点位 ID")
    log(f"开始{'点位导航' if navigate_to is not None else '普通宝箱路线'}：{route['name']}")
    result = {"route": route["name"], "opened": [], "unresolved": [],
              "route_complete": False, "collection_complete": False,
              "pending": [chest["id"] for chest in route["chests"]]}
    if on_progress:
        on_progress(result)
    for step in route["setup"]:
        game.execute(step)
    if not route.get("patrol"):
        if route["region_template"] is not None:
            game.check_region(route["region_template"])
        game.require_world()
        if route["start_template"] is not None and not game.matches(route["start_template"]):
            raise RuntimeError("路线起点不匹配，请先回到指定锚点及镜头朝向")
    else:
        log("自动传送完成，开始沿巡回路线扫描普通宝箱")
        index = 0
        segments = route.get("patrol_segments") or [{"setup": [], "steps": route["patrol_steps"]}]
        for segment_number, segment in enumerate(segments, 1):
            log(f"自动传送并巡回地图 {segment_number}/{len(segments)}")
            for step in segment["setup"]:
                game.execute(step)
            last_scan = [float("-inf")]

            def scan_chest(force=False):
                nonlocal index
                now = time.monotonic()
                if not force and now - last_scan[0] < 0.5:
                    return None
                last_scan[0] = now
                status = game.open_chest(route.get("reward_template"))
                if status == "opened":
                    index += 1
                    chest_id = f"patrol-{index:04d}"
                    result["opened"].append(chest_id)
                    log(f"巡回扫描发现并确认开启普通宝箱：{chest_id}")
                    if on_progress:
                        on_progress(result)
                    return None
                return status

            for step in segment["steps"]:
                status = game.execute(
                    step,
                    after_segment=scan_chest,
                )
                if status == "unconfirmed":
                    index += 1
                    chest_id = f"patrol-{index:04d}"
                    result["unresolved"].append({"id": chest_id, "status": status})
                    if on_progress:
                        on_progress(result)
                    return result
                if on_progress:
                    on_progress(result)
            # A route can end directly beside a chest after its final wait or
            # combat step; give the detector one final chance before teleporting
            # to the next map.
            status = scan_chest(force=True)
            if status == "unconfirmed":
                index += 1
                chest_id = f"patrol-{index:04d}"
                result["unresolved"].append({"id": chest_id, "status": status})
                if on_progress:
                    on_progress(result)
                return result
        result["route_complete"] = True
        if on_progress:
            on_progress(result)
        return result
    for chest in route["chests"]:
        log(f"前往宝箱点位：{chest['id']}")
        if chest.get("setup"):
            for step in chest["setup"]:
                game.execute(step)
            game.check_region(route["region_template"])
            game.require_world()
            if not game.matches(chest["start_template"]):
                raise RuntimeError(f"点位 {chest['id']} 的起点不匹配，请先回到指定锚点及镜头朝向")
        for step in chest["steps"]:
            game.execute(step)
        game.require_world()
        if chest["landmark"] is not None and not game.matches(chest["landmark"]):
            raise RuntimeError(f"点位 {chest['id']} 的地标不匹配，停止路线以便重新标定")
        if navigate_to is not None:
            result["pending"].remove(chest["id"])
            if chest["id"] == navigate_to:
                result.update(navigation_status="arrived", target=navigate_to)
                return result
            continue
        status = game.open_chest(route["reward_template"])
        result["pending"].remove(chest["id"])
        if status == "opened":
            result["opened"].append(chest["id"])
            log(f"宝箱 {chest['id']}：已确认开启")
        else:
            result["unresolved"].append({"id": chest["id"], "status": status})
            log(f"宝箱 {chest['id']}：{status}，不能判定为已领取")
        result["route_complete"] = not result["pending"] and status in ("opened", "not_found")
        if on_progress:
            on_progress(result)
        if status not in ("opened", "not_found"):
            break
    return result
