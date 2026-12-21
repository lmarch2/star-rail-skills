"""无地图场景的保守视觉探索：候选地面、场景节点和经过核验的回退。

颜色连通区只产生可尝试方向，不是语义分割或碰撞地图。能看到地面的近期重叠
视图可用图像反馈短回退；大幅镜头变化仍需朝向或重新归正，不覆盖水面、悬崖或机关。
"""
import hashlib
import json
import math
from collections import deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


_VECTORS = {"w": (0, -1), "d": (1, 0), "s": (0, 1), "a": (-1, 0)}
_OPPOSITE = {"w": "s", "s": "w", "a": "d", "d": "a"}
_SIZE = (384, 216)


def _image(value):
    if isinstance(value, (str, Path)):
        value = cv2.imdecode(np.frombuffer(Path(value).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if value is None:
            raise ValueError("无法读取场景或目标地标图片")
    if value.ndim == 2:
        return cv2.cvtColor(value, cv2.COLOR_GRAY2BGR)
    return value[:, :, :3]


def _view(image, crop):
    image = _image(image)
    height, width = image.shape[:2]
    x, y, w, h = crop
    return cv2.resize(image[round(y * height):round((y + h) * height),
                            round(x * width):round((x + w) * width)], _SIZE)


class _Landmark:
    """小视图粗定位后局部细化尺度；跟踪优先搜索上次目标附近。"""
    def __init__(self, goal, image_shape, crop, threshold):
        height, width = image_shape[:2]
        x, y, w, h = crop
        self.origin = np.array([round(x * width), round(y * height)])
        extent = np.array([round((x + w) * width), round((y + h) * height)]) - self.origin
        self.ratio = np.asarray(_SIZE) / extent
        self.threshold = threshold
        self.last_box = None
        self.last_scale = None
        self.gray = cv2.cvtColor(goal, cv2.COLOR_BGR2GRAY)
        self.base_size = np.array(self.gray.shape[1::-1]) * self.ratio
        self.templates = {}

    def template(self, scale):
        size = tuple(np.rint(self.base_size * scale).astype(int))
        if min(size) < 5 or np.any(np.asarray(size) > _SIZE):
            return None
        if size not in self.templates:
            self.templates[size] = cv2.resize(self.gray, size)
        return self.templates[size]

    def raw_box(self, box):
        return np.concatenate((self.origin + np.asarray(box[:2]) / self.ratio,
                               np.asarray(box[2:]) / self.ratio)).tolist()

    def locate(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        searches = []
        if self.last_box is not None:
            x, y, w, h = self.last_box
            margin = max(40, 2 * max(w, h))
            searches.append((max(0, x - margin), max(0, y - margin),
                             min(_SIZE[0], x + w + margin), min(_SIZE[1], y + h + margin)))
        searches.append((0, 0, *_SIZE))
        best = {"score": -1., "bbox": None, "scale": None}

        def evaluate(scale, box):
            nonlocal best
            template = self.template(scale)
            if template is None or template.std() < 3:
                return None
            x1, y1, x2, y2 = box
            search = gray[y1:y2, x1:x2]
            height, width = template.shape
            if width > search.shape[1] or height > search.shape[0]:
                return None
            _, score, _, point = cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
            candidate = {"score": float(score), "bbox": [point[0] + x1, point[1] + y1, width, height],
                         "scale": float(scale)}
            if score > best["score"]:
                best = candidate
            return candidate

        for index, box in enumerate(searches):
            scales = (self.last_scale * np.array([1., .9, 1.1]) if index == 0 and self.last_scale is not None
                      else (.5, .75, 1., 1.5, 2.))
            peaks = [candidate for scale in scales if (candidate := evaluate(scale, box)) is not None]
            if best["score"] >= self.threshold:
                break
            # 连续靠近不会恰好落在粗尺度档位；仅在两个最佳候选小区域细化，不全屏密扫。
            for peak in sorted(peaks, key=lambda value: value["score"], reverse=True)[:2]:
                x, y, width, height = peak["bbox"]
                margin = max(12, max(width, height) // 2)
                local = (max(box[0], x - margin), max(box[1], y - margin),
                         min(box[2], x + width + margin), min(box[3], y + height + margin))
                center = peak["scale"]
                span = max(.2, center * .3)
                scales = np.arange(math.ceil(max(.4, center - span) / .025),
                                   math.floor(min(2.3, center + span) / .025) + 1) * .025
                tested_sizes = set()
                for scale in sorted(scales, key=lambda value: abs(value - center)):
                    size = tuple(np.rint(self.base_size * scale).astype(int))
                    if size in tested_sizes:
                        continue
                    tested_sizes.add(size)
                    evaluate(scale, local)
                    if best["score"] >= self.threshold:
                        break
                if best["score"] >= self.threshold:
                    break
            if best["score"] >= self.threshold:
                break
        if best["score"] >= self.threshold:
            self.last_box = best["bbox"]
            self.last_scale = best["scale"]
        return best


def scene_directions(image, *, approaching=False, near_sides=False):
    """由底部两侧地面色簇生成 w/a/d 局部候选，不把其余区域判为通路。

    输入为已去除 HUD 的场景裁剪。中心下方留给角色，不用角色衣服作为地面种子。
    返回的分数是候选走廊覆盖率，仅用于探索顺序。
    near_sides 仅检查地图碰撞恢复所需的脚旁短侧移，不将其当作完整侧出口。
    """
    image = cv2.resize(_image(image), _SIZE)
    height, width = image.shape[:2]
    if cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).std() < 4:
        return {"status": "uncertain_floor", "directions": {}, "floor_fraction": 0.0}
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2LAB)
    seeds = [(round(width * x), round(height * .90)) for x in (.24, .34, .66, .76)]
    candidates = []
    for x, y in seeds:
        patch = lab[y - 3:y + 4, x - 3:x + 4]
        color = np.median(patch.reshape(-1, 3), axis=0)
        similar = (np.linalg.norm(lab.astype(np.float32) - color, axis=2) < 22).astype(np.uint8)
        similar[:round(height * .42)] = 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(similar)
        label = int(labels[y, x])
        if label == 0 or count < 2:
            continue
        region = (labels == label).astype(np.uint8)
        # 一个近似地面应从脚下延伸到前方，不能只是一块底部按钮或窄边框。
        bx, by, bw, bh, area = stats[label]
        if area < width * height * .07 or bh < height * .25 or bw < width * .25:
            continue
        candidates.append(region)
    if not candidates:
        return {"status": "uncertain_floor", "directions": {}, "floor_fraction": 0.0}
    floor = max(candidates, key=lambda region: int(region.sum()))
    side_floor = np.logical_or.reduce(candidates) if near_sides else floor
    scores = {}
    # 避开角色身体。前进要求角色两侧的前方地面同时连续可见。
    corridors = {
        "w": [( .34, .48, .10, .36), (.56, .48, .10, .36)],
        "a": [( .14, .88, .25, .10), (.25, .88, .17, .10)] if near_sides else [( .14, .74, .25, .13)],
        "d": [( .61, .88, .25, .10), (.58, .88, .17, .10)] if near_sides else [( .61, .74, .25, .13)],
    }
    for key, boxes in corridors.items():
        coverage = []
        for x, y, w, h in boxes:
            region = side_floor if key in "ad" else floor
            patch = region[round(y * height):round((y + h) * height),
                           round(x * width):round((x + w) * width)]
            coverage.append(float(patch.mean()))
        # 脚旁近区可能被角色遮住，外侧区可能被跟随物遮住；同侧任一区须独立合格。
        score = max(coverage) if near_sides and key in "ad" else min(coverage)
        if score >= .78:
            scores[key] = score
    near_forward = False
    if approaching and "w" not in scores:
        # 临近地标时，彩光会把脚下左右地面分成多个合格色簇；仅用已由脚下种子
        # 连通且通过面积/形状条件的色簇，检查目标本体之前的短路面，不据此走长段。
        near_floor = np.logical_or.reduce(candidates)
        coverage = [float(near_floor[round(height * .68):round(height * .82),
                                     round(width * x):round(width * (x + .10))].mean())
                    for x in (.34, .56)]
        if min(coverage) >= .78:
            scores["w"] = min(coverage)
            near_forward = True
    return {"status": "candidates" if scores else "no_visible_exit",
            "directions": scores, "floor_fraction": float(floor.mean()), "near_forward": near_forward}


class _Appearance:
    def __init__(self, image, exclude_box=None):
        self.image = image
        self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.signature = cv2.resize(self.gray, (32, 18), interpolation=cv2.INTER_AREA).astype(float)
        mask = np.full(self.gray.shape, 255, np.uint8)
        # 排除随动作变化的角色和屏幕底部。
        mask[round(_SIZE[1] * .48):, round(_SIZE[0] * .39):round(_SIZE[0] * .61)] = 0
        mask[round(_SIZE[1] * .94):] = 0
        if exclude_box is not None:
            # 地标本身可能在不同深度或带动画，不能用其变化证明角色整体位移。
            x, y, w, h = exclude_box
            cv2.rectangle(mask, (max(0, x - 4), max(0, y - 4)), (x + w + 4, y + h + 4), 0, -1)
        self.mask = mask
        points, self.descriptors = cv2.ORB_create(nfeatures=700).detectAndCompute(self.gray, mask)
        self.points = np.float32([point.pt for point in points])


def _pose(reference, current):
    """以背景特征核验视图变化；纹理不足时明确返回未知，不用动画像素充当位移。"""
    if reference.descriptors is None or current.descriptors is None:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(reference.descriptors, current.descriptors, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
    if len(matches) < 10:
        return None
    source = np.float32([reference.points[match.queryIdx] for match in matches])
    target = np.float32([current.points[match.trainIdx] for match in matches])
    matrix, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                ransacReprojThreshold=2.5)
    if matrix is None or inliers.sum() < 10 or inliers.mean() < .55:
        return None
    picked = source[inliers.ravel().astype(bool)]
    if np.ptp(picked[:, 0]) < _SIZE[0] * .30 or np.ptp(picked[:, 1]) < _SIZE[1] * .12:
        return None
    scale = float(math.hypot(matrix[0, 0], matrix[1, 0]))
    angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    center = np.array([_SIZE[0] / 2, _SIZE[1] / 2])
    offset = matrix[:, :2] @ center + matrix[:, 2] - center
    distance = float(np.linalg.norm(offset) + abs(math.log(scale)) * _SIZE[0] / 2)
    return {"distance": distance, "rotation": angle, "scale": scale,
            "offset": offset, "inliers": int(inliers.sum())}


def _return_view(reference, current):
    """短回退使用分布背景残差，不让 RANSAC 丢弃的近景被远墙投票掩盖。"""
    pose = _pose(reference, current)
    if pose is None or abs(pose["rotation"]) > 8 or not .8 < pose["scale"] < 1.25:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(reference.descriptors, current.descriptors, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
    source = np.float32([reference.points[match.queryIdx] for match in matches])
    target = np.float32([current.points[match.trainIdx] for match in matches])
    residuals = np.linalg.norm(target - source, axis=1)
    regions = np.minimum(source.astype(int) // [_SIZE[0] // 3, _SIZE[1] // 2], [2, 1])
    sectors = {}
    for column, row in set(map(tuple, regions)):
        picked = residuals[np.all(regions == [column, row], axis=1)]
        if len(picked) >= 4:
            sectors[(int(column), int(row))] = float(np.percentile(picked, 75))
    if len(sectors) < 3:
        return None
    return {"distance": max(sectors.values()), "sectors": sectors, "pose": pose}


def _view_restored(reference, current, residual):
    """只有分布特征和各片背景都重合，才确认重新看到了源场景。"""
    if residual is None or residual["distance"] > 2.5:
        return False
    pose = residual["pose"]
    if abs(pose["rotation"]) >= 3:
        return False
    angle = math.radians(pose["rotation"])
    rotation = pose["scale"] * np.array([[math.cos(angle), -math.sin(angle)],
                                         [math.sin(angle), math.cos(angle)]])
    center = np.array(_SIZE) / 2
    matrix = np.column_stack((rotation, pose["offset"] + center - rotation @ center))
    inverse = cv2.invertAffineTransform(matrix)
    aligned = cv2.warpAffine(current.gray, inverse, _SIZE)
    mask = reference.mask & cv2.warpAffine(current.mask, inverse, _SIZE, flags=cv2.INTER_NEAREST)
    for column, row in residual["sectors"]:
        x, y = column * (_SIZE[0] // 3), row * (_SIZE[1] // 2)
        box = np.s_[y:y + _SIZE[1] // 2, x:x + _SIZE[0] // 3]
        picked = mask[box] != 0
        first, second = reference.gray[box][picked], aligned[box][picked]
        if min(first.std(), second.std()) < 4:
            return False
        if np.corrcoef(first, second)[0, 1] < .75:
            return False
    return True


def _view_descent(previous, current):
    if current is None or current["distance"] >= previous["distance"] - .5:
        return False
    sectors = previous["sectors"].keys()
    return sectors <= current["sectors"].keys() and all(
        current["sectors"][key] <= previous["sectors"][key] + .5 for key in sectors)


def _look_changed(reference, current):
    """转镜头单独核验背景变化；透视变化不作为人物位移。"""
    if reference.descriptors is None or current.descriptors is None:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(reference.descriptors, current.descriptors, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
    source = np.float32([reference.points[match.queryIdx] for match in matches])
    target = np.float32([current.points[match.trainIdx] for match in matches])
    if len(source) < 10:
        return None
    # 扫视时人物整条中列留在画面中央，头部也不是相机背景证据。
    # 只筛选本函数的匹配，不改变人物移动和源视图回退使用的特征或门槛。
    outside = lambda points: (points[:, 0] < _SIZE[0] * .39) | (points[:, 0] > _SIZE[0] * .61)
    picked = outside(source) & outside(target)
    source, target = source[picked], target[picked]
    if len(source) < 10:
        return None
    matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, 2.5)
    if matrix is None or inliers.sum() < 10 or inliers.mean() < .55:
        return None
    picked = inliers.ravel().astype(bool)
    if np.ptp(source[picked, 0]) < _SIZE[0] * .30 or np.ptp(source[picked, 1]) < _SIZE[1] * .12:
        return None
    return bool(np.median(np.linalg.norm(target[picked] - source[picked], axis=1)) >= 1.5)


class SceneMemory:
    """保存已核验的连接和尝试历史；历史失败只降低优先级，不变成永久墙体。"""
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.nodes = []
        self.goals = {}
        self.tried = {}
        if self.path and self.path.joinpath("graph.json").is_file():
            data = json.loads(self.path.joinpath("graph.json").read_text(encoding="utf-8"))
            self.goals = data["goals"]
            for node in data["nodes"]:
                node.setdefault("attempts", {})
                node.setdefault("dead_end", False)
                node["appearance"] = _Appearance(_image(self.path / node.pop("image")))
                self.nodes.append(node)

    def identify(self, appearance):
        ranked = sorted(range(len(self.nodes)), key=lambda index: float(np.mean(np.abs(
            self.nodes[index]["appearance"].signature - appearance.signature))))[:6]
        for index in ranked:
            pose = _pose(self.nodes[index]["appearance"], appearance)
            if pose and pose["distance"] <= 2.5 and abs(pose["rotation"]) < 3:
                return index
        self.nodes.append({"appearance": appearance, "edges": {}, "attempts": {}, "dead_end": False})
        return len(self.nodes) - 1

    def path_to_goal(self, source, goal):
        destination = self.goals.get(goal)
        if destination is None:
            return None
        queue = deque([(source, [])])
        seen = {source}
        while queue:
            node, path = queue.popleft()
            if node == destination:
                return path
            for key, edge in self.nodes[node]["edges"].items():
                target = edge["target"]
                if target not in seen:
                    seen.add(target)
                    queue.append((target, path + [(key, edge)]))
        return None

    def save(self):
        if not self.path:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        nodes = []
        for index, node in enumerate(self.nodes):
            name = f"view-{index}.png"
            encoded, png = cv2.imencode(".png", node["appearance"].image)
            if not encoded:
                raise ValueError("无法编码探索记忆图片")
            self.path.joinpath(name).write_bytes(png.tobytes())
            nodes.append({"image": name, "edges": node["edges"],
                          "attempts": node["attempts"], "dead_end": node["dead_end"]})
        self.path.joinpath("graph.json").write_text(
            json.dumps({"nodes": nodes, "goals": self.goals}, ensure_ascii=False), encoding="utf-8")


def _directed_key(key, recorded_heading, current_heading, camera_locked):
    if camera_locked:
        return key
    if recorded_heading is None or current_heading is None:
        return None
    angle = math.radians(recorded_heading - current_heading)
    vector = np.asarray(_VECTORS[key])
    vector = np.array([[math.cos(angle), -math.sin(angle)],
                       [math.sin(angle), math.cos(angle)]]) @ vector
    best = max(_VECTORS, key=lambda candidate: float(vector @ _VECTORS[candidate]))
    # 单键无法准确重走倾斜轨迹，交还上层调整镜头，而不是强行取近似方向。
    return best if float(vector @ _VECTORS[best]) >= math.cos(math.radians(15)) else None


def explore_to_landmark(goal_image, observe, move, checkpoint, *, memory_path=None,
                        scene_crop=(.08, .16, .84, .72), max_moves=120,
                        step_seconds=.25, threshold=.86, camera_locked=False,
                        verify_arrival=None, report=None, look=None, stop=lambda: None,
                        locate_position=None, align_target=False):
    """探索并局部接近地标，实际到达始终由任务层的独立条件核验。

    observe 返回 BGR 图，或 {image: BGR, camera_heading: degrees}；相机角度顺时针。
    固定镜头玩法可显式传 camera_locked=True。无朝向时仅尝试分布背景可核验的短回退，
    不能由平移恢复源视图时停止。每次 move 都必须在返回前释放按键。
    goal_image 只用于识别地标可见；相同模板尺度也不能证明已到地标附近或隔墙可达。
    地标可见后按目标横向位置调整、前进，受阻时选择未试通路或核验回退。
    verify_arrival(本帧BGR图) 负责交互范围等到达条件；短暂遮挡时仍核验该条件。
    没有该条件时只返回 landmark_visible；有条件则持续接近，只有条件成立才 arrived。
    look(horizontal_delta) 可选；delta 是相对鼠标输入量，不是角度。扫视和镜头恢复先 stop，
    单独计数并核验新视图，不写入空间移动边；未提供 look 时保留原行走流程。
    locate_position() 可选，返回同一地图参考内独立核验的角色坐标；初次和每次移动后调用。
    仅用于动作位移核验，不替代场景节点、回退视图或独立到达条件。
    align_target 在地标偏侧时先用 look 对准它，再由新视野选择地面候选。
    """
    if step_seconds <= 0 or max_moves < 1 or not 0 < threshold <= 1:
        raise ValueError("探索时长、次数或目标匹配阈值无效")
    goal = _image(goal_image)
    goal_gray = cv2.cvtColor(goal, cv2.COLOR_BGR2GRAY)
    if min(goal_gray.shape) < 3 or goal_gray.std() < 3:
        raise ValueError("目标地标须包含可区分的图像特征")
    goal_id = hashlib.sha256(goal.tobytes()).hexdigest()[:20]
    memory = SceneMemory(memory_path)
    moves = 0
    blocked = 0
    backtracks = 0
    looks = 0
    scanned_looks = 0
    looked = set()
    stack = []
    trace = []
    current_frame = None
    landmark = None
    current_goal = {"score": -1., "bbox": None}
    last_seen_goal = None
    approaching = False
    missed_goal = 0
    arrival_checked = False
    arrival_confirmed = False
    matching_ms = 0.
    restore_debug = None
    current_position = None
    position_moves = -1
    alignment_looks = 0
    alignment_attempts = set()

    def capture():
        nonlocal current_frame, landmark, current_goal, approaching, missed_goal, last_seen_goal
        nonlocal arrival_checked, arrival_confirmed, matching_ms
        nonlocal current_position, position_moves
        checkpoint()
        if locate_position is not None and position_moves != moves:
            stop()
            position = locate_position()
            current_position = None if position is None else np.asarray(position, dtype=float)
            position_moves = moves
        raw = observe()
        heading = raw.get("camera_heading") if isinstance(raw, dict) else None
        image = _image(raw["image"] if isinstance(raw, dict) else raw)
        current_frame = image
        view = _view(image, scene_crop)
        started = perf_counter()
        if landmark is None:
            landmark = _Landmark(goal, image.shape, scene_crop, threshold)
        current_goal = landmark.locate(view)
        matching_ms += (perf_counter() - started) * 1000
        score = current_goal["score"]
        if score >= threshold:
            approaching, missed_goal = True, 0
            last_seen_goal = current_goal
        elif approaching:
            missed_goal += 1
            # 短暂被角色或交互面板遮挡仍保持接近状态；连续失去三帧后回到未知探索。
            if missed_goal >= 3:
                approaching, last_seen_goal = False, None
        arrival_checked, arrival_confirmed = False, False
        return _Appearance(view, current_goal["bbox"] if score >= threshold else None), heading, score

    def finish(status, node, score):
        return {"status": status, "moves": moves, "blocked_moves": blocked,
                "backtracks": backtracks, "looks": looks, "nodes": len(memory.nodes),
                "node": node, "goal_score": score,
                "goal_bbox": landmark.raw_box(current_goal["bbox"]) if score >= threshold else None,
                "goal_matching_ms": matching_ms,
                "arrival_verified": status == "arrived", "trace": trace}

    def finish_target(appearance, score):
        nonlocal arrival_checked, arrival_confirmed
        if not approaching:
            return None
        if verify_arrival is None:
            return finish("landmark_visible", memory.identify(appearance), score)
        if not arrival_checked:
            arrival_confirmed = bool(verify_arrival(current_frame))
            arrival_checked = True
        if not arrival_confirmed:
            return None
        node = memory.identify(appearance)
        memory.goals[goal_id] = node
        return finish("arrived", node, score)

    def act(key, seconds):
        nonlocal moves
        checkpoint()
        if moves >= max_moves:
            return False
        result = move(key, seconds)
        moves += 1
        if result is False or result in ("unconfirmed", "interrupted"):
            return False
        return True

    def turn(delta, current, kind):
        nonlocal looks, scanned_looks
        stop()
        checkpoint()
        before = current
        entry = {"kind": kind, "delta": delta, "from_view": memory.identify(before),
                 "to_view": None, "view_changed": None, "input_status": "pending"}
        trace.append(entry)
        looks += 1
        scanned_looks += int(kind == "look")
        if look(delta) is False:
            entry["input_status"] = "unconfirmed"
            return "look_unconfirmed", current, None, current_goal["score"]
        entry["input_status"] = "sent"
        current, heading, score = capture()
        changed = _look_changed(before, current)
        entry.update(to_view=memory.identify(current), view_changed=changed)
        # 纯扫视不产生空间位移；低纹理只代表未知，继续使用剩余的有限观察预算。
        if changed is False:
            return "look_no_change", current, heading, score
        return None, current, heading, score

    def restore_camera(event, current, heading, score):
        nonlocal restore_debug

        def record_failure(stage, residual=None):
            nonlocal restore_debug
            expected = event["views"][0]
            pose = _pose(expected, current)
            details = {"kind": "look_restore_check", "stage": stage, "source": event["source"],
                       "post_input_observed": stage != "look_unconfirmed",
                       "pose": ({key: value.tolist() if isinstance(value, np.ndarray) else value
                                 for key, value in pose.items()} if pose else None),
                       "background_distance": residual["distance"] if residual else None,
                       "background_sectors": ([{"column": key[0], "row": key[1], "distance": value}
                                               for key, value in residual["sectors"].items()]
                                              if residual else None)}
            trace.append(details)
            if memory.path:
                restore_debug = (expected.image.copy(), current.image.copy(), details)

        for index in range(len(event["deltas"]) - 1, -1, -1):
            status, current, heading, score = turn(-event["deltas"][index], current, "look_restore")
            if status:
                record_failure(status)
                return "look_restore_unconfirmed", current, heading, score
        expected = event["views"][0]
        residual = _return_view(expected, current)
        if not _view_restored(expected, current, residual):
            stage = ("pose_unlocalized" if _pose(expected, current) is None else
                     "background_unlocalized" if residual is None else
                     "background_distance" if residual["distance"] > 2.5 else
                     "background_rotation" if abs(residual["pose"]["rotation"]) >= 3 else
                     "background_correlation")
            record_failure(stage, residual)
            return "look_restore_unconfirmed", current, heading, score
        if memory.identify(current) != event["source"]:
            record_failure("source_node", residual)
            return "look_restore_unconfirmed", current, heading, score
        return None, current, heading, score

    def scan(current, heading, score, node):
        """只查看有限重叠视图；未找到目标时核验恢复，不假设转过固定角度。"""
        event = {"kind": "look", "source": node, "views": [current], "deltas": []}
        looked.add(node)
        # 留出恢复脉冲；全任务最多发起64次扫描脉冲，恢复仍独立核验。
        for _ in range(min(32, max(0, 64 - scanned_looks))):
            status, current, heading, score = turn(100, current, "look")
            if status:
                return status, current, heading, score, node
            event["deltas"].append(100)
            event["views"].append(current)
            current_node = memory.identify(current)
            looked.add(current_node)
            if approaching:
                # 镜头事件留在运行栈中，返回旧空间路径前必须先恢复旧视图。
                stack.append(event)
                return None, current, heading, score, current_node
            if _view_restored(event["views"][0], current, _return_view(event["views"][0], current)):
                return None, current, heading, score, node
        status, current, heading, score = restore_camera(event, current, heading, score)
        return status, current, heading, score, node

    def visual_return(source_view, current, heading, score, hint, kind="backtrack"):
        """朝向未知时只做短图像伺服；每个失败探测须先核验撤回，不能盲猜长按。"""
        residual = _return_view(source_view, current)
        if residual is None:
            return "backtrack_unlocalized", current, heading, score
        probe_seconds = min(.08, step_seconds * .4)
        seconds = probe_seconds
        failed = set()
        for _ in range(12):
            if _view_restored(source_view, current, residual):
                return "confirmed", current, heading, score
            key = next((key for key in (hint, *"wasd") if key not in failed), None)
            if key is None:
                break
            before = current
            if not act(key, seconds):
                return "move_unconfirmed" if moves < max_moves else "limit", current, heading, score
            current, heading, score = capture()
            finished = finish_target(current, score)
            if finished is not None:
                return finished, current, heading, score
            candidate = _return_view(source_view, current)
            trace.append({"kind": f"{kind}_probe", "key": key, "seconds": seconds,
                          "distance": candidate["distance"] if candidate is not None else None})
            if _view_restored(source_view, current, candidate):
                return "confirmed", current, heading, score
            if _view_descent(residual, candidate):
                speed = (residual["distance"] - candidate["distance"]) / seconds
                seconds = float(np.clip(candidate["distance"] / speed * .65,
                                        min(.04, probe_seconds), probe_seconds))
                residual = candidate
                failed.clear()
                hint = key
                continue
            # 不改善的探测只允许回到刚才实际看到的视图，再尝试其他短方向。
            restore = _return_view(before, current)
            duration = seconds * .8
            for _ in range(3):
                if _view_restored(before, current, restore):
                    break
                if restore is None or not act(_OPPOSITE[key], duration):
                    return "backtrack_unconfirmed", current, heading, score
                previous = restore
                current, heading, score = capture()
                finished = finish_target(current, score)
                if finished is not None:
                    return finished, current, heading, score
                restore = _return_view(before, current)
                trace.append({"kind": f"{kind}_probe_restore", "key": _OPPOSITE[key],
                              "seconds": duration, "distance": restore["distance"] if restore else None})
                if not _view_restored(before, current, restore) and not _view_descent(previous, restore):
                    return "backtrack_unconfirmed", current, heading, score
                duration = max(min(.02, seconds), duration * .4)
            if not _view_restored(before, current, restore):
                return "backtrack_unconfirmed", current, heading, score
            residual = _return_view(source_view, current)
            if residual is None:
                return "backtrack_unlocalized", current, heading, score
            failed.add(key)
        return "backtrack_unconfirmed", current, heading, score

    try:
        current, heading, score = capture()
        node = memory.identify(current)
        while moves < max_moves:
            finished = finish_target(current, score)
            if finished is not None:
                return finished
            if align_target and look is not None and not camera_locked and score >= threshold:
                gx, gy, gw, gh = current_goal["bbox"]
                horizontal = (gx + gw / 2) / _SIZE[0] - .5
                delta = 100 if horizontal > 0 else -100
                if abs(horizontal) > .12 and (node, delta) not in alignment_attempts:
                    if alignment_looks >= 12:
                        return finish("alignment_limit", node, score)
                    # 恢复无路的对准视图后，继续尝试其他分支，不重复同一镜头往返。
                    alignment_attempts.add((node, delta))
                    event = {"kind": "look", "source": node, "views": [current], "deltas": [delta]}
                    status, current, heading, score = turn(delta, current, "align_target")
                    alignment_looks += 1
                    event["views"].append(current)
                    stack.append(event)
                    node = memory.identify(current)
                    if status and status != "look_no_change":
                        return finish(status, node, score)
                    if score < threshold:
                        return finish("alignment_target_lost", node, score)
                    gx, gy, gw, gh = current_goal["bbox"]
                    remaining = abs((gx + gw / 2) / _SIZE[0] - .5)
                    # 纯转镜头以同一强匹配地标趋近画面中央核验，不用它证明人物位移。
                    if (abs(horizontal) - remaining) * _SIZE[0] < 1.5:
                        return finish(status or "alignment_no_progress", node, score)
                    trace[-1]["target_alignment_confirmed"] = True
                    continue
            candidates = scene_directions(current.image, approaching=approaching)
            if (look is not None and not camera_locked and not approaching and node not in looked
                    and scanned_looks < 64 and (moves == 0 or not candidates["directions"]
                                       or (trace and trace[-1]["kind"] == "blocked"))):
                status, current, heading, score, node = scan(current, heading, score, node)
                if status:
                    return finish(status, node, score)
                continue
            tried = memory.tried.setdefault(node, set())
            attempts = memory.nodes[node]["attempts"]
            memory.nodes[node]["dead_end"] = candidates["status"] == "no_visible_exit"
            # 目标可见但未到达时继续视觉接近，不围着旧缓存的“目标视图节点”循环。
            known_path = None if approaching else memory.path_to_goal(node, goal_id)
            key = None
            recorded_key = None
            recorded_seconds = None
            expected_node = None
            if known_path:
                recorded_key, edge = known_path[0]
                recorded_seconds = edge.get("seconds")
                # 旧边没有实际脉冲时长，不能用本次默认时长猜测重放距离。
                key = (_directed_key(recorded_key, edge["heading"], heading, camera_locked)
                       if recorded_seconds is not None else None)
                if key is None:
                    before = current
                    before_heading = heading
                    status, current, heading, score = visual_return(
                        memory.nodes[edge["target"]]["appearance"], current, heading, score,
                        recorded_key, kind="known_path")
                    if isinstance(status, dict):
                        return status
                    if status != "confirmed" or memory.identify(current) != edge["target"]:
                        return finish("known_path_unconfirmed", node, score)
                    trace.append({"kind": "advance", "from": node, "to": edge["target"],
                                  "visual_servo": True})
                    # 图像伺服可能含多次不同方向的脉冲，不能当作一次定时移动倒放。
                    stack.append((node, before, recorded_key, before_heading, None))
                    alignment_attempts.clear()
                    node = edge["target"]
                    continue
                expected_node = edge["target"]
            else:
                # 优先尚未探索的分支；同一视图下每个方向本轮只试一次。
                preference = ("w", "a", "d")
                if approaching and last_seen_goal is not None:
                    gx, gy, gw, gh = last_seen_goal["bbox"]
                    horizontal = (gx + gw / 2) / _SIZE[0] - .5
                    if horizontal < -.12:
                        preference = ("a", "w", "d")
                    elif horizontal > .12:
                        preference = ("d", "w", "a")
                order = sorted(preference, key=lambda direction: (
                    (0 if direction == preference[0] else 1) if approaching else 0,
                    attempts.get(direction, 0), preference.index(direction)))
                # 不马上用相反横移撤销刚走的绕障分支；返回原路必须走核验回退。
                last_motion = stack[-1] if stack and isinstance(stack[-1], tuple) else None
                entry_reverse = _directed_key(_OPPOSITE[last_motion[2]], last_motion[3], heading,
                                              camera_locked) if last_motion else None
                key = next((direction for direction in order if direction in candidates["directions"]
                            and direction not in tried and direction != entry_reverse), None)
            if key is None:
                if not stack:
                    status = "uncertain_floor" if candidates["status"] == "uncertain_floor" else "exhausted"
                    return finish(status, node, score)
                event = stack.pop()
                if isinstance(event, dict):
                    status, current, heading, score = restore_camera(event, current, heading, score)
                    if status or memory.identify(current) != event["source"]:
                        return finish("look_restore_unconfirmed", node, score)
                    node = event["source"]
                    continue
                source, source_view, action, source_heading, source_seconds = event
                reverse = (_directed_key(_OPPOSITE[action], source_heading, heading, camera_locked)
                           if source_seconds is not None else None)
                if reverse is None:
                    status, current, heading, score = visual_return(
                        source_view, current, heading, score, _OPPOSITE[action])
                    if isinstance(status, dict):
                        return status
                    if status != "confirmed" or memory.identify(current) != source:
                        return finish(status if status != "confirmed" else "backtrack_unconfirmed", node, score)
                    # 探测可能包含多个方向，不能把复合路径伪记成一条已知方向边。
                    trace.append({"kind": "backtrack", "from": node, "to": source, "visual_servo": True})
                    node = source
                    backtracks += 1
                    continue
                # 初始回退只走八成，再依据源图残差补短步；每步必须更接近已知场景。
                pose = _pose(source_view, current)
                if pose is None or abs(pose["rotation"]) > 8:
                    return finish("backtrack_unlocalized", node, score)
                prior_distance = pose["distance"]
                duration = source_seconds * .8
                reverse_heading = heading
                for correction in range(4):
                    if not act(reverse, duration):
                        return finish("move_unconfirmed" if moves < max_moves else "limit", node, score)
                    current, heading, score = capture()
                    finished = finish_target(current, score)
                    if finished is not None:
                        return finished
                    pose = _pose(source_view, current)
                    if pose and pose["distance"] <= 2.5 and abs(pose["rotation"]) < 3:
                        memory.nodes[node]["edges"][reverse] = {"target": source, "heading": reverse_heading}
                        if correction == 0:
                            memory.nodes[node]["edges"][reverse]["seconds"] = duration
                        trace.append({"kind": "backtrack", "from": node, "to": source, "key": reverse})
                        node = source
                        backtracks += 1
                        break
                    if pose is None or abs(pose["rotation"]) > 8 or pose["distance"] >= prior_distance - .5:
                        return finish("backtrack_unconfirmed", node, score)
                    duration = float(np.clip(source_seconds * pose["distance"] / max(prior_distance, 1),
                                             min(.04, source_seconds * .4), source_seconds * .4))
                    prior_distance = pose["distance"]
                    reverse = _directed_key(_OPPOSITE[action], source_heading, heading, camera_locked)
                    if reverse is None:
                        return finish("camera_heading_required", node, score)
                else:
                    return finish("backtrack_unconfirmed", node, score)
                continue
            tried.add(key)
            attempts[key] = attempts.get(key, 0) + 1
            before, before_heading = current, heading
            before_position = current_position
            if report:
                report(f"视觉探索节点 {node}，尝试方向 {key}；已尝试 {','.join(sorted(tried))}")
            duration = (recorded_seconds if recorded_seconds is not None else
                        min(step_seconds, .12) if key == "w" and candidates.get("near_forward") else step_seconds)
            if not act(key, duration):
                return finish("move_unconfirmed" if moves < max_moves else "limit", node, score)
            current, heading, score = capture()
            finished = finish_target(current, score)
            if finished is not None:
                target = finished["node"]
                pose = _pose(before, current)
                if pose and pose["distance"] >= 1.5 and abs(pose["rotation"]) <= 8:
                    memory.nodes[node]["edges"][key] = {"target": target, "heading": before_heading,
                                                        "seconds": duration}
                    trace.append({"kind": "advance", "from": node, "to": target, "key": key})
                return finished
            pose = _pose(before, current)
            map_distance = None
            if locate_position is not None:
                if before_position is None or current_position is None:
                    return finish("motion_unlocalized", node, score)
                map_distance = float(np.linalg.norm(current_position - before_position))
                trace.append({"kind": "map_motion", "key": key,
                              "from": before_position.tolist(), "to": current_position.tolist(),
                              "distance": map_distance})
            elif pose is None:
                return finish("motion_unlocalized", node, score)
            if pose and (abs(pose["rotation"]) > 8 or not .8 < pose["scale"] < 1.25):
                return finish("camera_changed", node, score)
            if camera_locked and heading is not None and before_heading is not None:
                difference = (heading - before_heading + 180) % 360 - 180
                if abs(difference) > 8:
                    return finish("camera_changed", node, score)
            if map_distance is not None and 1. < map_distance < 2.:
                # 地图小位移尚不明确时，保留通过原运动/镜头门槛的独立背景证据。
                # 地图明确未推进（<=1px）仍走受阻分支，不由背景动画覆盖。
                if pose is None or pose["distance"] < 1.5:
                    return finish("motion_unlocalized", node, score)
                trace[-1].update(confirmed_by="background", background_distance=pose["distance"])
            if (map_distance <= 1. if map_distance is not None else pose["distance"] < 1.5):
                blocked += 1
                trace.append({"kind": "blocked", "node": node, "key": key})
                if expected_node is not None:
                    memory.nodes[node]["edges"].pop(recorded_key, None)
                continue
            target = memory.identify(current)
            if expected_node is not None and target != expected_node:
                return finish("known_path_unconfirmed", node, score)
            if target == node:
                # 位移已通过背景特征核验，但仍落在同一场景节点容差内；允许继续小步。
                # 只移除成功方向，本节点已确认撞墙的其他方向仍保持抑制。
                tried.discard(key)
            elif pose is not None:
                memory.nodes[node]["edges"][key] = {"target": target, "heading": before_heading,
                                                    "seconds": duration}
            trace.append({"kind": "advance", "from": node, "to": target, "key": key})
            stack.append((node, before, key, before_heading, duration))
            alignment_attempts.clear()
            node = target
        return finish("limit", node, score)
    finally:
        stop()
        memory.save()
        if restore_debug is not None:
            for name, image in zip(("expected", "current"), restore_debug[:2]):
                ok, encoded = cv2.imencode(".png", image)
                if not ok:
                    raise ValueError("无法编码镜头恢复诊断图片")
                memory.path.joinpath(f"look-restore-{name}.png").write_bytes(encoded.tobytes())
            memory.path.joinpath("look-restore-check.json").write_text(
                json.dumps(restore_debug[2], ensure_ascii=False), encoding="utf-8")
