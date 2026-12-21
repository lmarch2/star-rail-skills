"""从游戏地图建立本地通行图并规划；坐标始终使用首次地图截图的像素空间。

根据玩家邻域学习的楼层色阶是地图的初步解释，不是碰撞检测。未知像素不参与寻路，
实际走通的段更新本地图。临时阻挡只在本轮有效，失败历史在后续规划中作为软代价。
"""
import heapq
import json
import math
from pathlib import Path

import cv2
import numpy as np


UNKNOWN = -1
BLOCKED = 0
WALKABLE = 1


def _bgr(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image[:, :, :3]


def _floor_appearance(image, player=None):
    """从角色邻域估计当前楼层色阶，而非把面积最大的纸色背景当成地面。"""
    bgr = _bgr(image)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    opaque = image[:, :, 3] >= 240 if image.ndim == 3 and image.shape[2] == 4 else np.ones(gray.shape, bool)
    neutral = (hsv[:, :, 1] < 45) & opaque
    sample = neutral & (gray >= 30) & (gray <= 225)
    if player is not None:
        yy, xx = np.indices(gray.shape)
        radius = np.hypot(xx - player[0], yy - player[1])
        sample &= (radius >= 8) & (radius <= 36)
    values = gray[sample]
    if not values.size:
        return None
    histogram = np.convolve(np.bincount(values, minlength=256), np.ones(7), mode="same")
    mode = int(np.argmax(histogram[30:226]) + 30)
    # Live HSR maps use dark active-floor polygons on light paper. At a wall
    # corner the arrow can cover most of the floor and its surrounding ring is
    # dominated by paper. Keep a substantial dark floor peak in that situation.
    dark = values[(values >= 35) & (values <= 110)]
    if player is not None and dark.size >= max(20, values.size * .04):
        mode = int(np.argmax(histogram[35:111]) + 35)
    if mode < 128:
        low, high = max(20, mode - 35), min(130, mode + 35)
    else:
        low, high = max(85, mode - 45), min(237, mode + 35)
    return {"floor_value": mode, "min_value": low, "max_value": high}


def extract_traversability(image, player=None, appearance=None):
    """以当前楼层色阶区分通路、障碍和未知；扩图复用已采集的地面外观。"""
    bgr = _bgr(image)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    opaque = image[:, :, 3] >= 240 if image.ndim == 3 and image.shape[2] == 4 else np.ones(gray.shape, bool)
    neutral = (hsv[:, :, 1] < 45) & opaque
    appearance = appearance or _floor_appearance(image, player)
    if appearance is None:
        return np.full(gray.shape, UNKNOWN, np.int8)
    low, high = appearance["min_value"], appearance["max_value"]
    states = np.full(gray.shape, UNKNOWN, np.int8)
    states[neutral] = BLOCKED
    # The translucent cyan camera fan changes saturation, not floor geometry;
    # accept its low-saturation floor pixels only inside the learned gray band.
    surface = neutral | (opaque & (hsv[:, :, 0] >= 78) & (hsv[:, :, 0] <= 104)
                         & (hsv[:, :, 1] < 150))
    # The yellow task-search disk is translucent: its blue channel retains
    # the underlying floor/wall contrast. Undo its gold blend before applying
    # the same learned floor band; do not fill the search disk as open space.
    yellow = (opaque & (hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 30)
              & (hsv[:, :, 1] >= 45))
    red_blue = bgr[:, :, 2].astype(np.int16) - bgr[:, :, 0]
    green_blue = bgr[:, :, 1].astype(np.int16) - bgr[:, :, 0]
    # Match the search disk's channel balance, not arbitrary yellow UI/icons.
    yellow &= np.abs(green_blue - red_blue * (150 / 190.5)) <= 5
    floor_value = gray
    if np.any(yellow):
        blue = bgr[:, :, 0][yellow].astype(np.float32)
        red = bgr[:, :, 2][yellow].astype(np.float32)
        alpha = np.clip((red - blue) / 190.5, 0, 2 / 3)
        floor_value = gray.astype(np.float32)
        floor_value[yellow] = blue / (1 - alpha)
        states[yellow] = BLOCKED
        surface |= yellow
    states[surface & (floor_value >= low) & (floor_value <= high)] = WALKABLE
    if player is not None and appearance["floor_value"] < 128:
        # The map camera fan raises gray-63 floor to gray 104..118 beside
        # anchors, cutting the player's narrow exit. Its red channel stays in
        # the learned floor band; bright wall outlines remain above it.
        px, py = np.rint(player).astype(int)
        x1, x2 = max(0, px - 70), min(gray.shape[1], px + 71)
        y1, y2 = max(0, py - 70), min(gray.shape[0], py + 71)
        local_hsv = hsv[y1:y2, x1:x2]
        red = bgr[y1:y2, x1:x2, 2]
        yy, xx = np.ogrid[y1:y2, x1:x2]
        fan_floor = ((xx - player[0]) ** 2 + (yy - player[1]) ** 2 <= 70 ** 2)
        fan_floor &= ((local_hsv[:, :, 0] >= 78) & (local_hsv[:, :, 0] <= 104)
                      & (local_hsv[:, :, 1] >= 45) & (local_hsv[:, :, 1] < 150)
                      & (red >= low) & (red <= high) & opaque[y1:y2, x1:x2])
        states[y1:y2, x1:x2][fan_floor] = WALKABLE
    # Low-contrast stair/floor strokes must not cut a room into disconnected
    # strips. Only close tiny gaps near the floor band; bright boundary walls
    # and paper remain blocked even when floor exists on both sides.
    free = np.uint8(states == WALKABLE)
    closed = cv2.morphologyEx(free, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    detail_high = high + 25 if appearance["floor_value"] < 128 else high
    states[(closed != 0) & surface & (floor_value >= low) & (floor_value <= detail_high)] = WALKABLE
    cyan = cv2.inRange(hsv, (82, 130, 130), (101, 255, 255))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(cyan)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if not (15 <= area <= 650 and 5 <= width <= 42 and 5 <= height <= 42):
            continue
        center = centers[label]
        if player is not None and np.linalg.norm(center - player) > 24:
            continue
        # 仅补被玩家箭头盖住的小片地面；周围没有已见通路时保留未知。
        patch = np.uint8(labels == label)
        ring = cv2.dilate(patch, np.ones((9, 9), np.uint8)) - patch
        if np.mean(free[ring != 0]) >= .55:
            filled = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            states[(filled != 0) & opaque] = WALKABLE
    if player is not None:
        # 同时用于冷初始化和已注册视野更新，不能让旧缓存保留箭头遮挡形成的断路。
        # 与定位箭头的色相范围一致，排除邻近传送锚点的蓝色连接边缘。
        cyan = cv2.inRange(hsv, (78, 130, 130), (101, 255, 255))
        _, labels, stats, centers = cv2.connectedComponentsWithStats(cyan)
        for label in range(1, len(stats)):
            if stats[label, cv2.CC_STAT_AREA] <= 650 and np.linalg.norm(centers[label] - player) < 15:
                arrow = np.uint8(labels == label)
                fringe = cv2.dilate(arrow, np.ones((5, 5), np.uint8)) != 0
                occlusion = (states == UNKNOWN) | (gray < appearance["min_value"])
                states[((arrow != 0) | (fringe & occlusion)) & opaque] = WALKABLE
    return states


def _line_cells(start, end):
    """Supercover，包括恰好经过格点时两侧的格子，防止斜穿墙角。"""
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    nx, ny = abs(dx), abs(dy)
    sx, sy = int(np.sign(dx)), int(np.sign(dy))
    ix = iy = 0
    yield x, y
    while ix < nx or iy < ny:
        decision = (1 + 2 * ix) * ny - (1 + 2 * iy) * nx
        if decision == 0:
            yield x + sx, y
            yield x, y + sy
            x, y = x + sx, y + sy
            ix, iy = ix + 1, iy + 1
        elif decision < 0:
            x, ix = x + sx, ix + 1
        else:
            y, iy = y + sy, iy + 1
        yield x, y


class NavigationMap:
    def __init__(self, states, cell_size=4, clearance=3, origin=(0, 0), image=None, appearance=None):
        self.states = np.asarray(states, dtype=np.int8).copy()
        self.cell_size = int(cell_size)
        self.clearance = float(clearance)
        self.origin = np.asarray(origin, dtype=float)
        self.image = _bgr(image).copy() if image is not None else None
        self.appearance = appearance
        self.traversed = []
        self.failed_segments = []
        self.failed_history = []
        self._temporary = np.zeros(self.states.shape, np.uint8)
        self._grid_cache = None
        self._distance_cache = None
        self._escape_origin = None
        self._escape_goal = None
        self._penalty_cache = None

    @classmethod
    def from_mask(cls, mask, cell_size=4, clearance=3, origin=(0, 0)):
        """布尔/0、1 掩码代表已知障碍和通路；int8 -1 可显式表示未知。"""
        return cls(mask, cell_size=cell_size, clearance=clearance, origin=origin)

    @classmethod
    def from_screenshot(cls, image, viewport=None, cell_size=4, clearance=3, player=None):
        if viewport is not None:
            x, y, width, height = map(int, viewport)
            image = image[y:y + height, x:x + width]
            if player is not None:
                player = np.asarray(player) - [x, y]
        appearance = _floor_appearance(image, player)
        states = extract_traversability(image, player, appearance)
        return cls(states, cell_size, clearance, image=image, appearance=appearance)

    @property
    def grid(self):
        if self._grid_cache is None:
            free = np.uint8((self.states == WALKABLE) & (self._temporary == 0))
            if self.clearance:
                # Pad keeps map/canvas edges equivalent to unseen space.
                distance = self._distance_field()
                free = np.uint8(distance > self.clearance)
            size = self.cell_size
            height, width = free.shape
            padded = np.zeros((math.ceil(height / size) * size, math.ceil(width / size) * size), np.uint8)
            padded[:height, :width] = free
            # A cell is passable only if its whole area is clear.
            self._grid_cache = padded.reshape(padded.shape[0] // size, size,
                                              padded.shape[1] // size, size).min(axis=(1, 3)).astype(bool)
        return self._grid_cache

    def _cell(self, point):
        return tuple(np.floor((np.asarray(point) - self.origin) / self.cell_size).astype(int))

    def _point(self, cell):
        return (self.origin + (np.asarray(cell) + .5) * self.cell_size).tolist()

    def _free_cell(self, cell):
        x, y = cell
        return 0 <= y < self.grid.shape[0] and 0 <= x < self.grid.shape[1] and self.grid[y, x]

    def _distance_field(self):
        if self._distance_cache is None:
            free = np.uint8((self.states == WALKABLE) & (self._temporary == 0))
            self._distance_cache = cv2.distanceTransform(np.pad(free, 1), cv2.DIST_L2,
                                                        cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        return self._distance_cache

    @property
    def penalties(self):
        if self._penalty_cache is None:
            penalties = np.zeros(self.grid.shape, np.float32)
            size = self.cell_size
            for entry in self.failed_history:
                start, end = np.asarray(entry["start"]), np.asarray(entry["end"])
                delta = end - start
                center = start + delta / np.linalg.norm(delta) * (self.clearance + size * 2)
                cx, cy = self._cell(center)
                radius = 4
                x1, y1 = max(0, cx - radius), max(0, cy - radius)
                x2, y2 = min(penalties.shape[1], cx + radius + 1), min(penalties.shape[0], cy + radius + 1)
                yy, xx = np.mgrid[y1:y2, x1:x2]
                distance = np.hypot(xx - cx, yy - cy)
                penalties[y1:y2, x1:x2] += np.maximum(0, radius - distance) * min(6, entry["count"] * 2)
            self._penalty_cache = penalties
        return self._penalty_cache

    def _has_penalty(self, start, end):
        return bool(self.failed_history and any(self.penalties[y, x] > 0
                    for x, y in _line_cells(self._cell(start), self._cell(end))
                    if 0 <= y < self.grid.shape[0] and 0 <= x < self.grid.shape[1]))

    def is_walkable(self, point):
        return bool(self._free_cell(self._cell(point)))

    def line_clear(self, start, end, *, precise=False):
        if precise:
            # Arrival checks the actual short footprint, rather than every
            # pixel in each 4px planning cell touched by that footprint.
            first, last = (tuple(np.floor(np.asarray(point) - self.origin).astype(int))
                           for point in (start, end))
            pixels = np.asarray(list(_line_cells(first, last)), dtype=int)
            if (np.any(pixels < 0) or np.any(pixels[:, 0] >= self.states.shape[1])
                    or np.any(pixels[:, 1] >= self.states.shape[0])):
                return False
            x, y = pixels.T
            return bool(np.all(self._distance_field()[y, x] > self.clearance))
        if all(self._free_cell(cell) for cell in _line_cells(self._cell(start), self._cell(end))):
            return True
        return self._escape_origin is not None and self._escape_clear(start, end)

    def _escape_clear(self, start, end):
        """Exit a conservative cell boundary toward safe space without crossing raw walls."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        radius = max(12, self.clearance * 2 + self.cell_size * 3)
        if max(np.linalg.norm(start - self._escape_origin), np.linalg.norm(end - self._escape_origin)) > radius:
            return False
        free = np.uint8((self.states == WALKABLE) & (self._temporary == 0))
        first, last = (tuple(np.floor(point - self.origin).astype(int)) for point in (start, end))
        pixels = np.asarray(list(_line_cells(first, last)), dtype=int)
        if (np.any(pixels < 0) or np.any(pixels[:, 0] >= free.shape[1])
                or np.any(pixels[:, 1] >= free.shape[0])):
            return False
        x, y = pixels.T
        if not np.all(free[y, x]):
            return False
        # The exception exists only for a short connection to the nearest safe
        # cell, not an alternative navigation mode through narrow corridors.
        return bool(self._escape_goal is not None
                    and np.linalg.norm(end - self._escape_goal) <= np.linalg.norm(start - self._escape_goal) + .1)

    def nearest_walkable(self, point, max_distance=12):
        if self.is_walkable(point):
            return list(map(float, point))
        x, y = self._cell(point)
        radius = math.ceil(max_distance / self.cell_size) + 1
        candidates = []
        for yy in range(max(0, y - radius), min(self.grid.shape[0], y + radius + 1)):
            for xx in range(max(0, x - radius), min(self.grid.shape[1], x + radius + 1)):
                if self.grid[yy, xx]:
                    candidate = self._point((xx, yy))
                    distance = float(np.linalg.norm(np.asarray(candidate) - point))
                    if distance <= max_distance:
                        candidates.append((distance, candidate))
        return min(candidates)[1] if candidates else None

    def plan(self, start, goal, _allow_escape=True):
        """返回含起终点的 A* 路线；无已知通路时返回空列表，不穿越未知。"""
        self._escape_origin = None
        self._escape_goal = None
        source, target = self._cell(start), self._cell(goal)
        if not self._free_cell(target):
            return []
        isolated = False
        if _allow_escape and self._free_cell(source):
            # Clearance can leave a few connected arrow cells stranded from
            # the floor. Bound the search so normal routes pay only a few cells.
            component, pending = {source}, [source]
            while pending and len(component) <= 4:
                cx, cy = pending.pop()
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    neighbor = cx + dx, cy + dy
                    if neighbor not in component and self._free_cell(neighbor):
                        component.add(neighbor)
                        pending.append(neighbor)
            isolated = len(component) <= 4 and target not in component
        if not self._free_cell(source) or isolated:
            if not _allow_escape:
                return []
            # The actual player may stand just inside an inflated obstacle or
            # a conservative cell boundary after calibration. Connect that
            # observed position to safe space using raw floor geometry.
            self._escape_origin = np.asarray(start, float)
            radius = max(12, self.clearance * 2 + self.cell_size * 3)
            candidates = []
            cx, cy = source
            count = math.ceil(radius / self.cell_size)
            for yy in range(max(0, cy - count), min(self.grid.shape[0], cy + count + 1)):
                for xx in range(max(0, cx - count), min(self.grid.shape[1], cx + count + 1)):
                    if self.grid[yy, xx]:
                        point = self._point((xx, yy))
                        distance = float(np.linalg.norm(np.asarray(point) - start))
                        if distance <= radius:
                            candidates.append((distance, point))
            for _, point in sorted(candidates):
                self._escape_origin = np.asarray(start, float)
                self._escape_goal = np.asarray(point, float)
                if self._escape_clear(start, point):
                    path = self.plan(point, goal, _allow_escape=False)
                    self._escape_origin = np.asarray(start, float)
                    self._escape_goal = np.asarray(point, float)
                    if path:
                        return [list(map(float, start))] + path
            self._escape_origin = None
            return []
        if self.line_clear(start, goal) and not self._has_penalty(start, goal):
            return [list(map(float, start)), list(map(float, goal))]
        queue = [(math.dist(source, target), 0., source)]
        previous = {}
        scores = {source: 0.}
        while queue:
            _, cost, current = heapq.heappop(queue)
            if cost != scores[current]:
                continue
            if current == target:
                cells = [current]
                while current != source:
                    current = previous[current]
                    cells.append(current)
                points = [list(map(float, start))]
                points.extend(self._point(cell) for cell in reversed(cells[1:-1]))
                points.append(list(map(float, goal)))
                return self._simplify(points)
            cx, cy = current
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                neighbor = cx + dx, cy + dy
                if not self._free_cell(neighbor):
                    continue
                if dx and dy and not (self._free_cell((cx + dx, cy)) and self._free_cell((cx, cy + dy))):
                    continue
                step_cost = math.sqrt(2) if dx and dy else 1
                new_cost = cost + step_cost * (1 + (self.penalties[neighbor[1], neighbor[0]] if self.failed_history else 0))
                if new_cost < scores.get(neighbor, math.inf):
                    scores[neighbor] = new_cost
                    previous[neighbor] = current
                    heapq.heappush(queue, (new_cost + math.dist(neighbor, target), new_cost, neighbor))
        return []

    def fill_target_marker(self, target):
        """仅补有周边地面证据的小彩色目标图标，不吸附或擦除任意未知目标。"""
        if self.image is None or self.is_walkable(target):
            return False
        pixel = np.asarray(target, float) - self.origin
        hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        # The search disk's center has an opaque gold star around the cyan
        # icon. Fill its contour only when its surrounding floor is observed;
        # the much larger outer search ring and walls remain untouched.
        gold = np.uint8((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 30)
                        & (hsv[:, :, 1] >= 45)
                        & (self.image[:, :, 2].astype(np.int16)
                           - self.image[:, :, 0] >= 140))
        contours, _ = cv2.findContours(gold, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if (not (5 <= width <= 100 and 5 <= height <= 100)
                    or not (.15 <= cv2.contourArea(contour) / (width * height) <= .5)
                    or cv2.pointPolygonTest(contour, tuple(pixel), False) < 0):
                continue
            patch = np.zeros(self.states.shape, np.uint8)
            cv2.drawContours(patch, [contour], -1, 1, cv2.FILLED)
            ring = cv2.dilate(patch, np.ones((9, 9), np.uint8)) - patch
            if np.any(ring) and np.mean(self.states[ring != 0] == WALKABLE) >= .65:
                self.states[patch != 0] = WALKABLE
                self._grid_cache = None
                self._distance_cache = None
                return True
        colored = np.uint8((hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 90))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(colored)
        for label in range(1, count):
            x, y, width, height, area = stats[label]
            if not (12 <= area <= 1400 and 5 <= width <= 48 and 5 <= height <= 48
                    and x - 1 <= pixel[0] <= x + width and y - 1 <= pixel[1] <= y + height):
                continue
            patch = np.zeros(self.states.shape, np.uint8)
            cv2.rectangle(patch, (x, y), (x + width - 1, y + height - 1), 1, -1)
            ring = cv2.dilate(patch, np.ones((15, 15), np.uint8)) - cv2.dilate(patch, np.ones((3, 3), np.uint8))
            if np.any(ring) and np.mean(self.states[ring != 0] == WALKABLE) >= .65:
                # Include the icon's thin antialiased outline, not arbitrary
                # walls or an expanded goal radius.
                patch = cv2.dilate(patch, np.ones((3, 3), np.uint8))
                self.states[patch != 0] = WALKABLE
                self._grid_cache = None
                self._distance_cache = None
                return True
        return False

    def _simplify(self, points):
        result = [points[0]]
        current = 0
        while current < len(points) - 1:
            furthest = current + 1
            for index in range(current + 2, len(points)):
                if (not self.line_clear(points[current], points[index])
                        or self._has_penalty(points[current], points[index])):
                    break
                furthest = index
            result.append(points[furthest])
            current = furthest
        return result

    def block_segment(self, start, end, *, occupied=None):
        """在失败方向前方标一个局部阻挡，不封死当前位置或整条远距离路线。"""
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length == 0:
            return
        radius = 1
        # Clearance and cell aggregation already widen the contact pixel.
        # Do not project a failed short correction beyond its attempted end.
        offset = min(length, self.clearance + self.cell_size * 2)
        center = start + delta / length * offset - self.origin
        cv2.circle(self._temporary, tuple(np.rint(center).astype(int)), radius, 1, -1)
        # A reverse verification may already have left the contact. Preserve
        # the currently occupied cell, rather than erasing the old contact.
        cell_x, cell_y = self._cell(start if occupied is None else occupied)
        padding = math.ceil(self.clearance) + 1
        x1, y1 = max(0, cell_x * self.cell_size - padding), max(0, cell_y * self.cell_size - padding)
        x2 = min(self.states.shape[1], (cell_x + 1) * self.cell_size + padding)
        y2 = min(self.states.shape[0], (cell_y + 1) * self.cell_size + padding)
        self._temporary[y1:y2, x1:x2] = 0
        self.failed_segments.append([start.tolist(), end.tolist()])
        for entry in self.failed_history:
            previous = np.asarray(entry["end"]) - entry["start"]
            alignment = float(previous @ delta) / (np.linalg.norm(previous) * length)
            if np.linalg.norm(np.asarray(entry["start"]) - start) <= self.cell_size * 2 and alignment > .8:
                entry["count"] += 1
                break
        else:
            self.failed_history.append({"start": start.tolist(), "end": end.tolist(), "count": 1})
        self._penalty_cache = None
        self._grid_cache = None
        self._distance_cache = None

    def clear_temporary(self):
        self._temporary.fill(0)
        self.failed_segments.clear()
        self._grid_cache = None
        self._distance_cache = None

    def mark_traversed(self, start, end):
        """实际通过的轨迹优先于地图图标；仅确认人物中心轨迹附近的小片通路。"""
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        before, after = (np.rint(point - self.origin).astype(int) for point in (start, end))
        radius = max(1, math.ceil(self.clearance))
        trace = np.zeros(self.states.shape, np.uint8)
        cv2.line(trace, tuple(before), tuple(after), 1, radius * 2 + 1)
        # A successful center trajectory is evidence, but its drawn thickness
        # cannot erase an adjacent known wall. Only fill unknown occlusion in
        # the surrounding footprint.
        self.states[(trace != 0) & (self.states == UNKNOWN)] = WALKABLE
        centerline = np.zeros(self.states.shape, np.uint8)
        cv2.line(centerline, tuple(before), tuple(after), 1, 1)
        self.states[centerline != 0] = WALKABLE
        self._temporary[trace != 0] = 0
        self.traversed.append([start.tolist(), end.tolist()])
        delta = end - start
        norm = float(delta @ delta)
        if norm:
            retained = []
            for entry in self.failed_history:
                failed_start = np.asarray(entry["start"])
                failed_delta = np.asarray(entry["end"]) - failed_start
                center = failed_start + failed_delta / np.linalg.norm(failed_delta) * (self.clearance + self.cell_size * 2)
                projection = start + delta * np.clip(float((center - start) @ delta) / norm, 0, 1)
                if np.linalg.norm(projection - center) > self.cell_size * 1.5:
                    retained.append(entry)
            self.failed_history = retained
            self._penalty_cache = None
        self._grid_cache = None
        self._distance_cache = None

    def integrate(self, image, matrix_image_to_map, viewport=None, player=None):
        """合并已配准的新视野；传入矩阵以完整 image 为源，地图坐标系不变。"""
        matrix = np.asarray(matrix_image_to_map, dtype=float).copy()
        if viewport is not None:
            x, y, width, height = map(int, viewport)
            image = image[y:y + height, x:x + width]
            matrix[:, 2] += matrix[:, :2] @ [x, y]
            if player is not None:
                player = np.asarray(player) - [x, y]
        incoming = extract_traversability(image, player, self.appearance)
        height, width = incoming.shape
        corners = np.array([[0, 0], [width, 0], [0, height], [width, height]]) @ matrix[:, :2].T + matrix[:, 2]
        size = self.cell_size
        minimum = np.floor(np.minimum(corners.min(axis=0), self.origin) / size) * size
        maximum = np.maximum(corners.max(axis=0), self.origin + self.states.shape[::-1])
        new_width, new_height = np.ceil(maximum - minimum).astype(int)
        shift_x, shift_y = np.rint(self.origin - minimum).astype(int)
        states = np.full((new_height, new_width), UNKNOWN, np.int8)
        temporary = np.zeros(states.shape, np.uint8)
        old_height, old_width = self.states.shape
        states[shift_y:shift_y + old_height, shift_x:shift_x + old_width] = self.states
        temporary[shift_y:shift_y + old_height, shift_x:shift_x + old_width] = self._temporary
        canvas = np.zeros((new_height, new_width, 3), np.uint8)
        if self.image is not None:
            canvas[shift_y:shift_y + old_height, shift_x:shift_x + old_width] = self.image
        transform = matrix.copy()
        transform[:, 2] -= minimum
        warped = cv2.warpAffine(np.uint8(incoming + 1), transform, (new_width, new_height),
                                flags=cv2.INTER_NEAREST, borderValue=0).astype(np.int8) - 1
        warped_image = cv2.warpAffine(_bgr(image), transform, (new_width, new_height))
        observed = warped != UNKNOWN
        states[observed] = warped[observed]
        canvas[observed] = warped_image[observed]
        self.states, self._temporary, self.image, self.origin = states, temporary, canvas, minimum
        self._penalty_cache = None
        self._grid_cache = None
        self._distance_cache = None

    def save(self, path):
        """区域/楼层由调用者选缓存路径；不把临时门障碍固化到下次导航。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"cell_size": self.cell_size, "clearance": self.clearance, "appearance": self.appearance,
                    "origin": self.origin.tolist(), "traversed": self.traversed,
                    "failed_history": self.failed_history}
        with path.open("wb") as file:
            np.savez_compressed(file, states=self.states,
                                image=self.image if self.image is not None else np.empty((0, 0, 3), np.uint8),
                                metadata=json.dumps(metadata))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            image = data["image"]
            result = cls(data["states"], metadata["cell_size"], metadata["clearance"],
                         metadata["origin"], image if image.size else None, metadata.get("appearance"))
        result.traversed = metadata["traversed"]
        result.failed_history = metadata.get("failed_history", [])
        return result
