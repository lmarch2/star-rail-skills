"""CPU-only map registration and minimap tracking in an automatically captured map.

Coordinates belong to the first map crop, not a particular region or map asset.
Angles use image coordinates: right is zero and positive angles point down.
"""
from pathlib import Path
import re
from time import perf_counter

import cv2
import numpy as np

from utils.navigation_levels import normalize_floor


MAP_VIEWPORT = (130 / 1920, 240 / 1080, 1280 / 1920, 690 / 1080)
MINIMAP_VIEWPORT = (40 / 1920, 51 / 1080, 200 / 1920, 200 / 1080)


def _image(value):
    if isinstance(value, (str, Path)):
        value = cv2.imdecode(np.frombuffer(Path(value).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if value is None:
            raise ValueError("无法读取导航截图")
    if value.ndim == 2:
        return cv2.cvtColor(value, cv2.COLOR_GRAY2BGR)
    return value[:, :, :3]


def viewport_box(image, viewport):
    """Convert xywh in normalized or pixel coordinates into an image rectangle."""
    values = np.asarray(viewport, float)
    if np.max(values) <= 1:
        values *= [image.shape[1], image.shape[0], image.shape[1], image.shape[0]]
    x, y, width, height = np.rint(values).astype(int)
    return int(x), int(y), int(width), int(height)


def _crop(image, box):
    x, y, width, height = box
    return image[y:y + height, x:x + width]


def _cyan(image):
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (78, 150, 130), (101, 255, 255))


def _structure(image, center=None, screen_scale=1., strong_edges=False):
    """Road geometry, excluding colored UI glyphs whose size is not map scale."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    icons = cv2.dilate(np.uint8(saturation > (100 if center is not None else 65)),
                       np.ones((7, 7), np.uint8))
    visible = np.uint8((gray > 3) & (icons == 0))
    if center is not None:
        yy, xx = np.indices(gray.shape)
        radius = np.hypot(xx - center[0], yy - center[1])
        visible &= np.uint8((radius > 23 * screen_scale) & (radius < min(gray.shape) * .42))
    # The minimap's paper is transparent: building/NPC edges from the main
    # scene can show through. Its bright road outline survives this stronger
    # contrast selection; keep the original mode for faint road textures.
    edges = cv2.Canny(gray, 100, 200) if strong_edges else cv2.Canny(gray, 40, 100)
    edges[visible == 0] = 0
    return gray, edges, visible


def _dark_layout(gray):
    """Separate the dark map body from paper background and faded other floors."""
    valid = np.uint8(gray > 3)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    values = blurred[valid != 0]
    if not values.size:
        return np.zeros_like(gray), valid
    threshold, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return np.uint8((blurred < threshold * .7) & (valid != 0)), valid


def _arrow(image, scale=1., central=False, stable_center=False, _cleaned_mask=None):
    """Find the player arrow, excluding offscreen rings and noncentral minimap icons."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # 玩家实心sprite与蓝色图标的H100..101描边分开；注册/楼层识别仍用_cyan全范围。
    mask = cv2.inRange(hsv, (78, 150, 130), (99, 255, 255)) if _cleaned_mask is None else _cleaned_mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    height, width = image.shape[:2]
    for contour in contours:
        area = cv2.contourArea(contour)
        _, _, bw, bh = cv2.boundingRect(contour)
        epsilon = .035 if _cleaned_mask is None else .04
        polygon = cv2.approxPolyDP(contour, epsilon * cv2.arcLength(contour, True), True)
        if not (25 * scale ** 2 <= area <= 600 * scale ** 2
                and max(bw, bh) <= 45 * scale and 3 <= len(polygon) <= 6):
            continue
        # 实心箭头占据大部分凸包；挑战图标的细描边也可能近似四边凹形，
        # 但不能仅凭描边轮廓成为第二个玩家候选。
        if area < cv2.contourArea(cv2.convexHull(contour)) * .5:
            continue
        moments = cv2.moments(contour)
        center = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
        if central and np.linalg.norm(center - [width / 2, height / 2]) > 20 * scale:
            continue
        # Edge-of-map location indicators have a bright complete ring around them.
        angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        radii = np.arange(17, 29)[:, None] * scale
        xx = np.clip(np.rint(center[0] + radii * np.cos(angles)).astype(int), 0, width - 1)
        yy = np.clip(np.rint(center[1] + radii * np.sin(angles)).astype(int), 0, height - 1)
        samples = hsv[yy, xx]
        ring, inside = samples[5:], samples[:4]
        white = ((ring[:, :, 1] < 65) & (ring[:, :, 2] > 165)).any(axis=0)
        contrast = ring[:, :, 2].max(axis=0).astype(int) - inside[:, :, 2].min(axis=0)
        if np.mean(white & (contrast > 30)) >= .85:
            continue
        vertices = polygon[:, 0, :].astype(float)
        # The back wings can extend farther than the nose.  A concave arrow's
        # notch identifies its back, and the opposite vertex is its nose.
        before, after = np.roll(vertices, 1, axis=0) - vertices, np.roll(vertices, -1, axis=0) - vertices
        turns = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
        concave = np.flatnonzero(turns * np.sign(np.median(turns)) < 0)
        if _cleaned_mask is not None and (len(vertices) != 4 or len(concave) != 1):
            continue
        anchor = vertices[concave[0]] if len(concave) == 1 else center
        tip = vertices[np.argmax(np.linalg.norm(vertices - anchor, axis=1))]
        vector = tip - center
        if stable_center and len(vertices) == 4 and len(concave) == 1:
            # The filled arrow's area centroid shifts with its facing direction.
            # Its tip/base axis midpoint stays at the sprite's position anchor.
            wings = vertices[(np.arange(len(vertices)) != concave[0])
                             & np.any(vertices != tip, axis=1)]
            center = (tip + wings.mean(axis=0)) / 2
        candidates.append((center, vector))
    if candidates:
        return candidates[0] if len(candidates) == 1 else None
    if _cleaned_mask is None:
        # 邻近传送图标的细描边可能连入箭头，破坏轮廓；只在原检测无候选时
        # 去掉细线，并要求回退结果是单凹角四边箭头，原多候选歧义仍拒绝。
        size = max(3, round(3 * scale) | 1)
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
        return _arrow(image, scale, central, stable_center, _cleaned_mask=cleaned)
    return None


def _camera_vector(image, center, scale):
    """Read the translucent camera fan independently of the opaque player arrow.

    Ambiguous/missing fans yield None; player heading is never substituted.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yy, xx = np.indices(hsv.shape[:2])
    dx, dy = xx - center[0], yy - center[1]
    radius = np.hypot(dx, dy)
    mask = ((radius > 17 * scale) & (radius < 65 * scale)
            & (hsv[:, :, 0] >= 78) & (hsv[:, :, 0] <= 104)
            & (hsv[:, :, 1] >= 30) & (hsv[:, :, 1] < 150)
            & (hsv[:, :, 2] >= 60))
    if int(mask.sum()) < 60 * scale ** 2:
        return None
    unit = np.column_stack((dx[mask] / radius[mask], dy[mask] / radius[mask]))
    vector = unit.mean(axis=0)
    if np.linalg.norm(vector) < .65:
        return None
    angle = np.arctan2(vector[1], vector[0])
    offsets = np.angle(np.exp(1j * (np.arctan2(unit[:, 1], unit[:, 0]) - angle)))
    if np.percentile(np.abs(offsets), 90) > np.deg2rad(65):
        return None
    return vector


def read_camera_heading(screenshot, minimap=None):
    """Read minimap camera direction without a reference map, in image radians.

    Right is zero, down is positive. Missing/ambiguous fans return None; the
    player's facing direction does not identify the camera's facing direction.
    """
    image = _image(screenshot)
    crop = _crop(image, viewport_box(image, minimap if minimap is not None else MINIMAP_VIEWPORT))
    scale = image.shape[0] / 1080
    arrow = _arrow(crop, scale, central=True)
    if arrow is None:
        return None
    vector = _camera_vector(crop, arrow[0], scale)
    return None if vector is None else float(np.arctan2(vector[1], vector[0]))


def _map_ocr_lines(image, ocr_lines):
    sx, sy = image.shape[1] / 1920, image.shape[0] / 1080
    lines = []
    for record in ocr_lines:
        if isinstance(record, dict):
            box, text = record["box"], record.get("txt", record.get("text", ""))
            confidence = record.get("score", 1.)
        else:
            box, (text, confidence) = record
        if confidence >= .85 and text.strip():
            center = np.asarray(box, float).mean(axis=0) / [sx, sy]
            lines.append((str(text).strip(), center))
    return lines


def _map_inside(center, box, margin=0):
    x, y, width, height = box
    return x + margin <= center[0] <= x + width - margin and y <= center[1] <= y + height


def _map_components(image, mask, bounds):
    sx, sy = image.shape[1] / 1920, image.shape[0] / 1080
    box = viewport_box(image, bounds)
    count, _, stats, _ = cv2.connectedComponentsWithStats(_crop(mask, box))
    for bx, by, width, height, area in stats[1:count]:
        yield ((box[0] + bx) / sx, (box[1] + by) / sy, width / sx, height / sy), area / (sx * sy)


def _selected_floor_boxes(image, gray, saturation):
    bright = cv2.medianBlur(np.uint8((gray > 225) & (saturation < 35)), 3)
    return [box for box, area in _map_components(
        image, bright, (25 / 1920, 180 / 1080, 85 / 1920, 840 / 1080),
    ) if 32 <= box[2] <= 80 and 45 <= box[3] <= 115 and area >= 1000]


def read_map_scope(screenshot, ocr_lines):
    """Read planet/selected region/selected floor from one map image and its OCR.

    OCR boxes must use full screenshot pixels. Accepts ``ocr.run`` dictionaries
    and Automation's ``(box, (text, confidence))`` records. A missing selection
    or label yields None, so unknown scope cannot reuse another floor's cache.
    """
    image = _image(screenshot)
    lines = _map_ocr_lines(image, ocr_lines)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    selected_rows = [box for box, area in _map_components(
        image, np.uint8((gray < 95) & (saturation < 60)),
        (1420 / 1920, 205 / 1080, 470 / 1920, 815 / 1080),
    ) if box[2] >= 300 and 50 <= box[3] <= 145 and area >= 15000]
    if len(selected_rows) != 1:
        return None
    row = selected_rows[0]
    region_lines = [(text, center) for text, center in lines if _map_inside(center, row, margin=50)]
    planet_lines = [text for text, center in lines if _map_inside(center, (100, 65, 420, 42))]
    if not region_lines or len(planet_lines) != 1:
        return None

    # Current floor is the bright rounded selection, not the cyan marker that
    # continues to indicate the player's floor while browsing a different one.
    selected_pills = _selected_floor_boxes(image, gray, saturation)
    floor_lines = [text for text, center in lines
                   if re.fullmatch(r"(?:B?\d+层|-\d+层|B?\d+F|F\d+|地下\d+层)", text, re.IGNORECASE)
                   and any(_map_inside(center, box) for box in selected_pills)]
    if len(floor_lines) != 1:
        return None
    region_lines.sort(key=lambda item: (round(item[1][1] / 20), item[1][0]))
    return {"planet": planet_lines[0],
            "region": "".join(text for text, _ in region_lines).strip(" ·•").lstrip("↑ ·•"),
            "floor": floor_lines[0]}


def read_level_state(screenshot, ocr_lines):
    """分别读取显示层与角色层；青色层标缺失或歧义时不借用显示层。"""
    image = _image(screenshot)
    lines = _map_ocr_lines(image, ocr_lines)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    selected = _selected_floor_boxes(image, gray, saturation)
    labels = [(floor, center) for text, center in lines
              if (floor := normalize_floor(text)) is not None
              and _map_inside(center, (25, 180, 85, 840))]
    displayed = [floor for floor, center in labels if any(_map_inside(center, box) for box in selected)]
    state = {"display_floor": displayed[0] if len(displayed) == 1 else None, "player_floor": None}
    sx, sy = image.shape[1] / 1920, image.shape[0] / 1080
    box = viewport_box(image, (25 / 1920, 180 / 1080, 85 / 1920, 840 / 1080))
    mask = _cyan(_crop(image, box))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    players = []
    for contour in contours:
        area = cv2.contourArea(contour) / (sx * sy)
        _, _, width, height = cv2.boundingRect(contour)
        polygon = cv2.approxPolyDP(contour, .04 * cv2.arcLength(contour, True), True)
        if not (12 <= area <= 300 and 4 <= width / sx <= 28 and 4 <= height / sy <= 28
                and 3 <= len(polygon) <= 5):
            continue
        moments = cv2.moments(contour)
        center = (np.array([moments["m10"], moments["m01"]]) / moments["m00"] + box[:2]) / [sx, sy]
        nearby = [floor for floor, label in labels
                  if abs(label[0] - center[0]) <= 35 and 0 <= label[1] - center[1] <= 50]
        if len(nearby) == 1:
            players.append(nearby[0])
    if len(players) == 1:
        state["player_floor"] = players[0]
    return state


def floor_label_position(screenshot, ocr_lines, floor):
    """Return the unique map-rail label center for a known floor, in screen pixels."""
    image = _image(screenshot)
    expected = normalize_floor(floor)
    if expected is None:
        return None
    labels = [center for text, center in _map_ocr_lines(image, ocr_lines)
              if normalize_floor(text) == expected
              and _map_inside(center, (25, 180, 85, 840))]
    if len(labels) != 1:
        return None
    center = np.rint(np.asarray(labels[0]) * [image.shape[1] / 1920,
                                             image.shape[0] / 1080]).astype(int)
    return int(center[0]), int(center[1])


class MapTracker:
    """Reuse cached map descriptors, preferring the last position's neighborhood."""

    def __init__(self, reference_image, viewport=None, minimap=None):
        image = _image(reference_image)
        self.viewport = viewport if viewport is not None else MAP_VIEWPORT
        self.minimap = minimap if minimap is not None else MINIMAP_VIEWPORT
        self.sift = cv2.SIFT_create(nfeatures=3500)
        self.last_position = None
        self.last_matrix = None
        self.last_observation = None
        self.minimap_scale = None
        self._minimap_strong_edges = False
        self._native_map_features = []
        self.update_reference(_crop(image, self.map_box(image)))

    def map_box(self, screenshot):
        return viewport_box(screenshot, self.viewport)

    def minimap_box(self, screenshot):
        return viewport_box(screenshot, self.minimap)

    def update_reference(self, image, origin=(0, 0)):
        """Update the same atlas, retaining native views in first-crop coordinates.

        A different region/floor requires a new MapTracker, as does a different
        initial coordinate system. Native views must not cross those scopes.
        """
        self.reference = _image(image).copy()
        self.origin = np.asarray(origin, float)
        gray = cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY)
        self._structure_gray, _, self._structure_visible = _structure(self.reference)
        self._layout, self._layout_valid = _dark_layout(gray)
        mask = cv2.bitwise_not(cv2.dilate(_cyan(self.reference), np.ones((9, 9), np.uint8)))
        points, self.descriptors = self.sift.detectAndCompute(gray, mask)
        self.reference_points = np.asarray([p.pt for p in points], np.float32).reshape(-1, 2) + self.origin
        edges = cv2.Canny(gray, 40, 100)
        edges[mask == 0] = 0
        self.edge_agreement = 1 - np.minimum(cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3), 4) / 4

    # Alias for callers that expand the automatically captured map.
    extend = update_reference

    def _layout_agreement(self, matrix, crop, offset):
        """Check map body overlap independently of the fitted feature matches."""
        transform = matrix.copy()
        transform[:, 2] += matrix[:, :2] @ self.origin - offset
        transform *= .25
        size = (max(1, crop.shape[1] // 4), max(1, crop.shape[0] // 4))
        warped = cv2.warpAffine(self._layout, transform, size, flags=cv2.INTER_NEAREST) != 0
        present = cv2.warpAffine(self._layout_valid, transform, size, flags=cv2.INTER_NEAREST) != 0
        current, current_valid = _dark_layout(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        current = cv2.resize(current, size, interpolation=cv2.INTER_NEAREST) != 0
        present &= cv2.resize(current_valid, size, interpolation=cv2.INTER_NEAREST) != 0
        union = (warped | current) & present
        return (float(np.count_nonzero(warped & current & present) / np.count_nonzero(union))
                if np.count_nonzero(union) >= 100 else 0.)

    def _remember_native(self, points, descriptors, offset, matrix):
        # Preserve descriptors before atlas resampling changes their texture
        # scale. Their positions are transformed into the unchanged map frame.
        inverse = cv2.invertAffineTransform(matrix)
        screen = np.float32([point.pt for point in points]) + offset
        reference = screen @ inverse[:, :2].T + inverse[:, 2]
        self._native_map_features.append((reference, descriptors))
        if len(self._native_map_features) > 3:
            # Keep two recent views and the view nearest the actual player.
            # Goal-directed panning must not evict the player's local texture.
            nearest = (int(np.argmin([np.min(np.linalg.norm(p - self.last_position, axis=1))
                                      for p, _ in self._native_map_features]))
                       if self.last_position is not None else 0)
            keep = {nearest, len(self._native_map_features) - 2, len(self._native_map_features) - 1}
            self._native_map_features = [entry for index, entry in enumerate(self._native_map_features)
                                         if index in keep]

    def _register(self, crop, offset, minimap=False, center=None, screen_scale=1.):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        mask = cv2.bitwise_not(cv2.dilate(_cyan(crop), np.ones((9, 9), np.uint8)))
        if minimap:
            circle = np.zeros_like(mask)
            cv2.circle(circle, (crop.shape[1] // 2, crop.shape[0] // 2),
                       int(min(crop.shape[:2]) * .44), 255, -1)
            mask &= circle
            saturation = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1]
            mask[cv2.dilate(np.uint8(saturation > 100), np.ones((7, 7), np.uint8)) != 0] = 0
        points, descriptors = self.sift.detectAndCompute(gray, mask)
        quality = {"matches": 0, "inliers": 0, "method": "sift"}
        if descriptors is None or self.descriptors is None:
            return None, quality
        pools = list(reversed(self._native_map_features)) if minimap else []
        pools.append((self.reference_points, self.descriptors))
        attempts = []
        for reference_points, reference_descriptors in pools:
            choices = np.arange(len(reference_points))
            if self.last_position is not None:
                local = np.flatnonzero(np.linalg.norm(reference_points - self.last_position, axis=1) < 320)
                if len(local) >= 15:
                    choices = local
            attempts.append((reference_points, reference_descriptors, choices))
            # Big-map panning can move far away; minimap tracking stays local.
            if not minimap and len(choices) != len(reference_points):
                attempts.append((reference_points, reference_descriptors, np.arange(len(reference_points))))
        for reference_points, reference_descriptors, selected in attempts:
            neighbors = cv2.BFMatcher().knnMatch(descriptors, reference_descriptors[selected], k=2)
            good = [pair[0] for pair in neighbors if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
            quality["matches"] = len(good)
            minimum = 7 if minimap else 12
            if len(good) < minimum:
                continue
            source = np.float32([reference_points[selected[m.trainIdx]] for m in good])
            target = np.float32([points[m.queryIdx].pt for m in good]) + offset
            matrix, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                         ransacReprojThreshold=2)
            if matrix is None:
                continue
            picked = inliers.ravel().astype(bool)
            errors = np.linalg.norm(source @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)[picked]
            quality.update(inliers=int(picked.sum()), inlier_ratio=float(picked.mean()),
                           median_error_px=float(np.median(errors)), p95_error_px=float(np.percentile(errors, 95)))
            if (picked.sum() >= minimum and picked.mean() >= .55 and np.median(errors) <= 1.5
                    and np.linalg.norm(np.ptp(source[picked], axis=0)) >= 30):
                if not minimap:
                    self._remember_native(points, descriptors, offset, matrix)
                else:
                    quality["native_reference"] = reference_descriptors is not self.descriptors
                    geometry = self._mini_geometry(matrix, crop, offset, center, screen_scale)
                    quality.update(geometry)
                    if not self._geometry_ok(geometry):
                        continue
                return matrix, quality
            # A zoomed map can contribute many unmatched paper/decoration
            # features. Keep the normal gate, accepting a lower ratio only
            # with numerous independent, widely distributed precise matches
            # AND the same dark floor layout. Shared outlines of other floors
            # alone are insufficient, even with low reprojection error.
            if (not minimap and picked.sum() >= 40 and picked.mean() >= .3
                    and np.median(errors) <= .5 and np.percentile(errors, 95) <= 1.8
                    and len(np.unique(np.rint(source[picked] / 4), axis=0)) >= 25
                    and cv2.contourArea(cv2.convexHull(np.float32(target[picked]))) >= crop.shape[0] * crop.shape[1] * .08):
                agreement = self._layout_agreement(matrix, crop, np.asarray(offset))
                quality["layout_iou"] = agreement
                if agreement >= .75:
                    quality["geometry_verified"] = True
                    self._remember_native(points, descriptors, offset, matrix)
                    return matrix, quality
        return None, quality

    def _mini_geometry(self, matrix, crop, offset, center=None, screen_scale=1.):
        """Verify a feature fit against independently rendered road edges."""
        if center is None:
            arrow = _arrow(crop, screen_scale, central=True)
            if arrow is None:
                return {}
            center = arrow[0]
        _, query, visible = _structure(crop, center, screen_scale,
                                       strong_edges=self._minimap_strong_edges)
        transform = matrix.copy()
        transform[:, 2] += matrix[:, :2] @ self.origin - offset
        size = crop.shape[1::-1]
        projected = cv2.warpAffine(self._structure_gray, transform, size)
        known = cv2.warpAffine(self._structure_visible, transform, size, flags=cv2.INTER_NEAREST)
        common = (visible != 0) & (cv2.erode(known, np.ones((3, 3), np.uint8)) != 0)
        reference = cv2.Canny(projected, 40, 100)
        reference[~common] = 0
        query[~common] = 0
        qy, qx = np.nonzero(query)
        ry, rx = np.nonzero(reference)
        if len(qx) < 35 or len(rx) < 35:
            return {"geometry_forward": 0., "geometry_reverse": 0., "geometry_sectors": 0}
        to_reference = cv2.distanceTransform(255 - reference, cv2.DIST_L2, 3)[qy, qx]
        to_query = cv2.distanceTransform(255 - query, cv2.DIST_L2, 3)[ry, rx]
        supported = to_reference <= 2
        angles = np.arctan2(qy[supported] - center[1], qx[supported] - center[0])
        sectors, counts = np.unique(np.floor((angles + np.pi) / (np.pi / 4)).astype(int), return_counts=True)
        return {"geometry_forward": float(np.mean(supported)),
                "geometry_reverse": float(np.mean(to_query <= 2)),
                "geometry_sectors": int(np.count_nonzero(counts >= 8)),
                "geometry_coverage": float(np.count_nonzero(common) / max(1, np.count_nonzero(visible)))}

    @staticmethod
    def _geometry_ok(quality):
        return (quality.get("geometry_forward", 0) >= .65
                and quality.get("geometry_reverse", 0) >= .65
                and quality.get("geometry_sectors", 0) >= 4
                and quality.get("geometry_coverage", 0) >= .55)

    def _edge_register(self, crop, offset, center, screen_scale):
        """Search road geometry at minimap resolution, then verify both edge sets."""
        if self.last_position is None:
            return None, {}
        _, edges, _ = _structure(crop, center, screen_scale,
                                strong_edges=self._minimap_strong_edges)
        if np.count_nonzero(edges) < 35:
            return None, {}
        template = np.float32(edges != 0)
        count = float(template.sum())
        base = self.last_position - self.origin
        height, width = self.reference.shape[:2]
        candidates = []
        searched = set()

        def search(scales):
            for scale in scales:
                scale = round(float(scale), 5)
                if scale in searched or not .2 <= scale <= 4.5:
                    continue
                searched.add(scale)
                # Crop before resizing so large ratios cannot allocate an
                # enlarged full atlas on a low-memory machine.
                radius = np.asarray(crop.shape[1::-1]) / (2 * scale) + 110 + 8 / scale
                left, top = np.maximum(np.floor(base - radius), 0).astype(int)
                right, bottom = np.minimum(np.ceil(base + radius), [width, height]).astype(int)
                if right <= left or bottom <= top:
                    continue
                small = cv2.resize(self._structure_gray[top:bottom, left:right], None,
                                   fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                visible = cv2.resize(self._structure_visible[top:bottom, left:right], small.shape[1::-1],
                                     interpolation=cv2.INTER_NEAREST)
                reference = cv2.Canny(small, 40, 100)
                reference[visible == 0] = 0
                agreement = np.float32(1 - np.minimum(cv2.distanceTransform(255 - reference, cv2.DIST_L2, 3), 3) / 3)
                local = base - [left, top]
                minimum = np.floor((local - 110) * scale - center).astype(int)
                maximum = np.ceil((local + 110) * scale - center).astype(int)
                cw, ch = maximum - minimum + crop.shape[1::-1]
                canvas, known = np.zeros((ch, cw), np.float32), np.zeros((ch, cw), np.float32)
                x1, y1 = np.maximum(minimum, 0)
                x2, y2 = np.minimum(minimum + [cw, ch], small.shape[1::-1])
                if x2 <= x1 or y2 <= y1:
                    continue
                ox, oy = [x1, y1] - minimum
                canvas[oy:oy + y2 - y1, ox:ox + x2 - x1] = agreement[y1:y2, x1:x2]
                known[oy:oy + y2 - y1, ox:ox + x2 - x1] = visible[y1:y2, x1:x2]
                support = cv2.matchTemplate(known, template, cv2.TM_CCORR)
                scores = cv2.matchTemplate(canvas, template, cv2.TM_CCORR) / np.maximum(1, support)
                scores[support < max(35, count * .55)] = -1
                for _ in range(2):
                    _, score, _, point = cv2.minMaxLoc(scores)
                    position = self.origin + [left, top] + (minimum + point + center) / scale
                    candidates.append((score, scale, position))
                    # Retain a distinct position, not just one maximum/scale.
                    cv2.circle(scores, point, max(2, round(20 * scale)), -1, -1)

        def verified_candidate(search_kind):
            if not candidates:
                return None, {}
            ranked = sorted(candidates, key=lambda value: value[0], reverse=True)
            score, scale, position = ranked[0]
            others = [item[0] for item in ranked if np.linalg.norm(item[2] - position) > 20]
            quality = {"method": "edges", "score": float(score), "inliers": 0,
                       "peak_margin": float(score - max(others)) if others else 1.,
                       "scale_search": search_kind,
                       "edge_style": "strong" if self._minimap_strong_edges else "default"}
            if score < .70 or quality["peak_margin"] < .045:
                return None, quality
            matrix = np.array([[scale, 0, offset[0] + center[0] - position[0] * scale],
                               [0, scale, offset[1] + center[1] - position[1] * scale]])
            quality.update(self._mini_geometry(matrix, crop, offset, center, screen_scale))
            if not self._geometry_ok(quality):
                return None, quality
            quality["geometry_verified"] = True
            return matrix, quality

        if self.minimap_scale is None:
            search((.25, .33, .5, .65, .8, 1., 1.25, 1.6, 2., 2.5, 3., 4.))
        else:
            search(self.minimap_scale * np.array([.94, 1., 1.06]))
            matrix, quality = verified_candidate("confirmed")
            if matrix is not None:
                return matrix, quality
        if not candidates:
            return None, {}
        best_scale = max(candidates, key=lambda value: value[0])[1]
        search(best_scale * np.linspace(.9, 1.1, 11))
        return verified_candidate("refined")

    def _locate(self, screenshot, minimap, require_player=True):
        started = perf_counter()
        image = _image(screenshot)
        box = self.minimap_box(image) if minimap else self.map_box(image)
        crop = _crop(image, box)
        scale = image.shape[0] / 1080
        arrow = _arrow(crop, scale, central=minimap, stable_center=not minimap)
        matrix, quality = self._register(crop, box[:2], minimap=minimap,
                                         center=arrow[0] if arrow is not None else None, screen_scale=scale)
        if matrix is None and minimap and arrow is not None:
            matrix, quality = self._edge_register(crop, box[:2], arrow[0], scale)
            if matrix is None:
                previous_style = self._minimap_strong_edges
                self._minimap_strong_edges = not previous_style
                matrix, alternate = self._edge_register(crop, box[:2], arrow[0], scale)
                if matrix is not None:
                    quality = alternate
                else:
                    self._minimap_strong_edges = previous_style
                    if alternate.get("score", 0) > quality.get("score", 0):
                        quality = alternate
        result = {"status": "not_localized", "reason": "insufficient_registration",
                  "player": None, "heading": None, "camera_heading": None, "quality": quality,
                  "source": "minimap" if minimap else "map"}
        if matrix is not None:
            inverse = cv2.invertAffineTransform(matrix)
            result.update(matrix_reference_to_screen=matrix.tolist())
            if arrow is None:
                result["status"] = "not_localized" if require_player else "registered"
                result["reason"] = "player_arrow_not_unique"
            else:
                center, direction = arrow
                # The arrow sprite has a fixed pixel size on both maps. Its
                # contour centroid changes with facing direction; dividing
                # that offset by road scale invented up to 6px of movement.
                # The minimap keeps the actual player at its fixed center.
                screen = (np.asarray(crop.shape[1::-1]) / 2 if minimap else center) + box[:2]
                position = inverse[:, :2] @ screen + inverse[:, 2]
                if minimap and self.last_position is not None and np.linalg.norm(position - self.last_position) > 160:
                    result["reason"] = "minimap_position_jump"
                else:
                    heading = inverse[:, :2] @ direction
                    result.update(status="localized", player={"reference": position.tolist(), "screen": screen.tolist()},
                                  heading=float(np.arctan2(heading[1], heading[0])))
                    result.pop("reason", None)
                    if minimap:
                        fan = _camera_vector(crop, center, scale)
                        if fan is not None:
                            vector = inverse[:, :2] @ fan
                            result["camera_heading"] = float(np.arctan2(vector[1], vector[0]))
                        self.minimap_scale = float(np.linalg.norm(matrix[:, 0]))
                    self.last_position = position
            self.last_matrix = matrix
        result["elapsed_ms"] = (perf_counter() - started) * 1000
        self.last_observation = result
        return result

    def locate_map(self, screenshot, require_player=True):
        return self._locate(screenshot, False, require_player)

    def locate_minimap(self, screenshot):
        return self._locate(screenshot, True)
