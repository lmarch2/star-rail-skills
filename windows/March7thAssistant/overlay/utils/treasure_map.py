"""生研院已标定地图截图的本地定位；坐标是底图像素，不是游戏世界坐标。

仅验证了 1920×1080、同一生研院地图底图的截图，不识别解谜状态或证明收集完成。
参考数据使用 reference-pixels.json 的 pixel 字段，不混用其他来源的经纬度。
"""
import json
from pathlib import Path

import cv2
import numpy as np


VIEWPORT = (130, 240, 1280, 690)


def _image(value):
    if isinstance(value, (str, Path)):
        image = cv2.imread(str(value), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"无法读取地图图片：{value}")
        return image
    return value


def _player_arrow(image):
    x, y, width, height = VIEWPORT
    hsv = cv2.cvtColor(image[y:y + height, x:x + width], cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, (82, 150, 140), (99, 255, 255))
    contours, _ = cv2.findContours(cyan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        bx, by, bw, bh = cv2.boundingRect(contour)
        polygon = cv2.approxPolyDP(contour, .04 * cv2.arcLength(contour, True), True)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if not (40 <= area <= 500 and 10 <= bw <= 40 and 10 <= bh <= 40
                and 3 <= len(polygon) <= 5 and hull_area > 0 and area / hull_area >= .55):
            continue
        moments = cv2.moments(contour)
        cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        # 屏外玩家提示也有蓝箭头，但外面有半径约 25 px 的亮圆环。
        # 同时检查内外亮度差，避免把浅色地图背景当作圆环。
        angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        radii = np.arange(17, 29)[:, None]
        xx = np.rint(cx + radii * np.cos(angles)).astype(int)
        yy = np.rint(cy + radii * np.sin(angles)).astype(int)
        samples = hsv[np.clip(yy, 0, height - 1), np.clip(xx, 0, width - 1)]
        ring, inside = samples[5:], samples[:4]
        white = ((ring[:, :, 1] < 65) & (ring[:, :, 2] > 165)).any(axis=0)
        contrast = ring[:, :, 2].max(axis=0).astype(int) - inside[:, :, 2].min(axis=0)
        if np.mean(white & (contrast > 30)) >= .85:
            continue
        candidates.append({
            "screen": [x + cx, y + cy],
            "bounds": [x + bx, y + by, bw, bh],
        })
    return candidates


class TreasureMapLocator:
    """预建一次底图 SIFT 特征，后续截图只做匹配和蓝色玩家箭头检测。"""

    def __init__(self, reference_image, reference_metadata):
        if isinstance(reference_metadata, (str, Path)):
            reference_metadata = json.loads(Path(reference_metadata).read_text(encoding="utf-8-sig"))
        self.points = reference_metadata["points"]
        x1, y1, x2, y2 = reference_metadata["crop"]
        reference = _image(reference_image)[y1:y2, x1:x2]
        if reference.shape[2] == 4:
            alpha = reference[:, :, 3:4].astype(np.float32) / 255
            reference = np.uint8(reference[:, :, :3] * alpha + 220 * (1 - alpha))
        self.sift = cv2.SIFT_create(nfeatures=6000)
        points, self.descriptors = self.sift.detectAndCompute(
            cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None,
        )
        origin = reference_metadata.get("image_origin", [0, 0])
        self.reference_points = np.float32([point.pt for point in points]) + [x1 + origin[0], y1 + origin[1]]

    def locate(self, screenshot, marker_ids=None, require_player=True):
        """默认要求玩家定位；require_player=False 可仅注册地图并投影锚点。"""
        image = _image(screenshot)
        if image.shape[:2] != (1080, 1920):
            return {"status": "not_localized", "reason": "requires_1920x1080_map_screenshot"}
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        x, y, width, height = VIEWPORT
        crop = image[y:y + height, x:x + width]
        points, descriptors = self.sift.detectAndCompute(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None)
        if descriptors is None or self.descriptors is None:
            return {"status": "not_localized", "reason": "no_map_features"}
        neighbors = cv2.BFMatcher().knnMatch(descriptors, self.descriptors, k=2)
        good = [pair[0] for pair in neighbors
                if len(pair) == 2 and pair[0].distance < .7 * pair[1].distance]
        quality = {"matches": len(good), "inliers": 0}
        if len(good) < 25:
            return {"status": "not_localized", "reason": "insufficient_registration", "quality": quality}
        source = np.float32([self.reference_points[match.trainIdx] for match in good])
        target = np.float32([points[match.queryIdx].pt for match in good]) + [x, y]
        matrix, inliers = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=2,
        )
        if matrix is None:
            return {"status": "not_localized", "reason": "insufficient_registration", "quality": quality}
        picked = inliers.ravel().astype(bool)
        errors = np.linalg.norm(source @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)[picked]
        quality.update(
            inliers=int(picked.sum()), inlier_ratio=float(picked.mean()),
            median_error_px=float(np.median(errors)), p95_error_px=float(np.percentile(errors, 95)),
        )
        if (quality["inliers"] < 25 or quality["inlier_ratio"] < .5
                or quality["median_error_px"] > 1.5 or quality["p95_error_px"] > 3):
            return {"status": "not_localized", "reason": "insufficient_registration", "quality": quality}
        arrows = _player_arrow(image)
        if len(arrows) != 1 and require_player:
            return {"status": "not_localized", "reason": "player_arrow_not_unique",
                    "player_candidates": len(arrows), "quality": quality}
        player = None
        if len(arrows) == 1:
            player = arrows[0]
            inverse = cv2.invertAffineTransform(matrix)
            player["reference"] = (inverse[:, :2] @ player["screen"] + inverse[:, 2]).tolist()
        wanted = set(marker_ids) if marker_ids is not None else None
        markers = []
        for point in self.points:
            if wanted is not None and point["id"] not in wanted:
                continue
            screen = matrix[:, :2] @ point["pixel"] + matrix[:, 2]
            markers.append({
                "id": point["id"], "kind": point["kind"], "floor": point["floor"],
                "reference": point["pixel"], "screen": screen.tolist(),
                "in_viewport": bool(x <= screen[0] < x + width and y <= screen[1] < y + height),
            })
        return {"status": "localized" if player is not None else "registered",
                "coordinate_space": "reference_map_pixels",
                "matrix_reference_to_screen": matrix.tolist(), "quality": quality,
                "player": player, "markers": markers}


def focus_map_marker(marker_id, observe, drag, checkpoint, registration_pan=None):
    """用已注册底图投影锚点，分段拖入可点击区域；不把屏外投影直接当点击坐标。"""
    x, y, width, height = VIEWPORT
    center = np.array([x + width / 2, y + height / 2])
    recovered = False
    for attempt in range(6):
        checkpoint()
        observation = observe()
        if observation.get("status") not in {"localized", "registered"}:
            if registration_pan and not recovered and attempt < 5:
                drag(*registration_pan)
                recovered = True
                continue
            raise RuntimeError(f"锚点地图未注册：{observation.get('reason', 'unknown')}")
        marker = next((p for p in observation["markers"] if p["id"] == marker_id), None)
        if marker is None:
            raise RuntimeError(f"底图没有锚点：{marker_id}")
        point = np.asarray(marker["screen"], dtype=float)
        if x + 50 <= point[0] <= x + width - 50 and y + 50 <= point[1] <= y + height - 50:
            return point.tolist()
        if attempt == 5:
            break
        shift = np.clip(center - point, [-width * .7, -height * .7], [width * .7, height * .7])
        drag(((center - shift / 2) / [1920, 1080]).tolist(),
             ((center + shift / 2) / [1920, 1080]).tolist())
    raise RuntimeError(f"锚点 {marker_id} 拖图后仍不在可点击区域")


def follow_waypoints(waypoints, observe, move, directions, checkpoint, report=None, tolerance=12):
    """按当前镜头下已标定的 w/d 位移走路点；定位或实际移动失败时停止。"""
    basis = np.column_stack([directions["w"], directions["d"]])
    position = None
    total_moves = 0
    reached = 0
    observation = None
    for index, waypoint in enumerate(waypoints, 1):
        target = np.asarray(waypoint, dtype=float)
        previous = None
        previous_distance = None
        stalled = 0
        expected_progress = 0
        slow_moves = 0
        last_progress_distance = None
        moves_without_progress = 0
        for attempt in range(61):
            checkpoint()
            if observation is None:
                observation = observe()
            if observation.get("status") != "localized":
                raise RuntimeError(f"地图未定位，停止行走：{observation.get('reason', 'unknown')}")
            position = np.asarray(observation["player"]["reference"], dtype=float)
            delta = target - position
            distance = float(np.linalg.norm(delta))
            if report:
                report(f"地图路点 {index}：当前位置 ({position[0]:.2f}, {position[1]:.2f})，"
                       f"目标 ({target[0]:.2f}, {target[1]:.2f})，距离 {distance:.2f} 像素")
            if distance <= tolerance:
                reached += 1
                break
            if previous is not None:
                # 接近目标时短按只移动一两个像素；只在没有继续接近时计为卡住。
                stalled = stalled + 1 if (np.linalg.norm(position - previous) < 2
                                           and distance >= previous_distance - .5) else 0
                if stalled >= 2:
                    raise RuntimeError(f"地图路点 {index} 连续两次未能向目标推进，停止行走")
                # 蹭着障碍缓慢移动也会绕过绝对停滞阈值；只比较明显大于定位容差的预期推进。
                slow_moves = slow_moves + 1 if (
                    expected_progress >= tolerance
                    and previous_distance - distance < expected_progress * .25
                ) else 0
                if slow_moves >= 3:
                    raise RuntimeError(f"地图路点 {index} 连续 3 次实际推进不足标定预期的 25%，"
                                       "停止行走以检查障碍、镜头或移动状态")
            # 累计小步缩短 2 像素也算进展；来回移动却不接近目标则停止。
            if last_progress_distance is None or distance <= last_progress_distance - 2:
                last_progress_distance = distance
                moves_without_progress = 0
            else:
                moves_without_progress += 1
                if moves_without_progress >= 6:
                    raise RuntimeError(f"地图路点 {index} 连续 6 次移动未缩短至少 2 像素，停止行走")
            if attempt == 60:
                raise RuntimeError(f"地图路点 {index} 移动 60 次仍未到达，停止行走")
            # 单次只按一个方向：分别投影到标定轴，选择本段实际最接近目标的移动。
            # 不能按线性分解的最长用时选轴；非正交或速度不同时可能先越走越远。
            seconds = np.clip((basis.T @ delta) / np.sum(basis * basis, axis=0) * .75, -.8, .8)
            remaining = delta[:, None] - basis * seconds
            axis = int(np.argmin(np.sum(remaining * remaining, axis=0)))
            key = (("w", "s"), ("d", "a"))[axis][int(seconds[axis] < 0)]
            duration = abs(float(seconds[axis]))
            previous = position
            previous_distance = distance
            expected_progress = distance - float(np.linalg.norm(remaining[:, axis]))
            result = move(key, duration)
            observation = None
            total_moves += 1
            if result == "unconfirmed":
                return {"status": "unconfirmed", "position": position.tolist(),
                        "waypoints_reached": reached, "moves": total_moves}
    return {"status": "arrived", "position": position.tolist() if position is not None else None,
            "waypoints_reached": reached, "moves": total_moves}
