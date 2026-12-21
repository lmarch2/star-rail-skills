"""Explore overlapping map views without changing the first screenshot's coordinates."""
import cv2
import numpy as np

from utils.navigation_map import UNKNOWN, WALKABLE, extract_traversability


def _registered(tracker, image):
    observation = tracker.locate_map(image, require_player=False)
    if observation.get("status") not in {"localized", "registered"}:
        return None
    matrix = np.asarray(observation["matrix_reference_to_screen"], float)
    inverse = cv2.invertAffineTransform(matrix)
    box = tracker.map_box(image)
    center = np.array([box[0] + box[2] / 2, box[1] + box[3] / 2])
    return {"image": image, "observation": observation, "matrix": matrix,
            "inverse": inverse, "box": box,
            "center": inverse[:, :2] @ center + inverse[:, 2]}


def _drag_toward(view, goal, drag):
    """Move at most 35% of each viewport axis, retaining feature overlap."""
    x, y, width, height = view["box"]
    center = np.array([x + width / 2, y + height / 2])
    delta = view["matrix"][:, :2] @ (np.asarray(goal) - view["center"])
    shift = np.clip(delta, -np.array([width, height]) * .35,
                    np.array([width, height]) * .35)
    dimensions = np.array(view["image"].shape[1::-1])
    start, end = ((center + shift / 2) / dimensions).tolist(), ((center - shift / 2) / dimensions).tolist()
    if drag(start, end, .35) is False:
        raise RuntimeError("导航地图拖动失败")
    return start, end


def _consistent_pan(previous, current, gesture):
    expected = (np.asarray(gesture[0]) - gesture[1]) * previous["image"].shape[1::-1]
    actual = previous["matrix"][:, :2] @ (current["center"] - previous["center"])
    scale = np.linalg.norm(current["matrix"][:, 0]) / np.linalg.norm(previous["matrix"][:, 0])
    return bool(.9 <= scale <= 1.1 and np.all(np.abs(actual - expected) < np.array(previous["box"][2:]) * .18))


def recover_player_map(tracker, capture, drag, wait, checkpoint, *, initial_image=None, max_pans=24):
    """Return only a newly observed real player arrow, never an offscreen indicator.

    The last position tells us where to pan, but is not returned as a new
    observation. Registration failure stops recovery instead of blind dragging.
    """
    image = capture() if initial_image is None else initial_image
    last_gesture = None
    previous = None
    for attempt in range(max_pans + 1):
        checkpoint()
        view = _registered(tracker, image)
        if view is None or (previous is not None and not _consistent_pan(previous, view, last_gesture)):
            if last_gesture is not None:
                checkpoint()
                if drag(last_gesture[1], last_gesture[0], .35) is False:
                    raise RuntimeError("导航地图撤销拖动失败")
                wait(.2)
                restored = _registered(tracker, capture())
                if restored is not None and restored["observation"]["status"] == "localized":
                    return restored["observation"]
            return {"status": "not_localized", "reason": "insufficient_registration",
                    "quality": (tracker.last_observation or {}).get("quality", {})}
        observation = view["observation"]
        if observation["status"] == "localized":
            return observation
        if tracker.last_position is None or attempt == max_pans:
            break
        delta = view["matrix"][:, :2] @ (tracker.last_position - view["center"])
        if np.max(np.abs(delta) / view["box"][2:]) < .08:
            break  # The expected arrow is already central but is not observable.
        previous = view
        last_gesture = _drag_toward(view, tracker.last_position, drag)
        wait(.2)
        image = capture()
    return {"status": "not_localized", "reason": "player_arrow_not_visible"}


class MapSurvey:
    """Keep a finite queue of map frontiers, including branches away from the goal.

    Call with the big map already open. Each call expands one frontier and can
    travel across earlier registered views when reopening has reset the center.
    The pan budget covers this survey's whole navigation run, including undo.
    """

    def __init__(self, tracker, navigation_map, capture, drag, wait, checkpoint, *, max_views=64,
                 max_pans=64):
        self.tracker = tracker
        self.navigation_map = navigation_map
        self.capture, self.drag, self.wait, self.checkpoint = capture, drag, wait, checkpoint
        self.max_views = max_views
        self.max_pans = max_pans
        self._remaining_pans = max_pans
        self.incomplete_reason = None
        self.views = []
        self.pending = []
        self._attempted = set()
        self.pans = 0
        self._known_pixels = int(np.count_nonzero(navigation_map.states != UNKNOWN))

    def _remember(self, view):
        observation = view["observation"]
        player = (observation["player"]["screen"] if observation["status"] == "localized" else None)
        self.navigation_map.integrate(view["image"], view["inverse"], viewport=view["box"], player=player)
        self.tracker.update_reference(self.navigation_map.image, self.navigation_map.origin)
        self._known_pixels = int(np.count_nonzero(self.navigation_map.states != UNKNOWN))
        dimensions = np.array(view["box"][2:])
        for index, saved in enumerate(self.views):
            displacement = view["matrix"][:, :2] @ (saved["center"] - view["center"])
            if np.max(np.abs(displacement) / dimensions) < .10:
                return index, False
        if len(self.views) >= self.max_views:
            return None, False
        inverse = view["inverse"]
        index = len(self.views)
        self.views.append({"center": view["center"].copy()})
        x, y, width, height = view["box"]
        states = extract_traversability(view["image"][y:y + height, x:x + width],
                                        appearance=self.navigation_map.appearance)
        # Follow floor reaching a view boundary. Blank paper does not create an
        # endless square survey, while north/south U-detours remain candidates.
        strips = {(0, -1): states[:, :max(1, width // 5)],
                  (0, 1): states[:, -max(1, width // 5):],
                  (1, -1): states[:max(1, height // 5), :],
                  (1, 1): states[-max(1, height // 5):, :]}
        for (axis, sign), strip in strips.items():
            if np.count_nonzero(strip == WALKABLE) < max(12, strip.size * .005):
                continue
            offset = np.zeros(2)
            offset[axis] = dimensions[axis] * .35 * sign
            frontier = view["center"] + inverse[:, :2] @ offset
            self.pending.append((index, axis, sign, frontier))
        return index, True

    def _read(self):
        self.checkpoint()
        return _registered(self.tracker, self.capture())

    def _reach(self, current, goal):
        for _ in range(self.max_views):
            delta = current["matrix"][:, :2] @ (np.asarray(goal) - current["center"])
            if np.max(np.abs(delta) / current["box"][2:]) < .06:
                return current, True, None
            # Reserve one pan to undo this gesture if registration is lost.
            if self._remaining_pans < 2:
                return current, False, "pan_budget_exhausted"
            previous = current
            self.checkpoint()
            gesture = _drag_toward(current, goal, self.drag)
            self._remaining_pans -= 1
            self.pans += 1
            self.wait(.2)
            current = self._read()
            if current is not None:
                actual = previous["matrix"][:, :2] @ (current["center"] - previous["center"])
                if np.max(np.abs(actual)) < 3:
                    return current, False, None  # A registered view at the pan boundary.
            if current is None or not _consistent_pan(previous, current, gesture):
                self.checkpoint()
                self._remaining_pans -= 1
                self.pans += 1
                if self.drag(gesture[1], gesture[0], .35) is False:
                    raise RuntimeError("导航地图撤销拖动失败")
                self.wait(.2)
                restored = self._read()
                if restored is None:
                    raise RuntimeError("自动扩图失去配准，撤销拖动后仍无法定位")
                return restored, False, None
            self._remember(current)
        return current, False, "view_limit"

    def expand(self, position, target):
        self.incomplete_reason = None
        current = self._read()
        if current is None:
            return False
        known_before = self._known_pixels
        self._remember(current)
        if self.navigation_map.plan(position, target):
            return True
        while self.pending:
            if len(self.views) >= self.max_views:
                self.incomplete_reason = "view_limit"
                return self._known_pixels > known_before
            # Prioritize destinations near the goal; every observed side branch
            # remains in this finite queue instead of being keyed to the player.
            index = min(range(len(self.pending)),
                        key=lambda i: np.linalg.norm(self.pending[i][3] - target))
            source, axis, sign, frontier = self.pending.pop(index)
            edge = source, axis, sign
            if edge in self._attempted:
                continue
            current, reached, reason = self._reach(current, self.views[source]["center"])
            if reason is not None:
                self.pending.insert(index, (source, axis, sign, frontier))
                self.incomplete_reason = reason
                if self.navigation_map.plan(position, target):
                    return True
                return self._known_pixels > known_before
            if not reached:
                self._attempted.add(edge)
                continue
            current, reached, reason = self._reach(current, frontier)
            if reason is not None:
                self.pending.insert(index, (source, axis, sign, frontier))
                self.incomplete_reason = reason
                if self.navigation_map.plan(position, target):
                    return True
                return self._known_pixels > known_before
            self._attempted.add(edge)
            if self.navigation_map.plan(position, target) or self._known_pixels > known_before:
                return True
        return self._known_pixels > known_before
