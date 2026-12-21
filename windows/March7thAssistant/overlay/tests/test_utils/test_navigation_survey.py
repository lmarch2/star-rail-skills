"""Pan a real MapTracker across rendered multi-screen maps; no game input."""
import cv2
import numpy as np
import pytest

from utils.navigation_map import NavigationMap
from utils.navigation_survey import MapSurvey, recover_player_map
from utils.navigation_tracking import MapTracker


class MapWindow:
    viewport = (100, 80, 400, 280)

    def __init__(self, u_detour=False):
        self.initial_offset = np.array([600., 600.])
        self.offset = self.initial_offset.copy()
        self.actor = self.initial_offset + [200, 140]
        gray = np.full((1700, 2400), 65 if not u_detour else 190, np.uint8)
        if u_detour:
            cv2.rectangle(gray, (775, 100), (825, 765), 65, -1)
            cv2.rectangle(gray, (875, 100), (925, 765), 65, -1)
            cv2.rectangle(gray, (775, 100), (925, 150), 65, -1)
        # Independent local texture gives genuine SIFT overlap without a
        # repeated tile or coordinate labels that could fit a false translation.
        rng = np.random.default_rng(713)
        noise = rng.integers(0, 41, (gray.shape[0] // 4 + 1, gray.shape[1] // 4 + 1), np.uint8)
        noise = cv2.resize(noise, gray.shape[1::-1], interpolation=cv2.INTER_LINEAR).astype(np.int16) - 20
        gray = np.clip(gray.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        for y in range(40, gray.shape[0] - 35, 55):
            for x in range(40, gray.shape[1] - 65, 70):
                px, py = np.array([x, y]) + rng.integers(-15, 15, 2)
                color = 115 if gray[py, px] < 130 else 145
                text = f"{rng.integers(0,65536):04x}"
                cv2.putText(gray, text, (px, py), cv2.FONT_HERSHEY_SIMPLEX,
                            float(rng.uniform(.3, .4)), color, 1, cv2.LINE_AA)
        self.source = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.drags = []
        self.captures = 0
        self.corrupt_captures = set()

    @staticmethod
    def _arrow(image, center):
        polygon = np.array([[14, 0], [-8, -8], [-3, 0], [-8, 8]]) * (600 / 1080)
        cv2.fillPoly(image, [np.rint(polygon + center).astype(np.int32)], (255, 220, 0))

    def capture(self):
        self.captures += 1
        screen = np.full((600, 800, 3), 200, np.uint8)
        x, y, width, height = self.viewport
        left, top = np.rint(self.offset).astype(int)
        screen[y:y + height, x:x + width] = self.source[top:top + height, left:left + width]
        point = self.actor - self.offset
        if 16 <= point[0] < width - 16 and 16 <= point[1] < height - 16:
            self._arrow(screen, point + [x, y])
        else:
            # A bright full ring marks an offscreen indicator. It must never be
            # returned as the player's coordinate during multi-pan recovery.
            center = np.array([width - 24, height / 2]) + [x, y]
            self._arrow(screen, center)
            cv2.circle(screen, tuple(center.astype(int)), 14, (240, 240, 240), 2)
        if self.captures in self.corrupt_captures:
            return np.full_like(screen, 12)
        return screen

    def drag(self, start, end, seconds):
        delta = (np.asarray(end) - start) * [800, 600]
        self.offset -= delta
        self.offset = np.clip(self.offset, [0, 0], np.array(self.source.shape[1::-1]) - self.viewport[2:])
        self.drags.append(self.offset.copy())
        return True

    def reopen(self):
        self.offset = self.initial_offset.copy()


def setup(window):
    initial = window.capture()
    tracker = MapTracker(initial, viewport=window.viewport)
    first = tracker.locate_map(initial)
    assert first["status"] == "localized", first
    position = first["player"]["reference"]
    navmap = NavigationMap.from_screenshot(tracker.reference, player=position, cell_size=4, clearance=2)
    survey = MapSurvey(tracker, navmap, window.capture, window.drag, lambda _: None, lambda: None)
    return tracker, navmap, survey, position


def test_frontier_continues_same_direction_for_many_screens_after_each_reopen():
    window = MapWindow()
    tracker, navmap, survey, position = setup(window)
    target = [1250, 140]
    assert navmap.plan(position, target) == []
    for _ in range(12):
        window.reopen()
        assert survey.expand(position, target)
        path = navmap.plan(position, target)
        if path:
            break
    assert path
    assert len(survey.views) > 5
    assert max(point[0] for point in window.drags) - window.initial_offset[0] > 800
    assert all(navmap.line_clear(start, end) for start, end in zip(path, path[1:]))
    # Even after negative or expanded canvas bounds, player coordinates belong
    # to the original screenshot and do not acquire the current pan offset.
    window.reopen()
    localized = tracker.locate_map(window.capture())
    assert localized["status"] == "localized"
    assert np.allclose(localized["player"]["reference"], position, atol=2)


def test_u_detour_surveys_away_from_goal_beyond_multiple_view_heights():
    window = MapWindow(u_detour=True)
    _, navmap, survey, position = setup(window)
    target = [300, 140]
    assert navmap.plan(position, target) == []
    for _ in range(12):
        window.reopen()
        assert survey.expand(position, target)
        path = navmap.plan(position, target)
        if path:
            break
    assert path
    assert min(point[1] for point in window.drags) < window.initial_offset[1] - 400
    assert min(point[1] for point in path) < -400
    assert all(navmap.line_clear(start, end) for start, end in zip(path, path[1:]))


def test_player_recovery_uses_several_registered_pans_and_rejects_edge_indicator():
    window = MapWindow()
    tracker, navmap, survey, position = setup(window)
    for _ in range(8):
        assert survey.expand(position, [1250, 140])
    window.offset = window.initial_offset + [1000, 0]
    initial = window.capture()
    registered = tracker.locate_map(initial, require_player=False)
    assert registered["status"] == "registered" and registered["player"] is None
    drags = len(window.drags)
    captures = window.captures
    observation = recover_player_map(tracker, window.capture, window.drag,
                                     lambda _: None, lambda: None, initial_image=initial)
    assert observation["status"] == "localized"
    assert np.allclose(observation["player"]["reference"], position, atol=2)
    assert len(window.drags) - drags >= 4
    assert window.captures - captures == len(window.drags) - drags


def test_failed_registration_reverses_exactly_the_last_pan_once():
    window = MapWindow()
    _, _, survey, position = setup(window)
    # expand's starting capture is valid; the next, after dragging, is lost.
    window.corrupt_captures.add(window.captures + 2)
    assert survey.expand(position, [1250, 140])
    assert np.allclose(window.drags[1], window.initial_offset)
    assert not np.allclose(window.drags[0], window.drags[1])
    # A restored view permits another branch; pending work alone is not progress.
    assert len(survey._attempted) >= 2
    assert len(survey.views) > 1


def test_same_view_refresh_repairs_player_occlusion_before_trying_any_pan():
    window = MapWindow()
    _, navmap, survey, position = setup(window)
    target = np.asarray(position) + [100, 0]
    assert survey.expand(position, target)
    seen = len(survey.views)
    x, y = np.rint(position - navmap.origin).astype(int)
    navmap.states[y - 8:y + 9, x - 8:x + 9] = 0
    navmap._grid_cache = navmap._distance_cache = None
    assert not navmap.plan(position, target)
    assert survey.expand(position, target)
    assert navmap.plan(position, target)
    assert len(survey.views) == seen
    assert not window.drags


def test_unreachable_pan_frontiers_are_exhausted_without_claiming_progress():
    window = MapWindow()
    _, navmap, survey, position = setup(window)

    def blocked_pan(start, end, seconds):
        window.drags.append(window.offset.copy())
        return True

    survey.drag = blocked_pan
    assert not survey.expand(position, [1250, 140])
    assert not navmap.plan(position, [1250, 140])
    assert len(window.drags) == 4
    assert not survey.pending
    assert not survey.expand(position, [1250, 140])
    assert len(window.drags) == 4


def test_expand_uses_one_shared_pan_budget_and_preserves_frontiers_on_limit():
    window = MapWindow()
    tracker, navmap, _, position = setup(window)
    survey = MapSurvey(tracker, navmap, window.capture, window.drag, lambda _: None,
                       lambda: None, max_pans=4)
    target = [1250, 140]
    assert survey.expand(position, target)
    first_pans = survey.pans
    assert first_pans > 0
    assert survey.expand(position, target)
    assert survey.pans > first_pans
    for _ in range(4):
        survey.expand(position, target)
        if survey.incomplete_reason:
            break
    assert survey.pans == len(window.drags) <= 4
    assert survey.incomplete_reason == "pan_budget_exhausted"
    assert survey.pending
    pending_edges = [edge[:3] for edge in survey.pending]
    assert any(edge not in survey._attempted for edge in pending_edges)
    stopped_pans = survey.pans
    assert not survey.expand(position, target)
    assert survey.pans == len(window.drags) == stopped_pans
    assert survey.incomplete_reason == "pan_budget_exhausted"
    assert [edge[:3] for edge in survey.pending] == pending_edges


def test_pan_budget_reserves_and_counts_one_rollback_drag():
    window = MapWindow()
    tracker, navmap, _, position = setup(window)
    # expand first captures once; the next frame after the first pan is invalid,
    # so that gesture must be reversed within the same two-pan allowance.
    window.corrupt_captures.add(window.captures + 2)
    survey = MapSurvey(tracker, navmap, window.capture, window.drag, lambda _: None,
                       lambda: None, max_pans=2)

    survey.expand(position, [1250, 140])

    assert survey.pans == len(window.drags) == 2
    assert np.allclose(window.drags[1], window.initial_offset)
    assert survey.incomplete_reason == "pan_budget_exhausted"
    assert survey.pending


def test_failed_registration_after_reversal_stops_without_more_blind_pans():
    window = MapWindow()
    _, _, survey, position = setup(window)
    window.corrupt_captures.update([window.captures + 2, window.captures + 3])
    with pytest.raises(RuntimeError, match="撤销拖动后仍无法定位"):
        survey.expand(position, [1250, 140])
    assert len(window.drags) == 2
