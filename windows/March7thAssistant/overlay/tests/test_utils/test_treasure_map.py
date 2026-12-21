import cv2
import numpy as np
import pytest
from pathlib import Path

from utils.treasure_map import TreasureMapLocator, follow_waypoints, _player_arrow


@pytest.mark.parametrize("fixture,expected", [
    ("player.png", 1), ("offscreen-right.png", 0), ("offscreen-bottom.png", 0),
])
@pytest.mark.parametrize("center", [(764, 534), (1320, 534)])
def test_real_player_and_offscreen_indicators(fixture, expected, center):
    patch = cv2.imread(str(Path(__file__).parent / "fixtures" / "map-player" / fixture))
    screen = np.full((1080, 1920, 3), 220, np.uint8)
    x, y = center
    screen[y-45:y+45, x-45:x+45] = patch
    assert len(_player_arrow(screen)) == expected


def test_offscreen_indicator_keeps_marker_registration_but_not_player_location():
    locator, screen, _ = _map_pair()
    screen = cv2.cvtColor(cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    patch = cv2.imread(str(Path(__file__).parent / "fixtures/map-player/offscreen-right.png"))
    screen[490:580, 1275:1365] = patch
    assert locator.locate(screen)["status"] == "not_localized"
    registered = locator.locate(screen, require_player=False)
    assert registered["status"] == "registered"
    assert registered["player"] is None
    assert np.allclose(registered["markers"][0]["screen"], [542, 511], atol=1)


def _map_pair():
    reference = np.full((512, 512, 3), 220, np.uint8)
    rng = np.random.default_rng(16)
    for index in range(90):
        x, y = (int(v) for v in rng.integers(20, 460, 2))
        width, height = (int(v) for v in rng.integers(10, 45, 2))
        cv2.rectangle(reference, (x, y), (x + width, y + height), (60, 60, 60), 2)
        cv2.putText(reference, str(index), (x, y), cv2.FONT_HERSHEY_SIMPLEX, .35, (30, 30, 30), 1)
    matrix = np.float32([[1.1, 0, 300], [0, 1.1, 280]])
    screen = cv2.warpAffine(reference, matrix, (1920, 1080), borderValue=(220, 220, 220))
    cv2.fillPoly(screen, [np.int32([[650, 580], [640, 602], [650, 595], [660, 602]])], (255, 220, 0))
    metadata = {"crop": [0, 0, 512, 512], "points": [
        {"id": 1, "kind": "chest", "floor": "1F", "pixel": [220, 210]},
    ]}
    return TreasureMapLocator(reference, metadata), screen, matrix


def test_known_similarity_transform_localizes_marker_and_player():
    locator, screen, expected = _map_pair()
    result = locator.locate(screen)
    assert result["status"] == "localized"
    assert result["quality"]["inliers"] >= 25
    assert np.allclose(result["markers"][0]["screen"], [542, 511], atol=1)
    player = result["player"]
    projected = expected[:, :2] @ player["reference"] + expected[:, 2]
    assert np.allclose(projected, player["screen"], atol=1)


def test_missing_map_or_nonunique_player_is_not_localized():
    locator, screen, _ = _map_pair()
    assert locator.locate(np.full_like(screen, 220))["status"] == "not_localized"
    assert locator.locate(screen[:500])["status"] == "not_localized"
    gray_screen = cv2.cvtColor(cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    result = locator.locate(gray_screen)
    assert result["status"] == "not_localized"
    assert result["reason"] == "player_arrow_not_unique"
    registered = locator.locate(gray_screen, require_player=False)
    assert registered["status"] == "registered"
    assert registered["player"] is None
    assert np.allclose(registered["markers"][0]["screen"], [542, 511], atol=1)
    assert np.asarray(registered["matrix_reference_to_screen"]).shape == (2, 3)


@pytest.mark.parametrize("speed", [.6, 1.6, 2.0])
def test_waypoints_converge_with_speed_error_and_overshoot(speed):
    directions = {"w": [33.73, 25.97], "d": [-16.73, 25.57]}
    position = np.array([3945.37, 4752.03])
    waypoints = [[4015, 4795], [4090, 4850], [4150, 4895], [4020, 4820]]
    movements = []
    reports = []
    checkpoints = []

    def observe():
        return {"status": "localized", "player": {"reference": position.tolist()}}

    def move(key, seconds):
        movements.append((key, seconds))
        vector = np.array(directions["w" if key in "ws" else "d"])
        position[:] += vector * seconds * speed * (1 if key in "wd" else -1)

    result = follow_waypoints(waypoints, observe, move, directions,
                              lambda: checkpoints.append(True), reports.append)
    assert result["waypoints_reached"] == len(waypoints)
    assert np.linalg.norm(position - waypoints[-1]) <= 12
    assert all(0 < seconds <= .8 for _, seconds in movements)
    assert any(key in "sa" for key, _ in movements)
    assert len(checkpoints) == len(movements) + len(waypoints)
    assert reports and all(isinstance(message, str) for message in reports)


def test_waypoints_stop_when_stuck():
    movements = []
    with pytest.raises(RuntimeError, match="连续两次"):
        follow_waypoints(
            [[100, 100]],
            lambda: {"status": "localized", "player": {"reference": [0, 0]}},
            lambda key, seconds: movements.append((key, seconds)),
            {"w": [33.73, 25.97], "d": [-16.73, 25.57]}, lambda: None,
        )
    assert len(movements) == 2


def test_waypoints_stop_without_reobserving_after_unconfirmed_interaction():
    observations = []
    movements = []

    def observe():
        observations.append(True)
        return {"status": "localized", "player": {"reference": [0, 0]}}

    def move(key, seconds):
        movements.append((key, seconds))
        return "unconfirmed"

    result = follow_waypoints([[0, 0], [100, 0]], observe, move,
                              {"w": [40, 0], "d": [0, 40]}, lambda: None)
    assert result == {"status": "unconfirmed", "position": [0., 0.],
                      "waypoints_reached": 1, "moves": 1}
    assert len(observations) == 1
    assert len(movements) == 1


def test_waypoints_approach_target_with_unequal_nonorthogonal_directions():
    # 按线性分解的最长用时选轴会先沿 s 连走六次，越走越远。
    directions = {"w": [10, 0], "d": [100, 40]}
    target = np.array([1, 20])
    position = np.zeros(2)
    distances = [float(np.linalg.norm(target - position))]

    def move(key, seconds):
        vector = np.array(directions["w" if key in "ws" else "d"])
        position[:] += vector * seconds * (1 if key in "wd" else -1)
        distances.append(float(np.linalg.norm(target - position)))

    result = follow_waypoints(
        [target], lambda: {"status": "localized", "player": {"reference": position.tolist()}},
        move, directions, lambda: None,
    )
    assert result["status"] == "arrived"
    assert distances[-1] <= 12
    assert all(after < before for before, after in zip(distances, distances[1:]))


def test_waypoints_stop_after_six_moves_without_distance_progress():
    positions = iter([
        [3199.14, 3640.94], [3203.44, 3640.37], [3211.14, 3643.11],
        [3209.30, 3641.33], [3213.34, 3644.66], [3211.68, 3642.52],
        [3204.50, 3641.12], [3208.27, 3641.24], [3215.68, 3646.31],
    ])
    movements = []
    with pytest.raises(RuntimeError, match="6 次移动未缩短至少 2 像素"):
        follow_waypoints(
            [[3204, 3655]],
            lambda: {"status": "localized", "player": {"reference": next(positions)}},
            lambda key, seconds: movements.append((key, seconds)),
            {"w": [-30.3637, 10.9772], "d": [-12.5777, -19.0118]}, lambda: None,
            tolerance=5,
        )
    assert len(movements) == 6


def test_small_corrections_that_approach_target_are_not_stalled():
    position = np.array([11., 0.])
    movements = []

    def move(key, seconds):
        before = position.copy()
        position[0] += (1 if key == "w" else -1) * 40 * seconds * .3
        movements.append(float(np.linalg.norm(position - before)))

    result = follow_waypoints(
        [[0, 0]], lambda: {"status": "localized", "player": {"reference": position.tolist()}},
        move, {"w": [40, 0], "d": [0, 40]}, lambda: None, tolerance=5,
    )
    assert result["status"] == "arrived"
    assert np.linalg.norm(position) <= 5
    assert len([distance for distance in movements if distance < 2]) >= 2


def test_live_slow_progress_stops_before_repeated_map_cycles():
    # 生研院实测：每轮预期推进约 34 px，却只推进约 7 px，旧规则持续蹭行二十轮。
    positions = iter([[3941.30, 4721.26], [3947.00, 4725.68],
                      [3952.64, 4729.91], [3958.33, 4734.18]])
    movements = []
    with pytest.raises(RuntimeError, match="连续 3 次实际推进不足"):
        follow_waypoints(
            [[4085.18, 4858.91]],
            lambda: {"status": "localized", "player": {"reference": next(positions)}},
            lambda key, seconds: movements.append((key, seconds)),
            {"w": [33.7343, 25.9687], "d": [-16.726, 25.574]}, lambda: None,
            tolerance=8,
        )
    assert len(movements) == 3


def test_offscreen_marker_is_reobserved_after_each_bounded_pan():
    from utils.treasure_map import focus_map_marker, VIEWPORT
    position = np.array([1358.49, 1716.25])  # 实测屏外锚点投影
    pans = []

    def drag(start, end):
        pans.append((start, end))
        position[:] += (np.array(end) - start) * [1920, 1080]

    def observe():
        return {"status": "registered", "markers": [{"id": 4744, "screen": position.tolist()}]}

    result = focus_map_marker(4744, observe, drag, lambda: None)
    assert np.allclose(result, position)
    assert len(pans) == 2
    x, y, w, h = VIEWPORT
    for start, end in pans:
        for px, py in np.array([start, end]) * [1920, 1080]:
            assert x <= px <= x + w and y <= py <= y + h


def test_registration_failure_allows_only_one_calibrated_recovery_pan():
    from utils.treasure_map import focus_map_marker
    pans = []
    with pytest.raises(RuntimeError, match="未注册"):
        focus_map_marker(4744, lambda: {"status": "not_localized"},
                         lambda *p: pans.append(p), lambda: None,
                         [[.4, .3], [.4, .7]])
    assert len(pans) == 1


def test_adjacent_waypoints_reuse_position_until_next_move():
    observations = []
    position = [0., 0.]

    def observe():
        observations.append(position.copy())
        return {"status": "localized", "player": {"reference": position.copy()}}

    def move(key, seconds):
        position[0] += seconds * 40

    result = follow_waypoints([[20, 0], [40, 0]], observe, move,
                              {"w": [40, 0], "d": [0, 40]}, lambda: None, tolerance=8)
    assert result["waypoints_reached"] == 2
    assert len(observations) == result["moves"] + 1
