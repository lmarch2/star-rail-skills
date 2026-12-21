from pathlib import Path

import cv2
import numpy as np
import pytest

from utils.navigation_tracking import MapTracker, _arrow, read_camera_heading, read_map_scope


VIEWPORT = (200, 120, 800, 520)
MINIMAP = (20, 20, 200, 200)


def _reference(seed=16):
    rng = np.random.default_rng(seed)
    image = np.full((520, 800, 3), 95, np.uint8)
    for index in range(250):
        x, y = rng.integers([12, 12], [770, 490])
        width, height = rng.integers(7, 25, 2)
        color = int(rng.integers(130, 230))
        cv2.rectangle(image, (x, y), (x + width, y + height), (color,) * 3, 2)
        cv2.putText(image, str(index), (x, y), cv2.FONT_HERSHEY_SIMPLEX, .3, (40,) * 3)
    return image


def _draw_arrow(image, center, heading=0., scale=720 / 1080):
    c, s = np.cos(heading), np.sin(heading)
    polygon = np.array([[14, 0], [-8, -8], [-3, 0], [-8, 8]]) * scale
    polygon = polygon @ np.array([[c, s], [-s, c]]) + center
    cv2.fillPoly(image, [np.rint(polygon).astype(np.int32)], (255, 220, 0))


def _map_screen(reference, position=(400, 260), scale=1., rotation=0., shift=(200, 120)):
    c, s = np.cos(rotation) * scale, np.sin(rotation) * scale
    matrix = np.array([[c, -s, shift[0]], [s, c, shift[1]]])
    screen = cv2.warpAffine(reference, matrix, (1280, 720))
    player = matrix[:, :2] @ position + matrix[:, 2]
    _draw_arrow(screen, player, rotation)
    return screen, matrix


def _mini_screen(reference, position, scale=1., rotation=0., arrow_heading=-np.pi / 2, fan=False):
    c, s = np.cos(rotation) * scale, np.sin(rotation) * scale
    center = np.array([120, 120])
    matrix = np.array([[c, -s, 0], [s, c, 0]])
    matrix[:, 2] = center - matrix[:, :2] @ position
    screen = cv2.warpAffine(reference, matrix, (1280, 720))
    mask = np.zeros(screen.shape[:2], np.uint8)
    cv2.circle(mask, (120, 120), 90, 255, -1)
    screen[mask == 0] = 0
    if fan:
        color = cv2.cvtColor(np.uint8([[[90, 90, 180]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        cv2.ellipse(screen, (120, 120), (40, 40), 0, -35, 35, color, -1)
    _draw_arrow(screen, center, arrow_heading + rotation)
    return screen, matrix


def test_map_capture_has_no_region_metadata_and_registers_pan_zoom_rotation():
    reference = _reference()
    initial, _ = _map_screen(reference)
    tracker = MapTracker(initial, viewport=VIEWPORT, minimap=MINIMAP)
    screenshot, expected = _map_screen(reference, position=(280, 210), scale=1.12,
                                       rotation=.1, shift=(230, 80))
    result = tracker.locate_map(screenshot)
    assert result["status"] == "localized"
    assert np.allclose(result["player"]["reference"], [280, 210], atol=2)
    assert np.allclose(result["matrix_reference_to_screen"], expected, atol=1)
    assert abs(result["heading"]) < .15
    assert result["camera_heading"] is None
    assert result["elapsed_ms"] > 0


@pytest.mark.parametrize("scale", [.65, 1., 1.6])
def test_minimap_tracks_local_motion_and_changed_scale(scale):
    reference = _reference()
    initial, _ = _map_screen(reference)
    tracker = MapTracker(initial, viewport=VIEWPORT, minimap=MINIMAP)
    assert tracker.locate_map(initial)["status"] == "localized"
    screen, _ = _mini_screen(reference, [411, 267], scale=scale)
    result = tracker.locate_minimap(screen)
    assert result["status"] == "localized", result
    assert np.allclose(result["player"]["reference"], [411, 267], atol=2)
    assert abs(result["heading"] + np.pi / 2) < .2
    assert result["camera_heading"] is None


def test_camera_fan_is_separate_from_player_arrow_and_transformed_to_reference():
    reference = _reference()
    initial, _ = _map_screen(reference)
    tracker = MapTracker(initial, viewport=VIEWPORT, minimap=MINIMAP)
    tracker.locate_map(initial)
    screen, _ = _mini_screen(reference, [405, 265], fan=True)
    result = tracker.locate_minimap(screen)
    assert result["status"] == "localized", result
    assert abs(result["heading"] + np.pi / 2) < .2
    assert result["camera_heading"] is not None
    assert abs(result["camera_heading"]) < .1


@pytest.mark.parametrize("fan", [True, False])
def test_camera_can_be_read_without_a_map_and_never_uses_player_heading(fan):
    screen, _ = _mini_screen(_reference(), [405, 265], fan=fan, arrow_heading=-np.pi / 2)
    heading = read_camera_heading(screen, minimap=MINIMAP)
    if fan:
        assert heading is not None
        assert abs(heading) < .1
    else:
        assert heading is None


def _scope_pair(scale=1., automation=False):
    image = np.full((1080, 1920, 3), 200, np.uint8)
    cv2.rectangle(image, (1421, 513), (1885, 612), (40,) * 3, -1)
    cv2.rectangle(image, (35, 750), (95, 1007), (110,) * 3, -1)
    cv2.rectangle(image, (40, 840), (90, 919), (240,) * 3, -1)
    # The player is on floor one, while the displayed/selected map is floor two.
    cv2.fillPoly(image, [np.int32([[58, 932], [72, 932], [65, 946]])], (255, 220, 0))
    lines = []
    for text, box in [("导航", [102, 40, 147, 66]), ("匹诺康尼", [102, 68, 204, 98]),
                      ("朝露公馆", [1480, 245, 1640, 280]), ("黄金的时刻", [1482, 545, 1627, 579]),
                      ("3层", [45, 778, 85, 806]), ("2层", [45, 865, 85, 892]),
                      ("1层", [45, 951, 85, 978])]:
        x1, y1, x2, y2 = box
        polygon = (np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]) * scale).tolist()
        lines.append((polygon, (text, .99)) if automation else {"box": polygon, "txt": text, "score": .99})
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST), lines


@pytest.mark.parametrize("scale,automation", [(1., False), (.5, True)])
def test_scope_reads_selected_region_and_floor_instead_of_first_row_or_player_marker(scale, automation):
    image, lines = _scope_pair(scale, automation)
    assert read_map_scope(image, lines) == {"planet": "匹诺康尼", "region": "黄金的时刻", "floor": "2层"}


@pytest.mark.parametrize("automation", [False, True])
def test_scope_ignores_selected_row_up_arrow_decoration(automation):
    image, lines = _scope_pair(automation=automation)
    expected = read_map_scope(image, lines)
    if automation:
        lines = [(box, ("↑" + text if text == "黄金的时刻" else text, score))
                 for box, (text, score) in lines]
    else:
        lines = [dict(line, txt="↑" + line["txt"]) if line["txt"] == "黄金的时刻" else line
                 for line in lines]
    assert read_map_scope(image, lines) == expected


@pytest.mark.parametrize("missing", ["region_selection", "floor_selection", "floor_text"])
def test_scope_is_unknown_when_selection_or_corresponding_text_is_missing(missing):
    image, lines = _scope_pair()
    if missing == "region_selection":
        image[513:613, 1421:1886] = 200
    elif missing == "floor_selection":
        image[840:920, 40:91] = 110
    else:
        lines = [line for line in lines if line["txt"] != "2层"]
    assert read_map_scope(image, lines) is None


def test_expanding_reference_preserves_original_pixel_coordinates():
    reference = _reference()
    initial, _ = _map_screen(reference)
    tracker = MapTracker(initial, viewport=VIEWPORT, minimap=MINIMAP)
    expanded = np.pad(reference, ((80, 50), (90, 70), (0, 0)))
    tracker.update_reference(expanded, origin=(-90, -80))
    result = tracker.locate_map(initial)
    assert result["status"] == "localized"
    assert np.allclose(result["player"]["reference"], [400, 260], atol=2)


def test_real_partial_zoom_registration_requires_distributed_geometry_and_matching_layout():
    # Grayscale crops of the same floor, captured before/after a map zoom.
    # Paper and map decorations create enough outliers to fail the normal ratio.
    fixtures = Path(__file__).parent / "fixtures" / "navigation-map"
    tracker = MapTracker(fixtures / "zoom-source.webp", viewport=(0, 0, 800, 500))
    tracker.viewport = (0, 0, 536, 335)
    result = tracker.locate_map(fixtures / "zoom-target.webp", require_player=False)
    assert result["status"] == "registered", result
    assert result["quality"]["inlier_ratio"] < .55
    assert result["quality"]["geometry_verified"]
    matrix = np.asarray(result["matrix_reference_to_screen"])
    assert abs(np.linalg.norm(matrix[:, 0]) - .671) < .01
    assert np.linalg.norm(matrix[:, 2]) < 3


def test_shared_outlines_of_different_floors_do_not_verify_the_layout():
    first = np.full((240, 400, 3), 205, np.uint8)
    cv2.rectangle(first, (30, 40), (180, 200), (65,) * 3, -1)
    cv2.rectangle(first, (220, 40), (370, 200), (160,) * 3, -1)
    other = np.full_like(first, 205)
    cv2.rectangle(other, (30, 40), (180, 200), (160,) * 3, -1)
    cv2.rectangle(other, (220, 40), (370, 200), (65,) * 3, -1)
    tracker = MapTracker(first, viewport=(0, 0, 400, 240))
    assert tracker._layout_agreement(np.float64([[1, 0, 0], [0, 1, 0]]), other, [0, 0]) < .1


def test_native_feature_pool_survives_same_atlas_expansion_and_is_bounded_per_tracker():
    reference = _reference()
    initial, _ = _map_screen(reference)
    tracker = MapTracker(initial, viewport=VIEWPORT, minimap=MINIMAP)
    for _ in range(5):
        assert tracker.locate_map(initial)["status"] == "localized"
    assert 1 <= len(tracker._native_map_features) <= 3
    tracker.update_reference(np.pad(reference, ((80, 50), (90, 70), (0, 0))), origin=(-90, -80))
    mini, _ = _mini_screen(reference, [411, 267])
    result = tracker.locate_minimap(mini)
    assert result["status"] == "localized", result
    assert result["quality"]["native_reference"]
    assert np.allclose(result["player"]["reference"], [411, 267], atol=2)
    other_scope = MapTracker(initial, viewport=VIEWPORT, minimap=MINIMAP)
    assert other_scope._native_map_features == []


def test_map_images_can_be_loaded_from_chinese_windows_paths(tmp_path):
    screen, _ = _map_screen(_reference())
    path = tmp_path / "导航地图.png"
    ok, encoded = cv2.imencode(".png", screen)
    assert ok
    path.write_bytes(encoded.tobytes())
    tracker = MapTracker(path, viewport=VIEWPORT, minimap=MINIMAP)
    assert tracker.locate_map(path)["status"] == "localized"


def test_pan_can_register_without_player_but_never_fabricates_player_position():
    reference = _reference()
    initial, _ = _map_screen(reference)
    tracker = MapTracker(initial, viewport=VIEWPORT, minimap=MINIMAP)
    no_player = cv2.cvtColor(cv2.cvtColor(initial, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert tracker.locate_map(no_player)["status"] == "not_localized"
    registered = tracker.locate_map(no_player, require_player=False)
    assert registered["status"] == "registered"
    assert registered["player"] is None


def test_missing_or_different_map_stops_tracking():
    reference = _reference()
    initial, _ = _map_screen(reference)
    tracker = MapTracker(initial, viewport=VIEWPORT, minimap=MINIMAP)
    tracker.locate_map(initial)
    assert tracker.locate_minimap(np.zeros_like(initial))["status"] == "not_localized"
    unrelated, _ = _mini_screen(_reference(981), [405, 265])
    assert tracker.locate_minimap(unrelated)["status"] == "not_localized"


@pytest.mark.parametrize("scale", [.65, 1., 1.6])
def test_geometry_fallback_tracks_when_map_shading_prevents_feature_matching(scale):
    reference = _reference()
    initial, _ = _map_screen(reference)
    tracker = MapTracker(initial, viewport=VIEWPORT, minimap=MINIMAP)
    tracker.locate_map(initial)
    tracker.descriptors = None  # exercise the alternative for differently rendered maps
    mini, _ = _mini_screen(reference, [411, 267], scale=scale)
    result = tracker.locate_minimap(mini)
    assert result["status"] == "localized", result
    assert result["quality"]["method"] == "edges"
    assert np.allclose(result["player"]["reference"], [411, 267], atol=3)


def test_repeated_corridors_do_not_resolve_an_ambiguous_position():
    tile = np.full((50, 50, 3), 80, np.uint8)
    cv2.rectangle(tile, (7, 8), (34, 31), (190,) * 3, 2)
    reference = np.tile(tile, (11, 16, 1))[:520]
    initial, _ = _map_screen(reference)
    tracker = MapTracker(initial, viewport=VIEWPORT, minimap=MINIMAP)
    tracker.last_position = np.array([400, 260])
    tracker.descriptors = None
    mini, _ = _mini_screen(reference, [405, 265])
    assert tracker.locate_minimap(mini)["status"] == "not_localized"


def test_confirmed_scale_still_rejects_repeated_corridor_position_aliases():
    tile = np.full((50, 50, 3), 80, np.uint8)
    cv2.rectangle(tile, (7, 8), (34, 31), (190,) * 3, 2)
    reference = np.tile(tile, (11, 16, 1))[:520]
    initial, _ = _map_screen(reference)
    tracker = MapTracker(initial, viewport=VIEWPORT, minimap=MINIMAP)
    tracker.last_position = np.array([400, 260])
    tracker.minimap_scale = 1.
    tracker.descriptors = None
    mini, _ = _mini_screen(reference, [405, 265])
    assert tracker.locate_minimap(mini)["status"] == "not_localized"
    assert np.array_equal(tracker.last_position, [400, 260])


@pytest.mark.parametrize("name,expected", [("player.png", True), ("offscreen-right.png", False), ("offscreen-bottom.png", False)])
def test_real_player_fixture_and_edge_indicators(name, expected):
    patch = cv2.imread(str(Path(__file__).parent / "fixtures" / "map-player" / name))
    result = _arrow(patch)
    assert (result is not None) == expected
    if result:
        assert result[1][0] > 0 and result[1][1] < 0


@pytest.mark.parametrize("name", ["touching-anchor.png", "touching-anchor-zoom.png"])
def test_real_arrow_with_connected_anchor_outline_recovers_only_visible_sprite(name):
    patch = cv2.imread(str(Path(__file__).parent / "fixtures/map-player" / name))
    arrow = _arrow(patch, stable_center=True)
    assert arrow is not None
    assert np.allclose(arrow[0], [63.5, 62.5], atol=1.)
    assert arrow[1][1] < 0  # The real sprite faces up; the anchor is not its heading.
    without_arrow = patch.copy()
    without_arrow[49:77, 52:78] = 65
    assert _arrow(without_arrow, stable_center=True) is None


def test_multiple_visible_arrows_remain_ambiguous():
    image = np.full((216, 384, 3), 65, np.uint8)
    for center in ([110, 100], [230, 100]):
        _draw_arrow(image, center, scale=1.)
    assert _arrow(image, stable_center=True) is None


def test_real_challenge_outline_is_not_a_second_solid_player_arrow():
    patch = cv2.imread(str(Path(__file__).parent / "fixtures/map-player/touching-challenge.png"))
    arrow = _arrow(patch, stable_center=True)
    assert arrow is not None
    assert np.allclose(arrow[0], [64.75, 62.25], atol=1.)
    assert arrow[1][0] < 0
    # The thin reel outline alone previously looked like a four-corner arrow.
    assert _arrow(patch[60:94, 39:59], stable_center=True) is None


def test_real_player_body_remains_observable_when_touching_challenge_icon():
    patch = cv2.imread(str(Path(__file__).parent / "fixtures/map-player/overlapping-challenge.png"))
    arrow = _arrow(patch, stable_center=True)
    assert arrow is not None
    assert np.allclose(arrow[0], [63., 63.], atol=1.)
    assert arrow[1][1] < 0
    # Blue challenge outlines retain the wider cyan mask for map registration;
    # they do not belong to the filled player's narrower hue range.
    without_arrow = patch.copy()
    without_arrow[51:78, 49:73] = 65
    assert _arrow(without_arrow, stable_center=True) is None


def test_real_auto_centered_map_arrow_anchor_stays_stable_across_directions():
    # Same screen crop from two actual areas after each big-map reopen. The
    # shared screen anchor is measured from these observations, not hardcoded.
    # Its maximum deviation is below 1px; pairwise differences still reach
    # ~1.58px because of rasterization, so this does not promise finer accuracy.
    fixtures = Path(__file__).parent / "fixtures/map-player"
    centroids, anchors = [], []
    for path in sorted(fixtures.glob("anchor-*.webp")):
        patch = cv2.imread(str(path))
        original = _arrow(patch)
        stable = _arrow(patch, stable_center=True)
        assert original is not None and stable is not None
        assert np.array_equal(original[1], stable[1])  # Heading keeps its old vector.
        centroids.append(original[0])
        anchors.append(stable[0])
    assert len(anchors) == 8
    anchors, centroids = np.asarray(anchors), np.asarray(centroids)
    assert np.linalg.norm(anchors - anchors.mean(axis=0), axis=1).max() < 1
    assert np.linalg.norm(centroids - centroids.mean(axis=0), axis=1).max() > 2


def _arena_pair(name):
    fixtures = Path(__file__).parent / "fixtures/navigation-map"
    reference = cv2.imread(str(fixtures / "arena-reference.webp"))
    mini = cv2.imread(str(fixtures / name))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[51:251, 40:240] = mini
    tracker = MapTracker(reference, viewport=(0, 0, reference.shape[1], reference.shape[0]))
    tracker.last_position = np.array([635.193, 293.977]) - [380, 40]
    return tracker, frame, mini


def test_real_arena_roads_verify_half_scale_despite_fixed_size_glyphs():
    # Real initial map and pre-move minimap from the failed live run. No manual
    # route, new feature points or per-map runtime thresholds are supplied.
    tracker, frame, _ = _arena_pair("arena-mini-before.webp")
    expected = tracker.last_position.copy()
    result = tracker.locate_minimap(frame)
    assert result["status"] == "localized", result
    assert np.linalg.norm(np.array(result["player"]["reference"]) - expected) < 4
    assert .46 <= tracker.minimap_scale <= .56
    assert result["quality"]["geometry_forward"] >= .65
    assert result["quality"]["geometry_reverse"] >= .65
    repeated = tracker.locate_minimap(frame)
    assert repeated["status"] == "localized", repeated
    assert repeated["quality"]["scale_search"] == "confirmed"
    assert np.linalg.norm(np.array(repeated["player"]["reference"]) - expected) < 4
    assert repeated["quality"]["score"] >= .70
    assert repeated["quality"]["peak_margin"] >= .045
    assert repeated["quality"]["geometry_forward"] >= .65
    assert repeated["quality"]["geometry_reverse"] >= .65
    assert repeated["quality"]["geometry_sectors"] >= 4
    assert repeated["quality"]["geometry_coverage"] >= .55


def test_real_icon_alias_with_precise_inliers_cannot_override_roads():
    tracker, frame, mini = _arena_pair("arena-mini-alias.webp")
    # frame0095 previously passed SIFT with 8/9 inliers and ~.16 px median
    # error, yet its .801 scale put the player ~60 px away from the map reading.
    wrong = np.array([[.8012736112274114, -.002848087575719912, -415.97330964240024],
                      [.002848087575719912, .8012736112274114, -139.22201520638689]])
    wrong[:, 2] += wrong[:, :2] @ [380, 40]
    geometry = tracker._mini_geometry(wrong, mini, [40, 51])
    assert not tracker._geometry_ok(geometry)
    result = tracker.locate_minimap(frame)
    if result["status"] == "localized":
        assert .46 <= tracker.minimap_scale <= .56
        wrong_position = np.array([695.1298700996549, 356.6995808177885]) - [380, 40]
        assert np.linalg.norm(np.array(result["player"]["reference"]) - wrong_position) > 40
    else:
        assert result["status"] == "not_localized"


@pytest.mark.parametrize("frame,previous,expected", [
    (22, [653.5416, 290.3836], [652.7920, 289.7350]),
    (24, [652.7920, 289.7350], [648.1872, 289.7094]),
    (26, [648.1872, 289.7094], [663.0576, 301.5924]),
    (28, [663.0576, 301.5924], [665.6794, 290.9060]),
])
def test_real_transparent_minimap_ignores_scene_edges_and_fixed_size_arrow_centroid(frame, previous, expected):
    # Four actual minimaps, each followed by a stopped big-map observation.
    # Previous is the preceding reliable map reading, not the expected answer.
    # Frame26 faces right: treating its sprite centroid as scaled road position
    # introduced 6.26px error even after selecting the correct road geometry.
    fixtures = Path(__file__).parent / "fixtures/navigation-map"
    reference = cv2.imread(str(fixtures / "entrance-reference.webp"))
    mini = cv2.imread(str(fixtures / f"entrance-mini-{frame:04d}.webp"))
    screen = np.zeros((1080, 1920, 3), np.uint8)
    screen[51:251, 40:240] = mini
    tracker = MapTracker(reference, viewport=(0, 0, reference.shape[1], reference.shape[0]))
    tracker.update_reference(reference, origin=[-4, -4])
    tracker.last_position = np.asarray(previous)
    for attempt in range(2):
        result = tracker.locate_minimap(screen)
        assert result["status"] == "localized", result
        assert np.linalg.norm(np.array(result["player"]["reference"]) - expected) < 4
        assert result["player"]["screen"] == [140., 151.]
        quality = result["quality"]
        assert quality["edge_style"] == "strong"
        assert quality["score"] >= .70 and quality["peak_margin"] >= .045
        assert quality["geometry_forward"] >= .65 and quality["geometry_reverse"] >= .65
        assert quality["geometry_sectors"] >= 4 and quality["geometry_coverage"] >= .55
        if attempt:
            assert quality["scale_search"] == "confirmed"
