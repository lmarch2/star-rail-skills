from pathlib import Path

import cv2
import numpy as np
import pytest

from utils.navigation_map import BLOCKED, UNKNOWN, WALKABLE, NavigationMap, extract_traversability


def _assert_route_clear(navmap, route):
    assert route
    assert all(navmap.line_clear(first, second) for first, second in zip(route, route[1:]))


def test_u_shaped_obstacle_requires_initially_moving_away_from_goal():
    mask = np.ones((80, 100), np.int8)
    # U opens to the left. Starting inside, reaching the right requires retreat.
    mask[20:25, 20:75] = BLOCKED
    mask[55:60, 20:75] = BLOCKED
    mask[20:60, 70:75] = BLOCKED
    navmap = NavigationMap.from_mask(mask, cell_size=2, clearance=2)
    start, goal = [55, 40], [90, 40]
    route = navmap.plan(start, goal)
    _assert_route_clear(navmap, route)
    assert route[0] == start and route[-1] == goal
    assert min(point[0] for point in route) < 20
    assert np.linalg.norm(np.array(route[1]) - goal) > np.linalg.norm(np.array(start) - goal)


def test_unknown_and_diagonal_wall_corners_are_not_passable():
    mask = np.array([[1, 0], [0, 1]], dtype=np.int8)
    navmap = NavigationMap.from_mask(mask, cell_size=1, clearance=0)
    assert navmap.plan([.5, .5], [1.5, 1.5]) == []
    assert not navmap.line_clear([.5, .5], [1.5, 1.5])
    mask = np.ones((15, 30), np.int8)
    mask[:, 14:16] = UNKNOWN
    navmap = NavigationMap.from_mask(mask, cell_size=1, clearance=0)
    assert navmap.plan([5, 7], [25, 7]) == []
    assert navmap.plan([5, 7], [14, 7]) == []


def test_clearance_rejects_a_corridor_too_narrow_for_character():
    mask = np.zeros((30, 50), np.int8)
    mask[13:17, :] = WALKABLE
    assert NavigationMap.from_mask(mask, 1, 0).plan([5, 15], [45, 15])
    assert NavigationMap.from_mask(mask, 1, 3).plan([5, 15], [45, 15]) == []


@pytest.mark.parametrize("direction", [[1, 0], [0, 1], [-1, 0], [1, 1], [-1, -1]])
def test_failed_segment_replans_locally_and_keeps_escape_from_current_cell(direction):
    navmap = NavigationMap.from_mask(np.ones((100, 100), np.int8), cell_size=4, clearance=3)
    start = np.array([48.2, 48.2])
    goal = start + np.array(direction) * 30
    navmap.block_segment(start, goal)
    assert navmap.is_walkable(start)
    assert not navmap.line_clear(start, goal)
    route = navmap.plan(start, goal)
    _assert_route_clear(navmap, route)
    assert len(route) > 2
    # A failed forward action did not erase a previously usable distant corridor.
    assert navmap.line_clear([8, 8], [80, 8])


@pytest.mark.parametrize("scale", [1, 2])
def test_verified_slide_marks_contact_surface_after_retreat_without_sealing_goal(scale):
    # 0183 的实测几何平移到局部画布；地图未画出实体，接触由往返位移确认。
    start = np.array([36.255628, 36.524460]) * scale
    contact = np.array([35.041365, 37.532961]) * scale
    planned_end = np.array([36.565624, 40.980409]) * scale
    position = np.array([35.369025, 23.518080]) * scale
    target = np.array([40.131519, 45.991732]) * scale
    retreat = np.array([-.365504, -13.763448]) * scale
    displacement = contact - start
    tangent = displacement / np.linalg.norm(displacement)
    missing = -retreat / .407 - displacement / .282
    missing -= tangent * float(missing @ tangent)
    normal = missing / np.linalg.norm(missing)
    navmap = NavigationMap.from_mask(np.ones((80 * scale, 80 * scale), np.int8),
                                    cell_size=4 * scale, clearance=3 * scale)
    for point in (start, contact):
        navmap.block_segment(point, point + normal * navmap.clearance, occupied=position)

    assert np.any(navmap._temporary)
    assert navmap.is_walkable(position)
    assert navmap.is_walkable(target)
    assert not navmap.line_clear(start, planned_end)
    _assert_route_clear(navmap, navmap.plan(position, target))
    southwest = np.array([22, 54]) * scale
    _assert_route_clear(navmap, navmap.plan(position, southwest))
    _assert_route_clear(navmap, navmap.plan(southwest, target))
    manual = np.array([34.332, 47.283]) * scale
    assert np.linalg.norm(manual - target) < 6 * scale
    if scale == 1:
        assert not navmap.line_clear(manual, target)
    assert navmap.line_clear(manual, target, precise=True)


@pytest.mark.parametrize("kind", ["wall", "contact"])
def test_precise_arrival_footprint_still_rejects_static_and_temporary_walls(kind):
    mask = np.ones((80, 80), np.int8)
    if kind == "wall":
        mask[:, 33] = BLOCKED
    navmap = NavigationMap.from_mask(mask, clearance=1)
    if kind == "contact":
        navmap.block_segment([29, 40], [33, 40], occupied=[20, 20])
    assert not navmap.line_clear([30, 40], [36, 40], precise=True)


def test_walked_connections_persist_but_temporary_block_does_not(tmp_path):
    navmap = NavigationMap.from_mask(np.ones((80, 100), np.int8), 2, 1, origin=(-10, 5))
    navmap.mark_traversed([5, 35], [70, 35])
    navmap.block_segment([20, 35], [70, 35])
    assert not navmap.line_clear([20, 35], [70, 35])
    path = tmp_path / "region-1F.npz"
    navmap.save(path)
    loaded = NavigationMap.load(path)
    assert np.array_equal(loaded.origin, [-10, 5])
    assert loaded.cell_size == 2 and loaded.clearance == 1
    assert loaded.traversed == navmap.traversed
    assert loaded.line_clear([20, 35], [70, 35])
    assert not loaded.failed_segments


def test_short_failed_correction_does_not_project_obstacle_onto_farther_goal():
    # Translated live 0179 contact: a 6px failed step formerly stamped an
    # 11px-ahead disk, covering the still-untried target and preventing detours.
    navmap = NavigationMap.from_mask(np.ones((100, 100), np.int8), origin=(-4, -4))
    start = [38.574876902096, 34.7700647656794]
    attempted_end = [37.1321463699697, 40.86575972805184]
    goal = [40.1315192070928, 45.99173223566197]
    navmap.block_segment(start, attempted_end)
    assert navmap.is_walkable(start)
    assert not navmap.line_clear(start, attempted_end)
    assert navmap.is_walkable(goal)
    route = navmap.plan(start, goal)
    _assert_route_clear(navmap, route)
    assert len(route) > 2
    assert route[-1] == goal


def test_real_map_patch_extracts_floor_and_obstacle_and_routes_around_it():
    # Existing game capture, not an authored navigation mask.
    path = Path(__file__).parents[2] / "assets/treasure_routes/life_sciences_institute/anchor-ecopark.png"
    image = cv2.imread(str(path))
    navmap = NavigationMap.from_screenshot(image, cell_size=2, clearance=2)
    assert navmap.states[30, 20] == WALKABLE
    assert navmap.states[80, 80] == BLOCKED
    assert navmap.states[95, 150] == UNKNOWN  # Map icon cannot assert a corridor.
    route = navmap.plan([20, 30], [150, 20])
    _assert_route_clear(navmap, route)
    assert len(route) > 2


def test_player_overlay_can_be_filled_but_unknown_background_is_preserved():
    image = np.full((80, 100, 4), [180, 180, 180, 255], np.uint8)
    image[:, :10, 3] = 0
    cv2.fillPoly(image, [np.int32([[45, 28], [37, 48], [45, 42], [53, 48]])], [255, 220, 0, 255])
    states = extract_traversability(image, player=[45, 40])
    assert states[38, 45] == WALKABLE
    assert np.all(states[:, :10] == UNKNOWN)


def test_registered_view_expands_without_moving_existing_coordinates(tmp_path):
    first = np.full((40, 60, 3), 180, np.uint8)
    cv2.rectangle(first, (25, 10), (35, 30), [40, 40, 40], -1)
    navmap = NavigationMap.from_screenshot(first, cell_size=2, clearance=1)
    second = np.full((40, 60, 3), 180, np.uint8)
    navmap.integrate(second, [[1, 0, -40], [0, 1, 0]])
    assert np.array_equal(navmap.origin, [-40, 0])
    assert navmap.image.shape[:2] == (40, 100)
    assert not navmap.is_walkable([30, 20])
    route = navmap.plan([-30, 20], [50, 20])
    _assert_route_clear(navmap, route)
    assert len(route) > 2
    path = tmp_path / "atlas.npz"
    navmap.save(path)
    loaded = NavigationMap.load(path)
    assert np.array_equal(loaded.image, navmap.image)
    assert loaded.plan([-30, 20], [50, 20]) == route


@pytest.mark.parametrize("name,player,goal", [
    ("film-park", [154.384, 131.287], [120, 60]),
    ("boundary-room", [130.093, 133.063], [100, 160]),
])
def test_live_map_dark_floor_is_not_confused_with_light_background(name, player, goal, tmp_path):
    # Crops from historical game captures 0343 and 0082. They cover different
    # regions, including an arrow on a room corner with mostly paper around it.
    image = cv2.imread(str(Path(__file__).parent / "fixtures/navigation-map" / f"{name}.png"))
    navmap = NavigationMap.from_screenshot(image, player=player)
    assert 35 <= navmap.appearance["floor_value"] <= 100
    assert navmap.states[160, 100] == WALKABLE  # Actual dark active-floor polygon.
    assert navmap.states[100, 235] == BLOCKED  # Paper / inactive-floor drawing.
    assert navmap.states[int(player[1]), int(player[0])] == WALKABLE
    _assert_route_clear(navmap, navmap.plan(player, goal))
    appearance = navmap.appearance.copy()
    path = tmp_path / "floor.npz"
    navmap.save(path)
    loaded = NavigationMap.load(path)
    # A pan without the player has mostly bright background. Do not relearn
    # the opposite polarity from that new view.
    pan = np.full((60, 80, 3), 190, np.uint8)
    pan[20:40, 10:70] = 65
    loaded.integrate(pan, [[1, 0, 300], [0, 1, 0]])
    assert loaded.appearance == appearance
    assert loaded.states[30, 330] == WALKABLE
    assert loaded.states[10, 330] == BLOCKED


def test_observed_player_can_retreat_from_clearance_boundary_without_erasing_wall():
    mask = np.ones((70, 80), np.int8)
    mask[10:55, 30:35] = BLOCKED
    navmap = NavigationMap.from_mask(mask, cell_size=2, clearance=3)
    start = [28.5, 30]
    assert not navmap.is_walkable(start)
    route = navmap.plan(start, [50, 30])
    _assert_route_clear(navmap, route)
    assert route[1][0] < start[0]
    assert not navmap.line_clear(start, [33, 30])
    navmap.mark_traversed(start, [26, 30])
    assert np.all(navmap.states[10:55, 30:35] == BLOCKED)


@pytest.mark.parametrize("wall", [False, True])
def test_small_start_island_can_exit_raw_floor_but_not_cross_a_wall(wall):
    mask = np.zeros((80, 100), np.int8)
    mask[28:44, 12:24] = WALKABLE
    mask[32:40, 20:36] = WALKABLE  # Raw floor joins the room, but clearance cuts it.
    mask[12:64, 28:88] = WALKABLE
    if wall:
        mask[:, 25:26] = BLOCKED
    navmap = NavigationMap.from_mask(mask)
    start, goal = [18, 34], [70, 34]
    assert navmap.is_walkable(start) and navmap.is_walkable([18, 38])
    assert not navmap.line_clear(start, goal)
    route = navmap.plan(start, goal)
    if wall:
        assert route == []
    else:
        _assert_route_clear(navmap, route)
        assert route[0] == start and route[-1] == goal
        assert navmap.is_walkable(route[1])
    assert np.array_equal(navmap.states, mask)


def test_real_map_two_cell_start_island_can_escape_clearance():
    # Unmodified crop [380:544, 670:846] from nav-near-0084/frame-0001.png:
    # the player arrow forms two clear cells beside the diagonal white wall.
    image = cv2.imread(str(Path(__file__).parent / "fixtures/navigation-map/clearance-start-island.png"))
    player, target = [93.75, 50.5], [119.9623968551887, 83.97801196185722]
    navmap = NavigationMap.from_screenshot(image, player=player)
    assert navmap.is_walkable(player) and navmap.is_walkable([94, 54])
    assert navmap.plan(player, target, _allow_escape=False) == []
    route = navmap.plan(player, target)
    _assert_route_clear(navmap, route)
    assert route[0] == player and route[-1] == target


def test_player_arrow_next_to_teleport_icon_does_not_lose_start_connectivity():
    # Live Golden Hour 1F crop: the teleport icon's hue 102..104 pixels bridge
    # into the arrow under a broader cyan mask, moving its component centroid.
    image = cv2.imread(str(Path(__file__).parent / "fixtures/navigation-map/golden-arrow-anchor.png"))
    player, goal = [63.5, 52.75], [305, 45]
    navmap = NavigationMap.from_screenshot(image, player=player)
    assert navmap.states[53, 64] == WALKABLE
    assert navmap.states[35, 35] == UNKNOWN  # Adjacent teleport icon stays unknown.
    assert navmap.states[40, 238] == BLOCKED  # Existing white wall is preserved.
    route = navmap.plan(player, goal)
    _assert_route_clear(navmap, route)
    assert route[0] == player and route[-1] == goal
    # Older caches may still have the arrow region marked unknown. A fresh
    # registered view must repair it through integrate, not just cold init.
    navmap.states[45:61, 54:71] = UNKNOWN
    navmap._grid_cache = navmap._distance_cache = None
    assert navmap.plan(player, goal) == []
    navmap.integrate(image, [[1, 0, 0], [0, 1, 0]], player=player)
    repaired = navmap.plan(player, goal)
    _assert_route_clear(navmap, repaired)
    assert repaired[0] == player and repaired[-1] == goal
    assert navmap.states[35, 35] == UNKNOWN
    assert navmap.states[40, 238] == BLOCKED


def test_failed_direction_is_soft_memory_across_runs_and_success_clears_it(tmp_path):
    navmap = NavigationMap.from_mask(np.ones((80, 100), np.int8), 2, 1)
    navmap.block_segment([38, 40], [70, 40])
    path = tmp_path / "memory.npz"
    navmap.save(path)
    loaded = NavigationMap.load(path)
    assert not loaded.failed_segments  # No permanent collision wall.
    assert loaded.failed_history
    route = loaded.plan([10, 40], [90, 40])
    _assert_route_clear(loaded, route)
    assert len(route) > 2
    assert any(abs(point[1] - 40) >= 6 for point in route)
    loaded.mark_traversed([30, 40], [60, 40])
    assert not loaded.failed_history
    assert loaded.plan([10, 40], [90, 40]) == [[10., 40.], [90., 40.]]


def test_small_colored_target_glyph_with_floor_surroundings_can_be_planned_to():
    image = np.full((100, 120, 3), 180, np.uint8)
    cv2.rectangle(image, (45, 40), (67, 64), [0, 180, 255], -1)
    cv2.rectangle(image, (49, 44), (63, 60), [20, 20, 20], -1)
    navmap = NavigationMap.from_screenshot(image, cell_size=2, clearance=2)
    target = [56, 52]
    assert not navmap.is_walkable(target)
    assert navmap.fill_target_marker(target)
    _assert_route_clear(navmap, navmap.plan([20, 52], target))


@pytest.mark.parametrize("wall", [False, True])
def test_real_task_search_overlay_preserves_floor_and_walls(wall):
    image = cv2.imread(str(Path(__file__).parent / "fixtures/navigation-map/task-search-yellow.png"))
    player, target = [115.75, 130.5], [434.8, 224.88]
    if wall:
        image[:, 300:305] = 231
    navmap = NavigationMap.from_screenshot(image, player=player)
    # Both floor and wall remain visible through the same yellow search disk.
    assert navmap.states[250, 500] == WALKABLE
    for x, y in [(407, 160), (420, 162), (462, 162), (480, 188), (395, 270), (415, 308)]:
        assert navmap.states[y, x] == BLOCKED
    assert not navmap.is_walkable(target)  # Opaque central star still needs filling.
    assert navmap.fill_target_marker(target)
    route = navmap.plan(player, target)
    if wall:
        assert route == []
    else:
        _assert_route_clear(navmap, route)
        assert route[0] == player and route[-1] == target


@pytest.mark.parametrize("kind", ["wall", "large_unknown"])
def test_target_without_small_color_glyph_and_floor_support_is_not_changed(kind):
    image = np.full((100, 120, 3), 180, np.uint8)
    if kind == "wall":
        image[:, 45:65] = 30
    else:
        image[10:90, 20:100] = [0, 180, 255]
    navmap = NavigationMap.from_screenshot(image)
    before = navmap.states.copy()
    assert not navmap.fill_target_marker([55, 52])
    assert np.array_equal(navmap.states, before)
    assert navmap.plan([10, 52], [55, 52]) == []


@pytest.mark.parametrize("background,color", [(180, [60, 180, 255]), (60, [20, 180, 255])])
def test_opaque_gold_region_is_not_treated_as_translucent_search_floor(background, color):
    image = np.full((100, 120, 3), background, np.uint8)
    image[10:90, 20:100] = color
    navmap = NavigationMap.from_screenshot(image, player=[10, 52])
    assert navmap.states[52, 55] != WALKABLE
    assert not navmap.fill_target_marker([55, 52])
    assert navmap.plan([10, 52], [55, 52]) == []


def test_real_map_stair_strokes_do_not_disconnect_floor_but_white_wall_still_blocks():
    image = cv2.imread(str(Path(__file__).parent / "fixtures/navigation-map/film-park.png"))
    player, target = [154.384, 131.287], [6, 110]
    navmap = NavigationMap.from_screenshot(image, player=player)
    # Real staircase strokes are gray 103~108 on gray-60 floor. The original
    # threshold left stripes of isolated cells, making this crossing impossible.
    _assert_route_clear(navmap, navmap.plan(player, target))
    image[:, 80:82] = 231
    separated = NavigationMap.from_screenshot(image, player=player)
    assert separated.plan(player, target) == []


def test_real_camera_fan_at_anchor_preserves_exit_and_bright_wall_boundary():
    image = cv2.imread(str(Path(__file__).parent / "fixtures/navigation-map/life-anchor-camera-fan.png"))
    player, target = [83.5, 52.5], [358.307, 183.787]
    navmap = NavigationMap.from_screenshot(image, player=player)
    assert navmap.states[72, 94] == WALKABLE  # Fan-covered floor is gray 108, red 86.
    _assert_route_clear(navmap, navmap.plan(player, target))
    # The lift symbol stays blocked; this only restores the approach floor.
    assert not navmap.is_walkable([388.307, 183.787])
    # New registered frames must also repair a cache captured before the fix.
    navmap.states[52:90, 88:118] = UNKNOWN
    navmap._grid_cache = navmap._distance_cache = None
    navmap.integrate(image, [[1, 0, 0], [0, 1, 0]], player=player)
    _assert_route_clear(navmap, navmap.plan(player, target))
    image[:, 230:233] = 231
    separated = NavigationMap.from_screenshot(image, player=player)
    assert separated.plan(player, target) == []
