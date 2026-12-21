"""楼层显示与实际层独立识别；不发送游戏输入。"""
import cv2
import numpy as np
import pytest

from utils.navigation_levels import level_navigation_status, normalize_floor
from utils.navigation_tracking import floor_label_position, read_level_state, read_map_scope


def floor_panel(display="2F", players=("1F",), *, scale=1., automation=False):
    image = np.full((1080, 1920, 3), 200, np.uint8)
    cv2.rectangle(image, (35, 730), (95, 1007), (110,) * 3, -1)
    rows = {"2F": 780, "1F": 860, "B1F": 940}
    names = {"2F": "2层", "1F": "1层", "B1F": "地下1层"}
    if display is not None:
        y = rows[display]
        cv2.rectangle(image, (40, y - 40), (90, y + 39), (240,) * 3, -1)
    for floor in players:
        y = rows[floor] - 28
        cv2.fillPoly(image, [np.int32([[58, y - 6], [72, y - 6], [65, y + 8]])], (255, 220, 0))
    lines = []
    for floor, y in rows.items():
        box = (np.array([[45, y - 12], [85, y - 12], [85, y + 12], [45, y + 12]]) * scale).tolist()
        lines.append((box, (names[floor], .99)) if automation else {"box": box, "txt": names[floor], "score": .99})
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST), lines


@pytest.mark.parametrize("value,expected", [
    ("1层", "1F"), (" F2 ", "2F"), ("3f", "3F"), (2, "2F"),
    ("B1", "B1F"), ("b1f", "B1F"), ("B2层", "B2F"),
    ("地下1层", "B1F"), ("-1层", "B1F"), (-2, "B2F"),
    (None, None), ("夹层", None), ("", None), (True, None),
])
def test_floor_ids_are_canonical_without_inventing_unknown_observations(value, expected):
    assert normalize_floor(value) == expected


@pytest.mark.parametrize("scale", [.5, 1., 1.5])
@pytest.mark.parametrize("automation", [False, True])
def test_floor_reading_is_independent_of_planet_region_and_supports_scaled_ocr_formats(scale, automation):
    image, lines = floor_panel(scale=scale, automation=automation)
    assert read_level_state(image, lines) == {"display_floor": "2F", "player_floor": "1F"}
    assert read_map_scope(image, lines) is None


def test_changing_map_page_does_not_change_the_observed_player_floor():
    first, first_lines = floor_panel(display="2F")
    second, second_lines = floor_panel(display="B1F")
    assert read_level_state(first, first_lines) == {"display_floor": "2F", "player_floor": "1F"}
    assert read_level_state(second, second_lines) == {"display_floor": "B1F", "player_floor": "1F"}


@pytest.mark.parametrize("scale", [.5, 1., 1.5])
def test_floor_label_position_uses_the_unique_ocr_label_in_screen_pixels(scale):
    image, lines = floor_panel(scale=scale)
    assert floor_label_position(image, lines, "1F") == (round(65 * scale), round(860 * scale))


def test_floor_label_position_rejects_unknown_or_ambiguous_labels():
    image, lines = floor_panel()
    assert floor_label_position(image, lines, "2F") == (65, 780)
    lines.append(dict(lines[1]))
    assert floor_label_position(image, lines, "1F") is None
    assert floor_label_position(image, lines, "夹层") is None


def test_missing_actual_layer_marker_cannot_use_selected_page_or_map_player_arrow():
    image, lines = floor_panel(players=())
    cv2.fillPoly(image, [np.int32([[760, 520], [750, 543], [760, 538], [770, 543]])], (255, 220, 0))
    state = read_level_state(image, lines)
    assert state == {"display_floor": "2F", "player_floor": None}
    assert level_navigation_status(state, "2层") == "floor_unconfirmed"


def test_two_actual_layer_markers_are_ambiguous_instead_of_using_selected_page():
    image, lines = floor_panel(players=("1F", "B1F"))
    assert read_level_state(image, lines) == {"display_floor": "2F", "player_floor": None}


def test_missing_player_floor_label_does_not_attach_marker_to_next_floor():
    image, lines = floor_panel()
    lines = [line for line in lines if line["txt"] != "1层"]
    assert read_level_state(image, lines) == {"display_floor": "2F", "player_floor": None}


def test_player_floor_is_read_even_when_display_selection_is_missing():
    image, lines = floor_panel(display=None)
    assert read_level_state(image, lines) == {"display_floor": None, "player_floor": "1F"}


def test_low_confidence_player_floor_text_is_not_used_as_an_observed_floor():
    image, lines = floor_panel()
    for line in lines:
        if line["txt"] == "1层":
            line["score"] = .7
    assert read_level_state(image, lines) == {"display_floor": "2F", "player_floor": None}


def test_existing_scope_still_returns_display_floor_in_original_shape():
    image, lines = floor_panel()
    cv2.rectangle(image, (1421, 513), (1885, 612), (40,) * 3, -1)
    for text, (x, y, w, h) in (("测试行星", (102, 68, 200, 28)), ("测试区域", (1482, 545, 200, 34))):
        lines.append({"txt": text, "score": .99,
                      "box": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]})
    assert read_map_scope(image, lines) == {"planet": "测试行星", "region": "测试区域", "floor": "2层"}
    assert read_level_state(image, lines) == {"display_floor": "2F", "player_floor": "1F"}


@pytest.mark.parametrize("state,target,expected", [
    ({"display_floor": "2F", "player_floor": "1F"}, "2层", "needs_level_connection"),
    ({"display_floor": "1F", "player_floor": "2F"}, "2层", "display_floor_mismatch"),
    ({"display_floor": "2F", "player_floor": None}, "2层", "floor_unconfirmed"),
    ({"display_floor": None, "player_floor": "2F"}, "2层", "floor_unconfirmed"),
    ({"display_floor": "地下1层", "player_floor": "-1层"}, "B1", None),
    ({"display_floor": "2F", "player_floor": "2层"}, "2F", None),
    ({"display_floor": None, "player_floor": None}, None, None),
])
def test_target_layer_gate_is_independent_of_planar_distance(state, target, expected):
    # 即使二维控制器认为当前位置等于目标，错误楼层仍须层间连接，不能判到达。
    assert level_navigation_status(state, target) == expected
