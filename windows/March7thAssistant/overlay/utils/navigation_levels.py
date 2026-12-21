"""楼层标识与到达门禁；地图显示层不能替代角色实际所在层。"""
import re
import unicodedata


def normalize_floor(value):
    """把可识别楼层统一为 1F/B1F；未知观测保留 None。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    elif isinstance(value, str):
        text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", value)).upper()
        basement = re.fullmatch(r"(?:B(\d+)(?:F|层)?|地下(\d+)层)", text)
        ordinary = re.fullmatch(r"(?:(-?\d+)(?:F|层)?|F(-?\d+))", text)
        if basement:
            number = -int(next(group for group in basement.groups() if group is not None))
        elif ordinary:
            number = int(next(group for group in ordinary.groups() if group is not None))
        else:
            return None
    else:
        return None
    return f"B{-number}F" if number < 0 else f"{number}F"


def level_navigation_status(state, target_floor):
    """None 表示可在目标层内导航；其余状态不得当作二维到达。"""
    if target_floor is None:
        return None
    target = normalize_floor(target_floor)
    player = normalize_floor(state.get("player_floor"))
    displayed = normalize_floor(state.get("display_floor"))
    if target is None or player is None:
        return "floor_unconfirmed"
    if player != target:
        return "needs_level_connection"
    if displayed is None:
        return "floor_unconfirmed"
    if displayed != target:
        return "display_floor_mismatch"
    return None
