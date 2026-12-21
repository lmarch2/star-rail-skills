"""Calibrated gold-balloon timing for the Life Sciences Institute target 4718."""

from pathlib import Path
import time

import cv2
import numpy as np


TEMPLATE = (Path(__file__).resolve().parents[1] / "assets" / "treasure_routes"
            / "life_sciences_institute" / "gold-balloon-4718.png")
ROI = (550, 300, 500, 400)  # Reference coordinates at 1920 x 1080.
CROP = (550 / 1920, 300 / 1080, 500 / 1920, 400 / 1080)


def match_gold(roi_rgb, template):
    """Return similarity and a center in reference coordinates from an RGB crop."""
    image = np.asarray(roi_rgb)
    if image.shape[:2] != (ROI[3], ROI[2]):
        image = cv2.resize(image, (ROI[2], ROI[3]))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    matches = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, point = cv2.minMaxLoc(matches)
    height, width = template.shape
    return float(score), (ROI[0] + point[0] + width / 2,
                          ROI[1] + point[1] + height / 2)


def run(auto, checkpoint, confirmed, timeout=60, max_attempts=3, template_path=None, evidence=None):
    """Fire at most three arrows; return True only when confirmed() succeeds.

    The caller must enter the calibrated minigame and supply its completion
    check. This reuses the recorded target's ROI, 640 px/s descent, y=560 firing
    point, and 2.5-second cooldown. It does not launch or claim a reward itself.
    Exhausted attempts keep checking completion until timeout, then return False.
    """
    if not 1 <= max_attempts <= 3 or timeout <= 0:
        raise ValueError("Balloon attempts must be 1–3 and timeout must be positive")
    template_path = Path(template_path) if template_path else TEMPLATE
    template = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise FileNotFoundError(template_path)

    evidence = evidence if evidence is not None else {}
    evidence.update(shots_sent=0, shots=[], condition_confirmed=False, status="running")
    started = time.perf_counter()

    def finish(success):
        evidence.update(condition_confirmed=success,
                        status="condition_confirmed" if success else "timed_out",
                        elapsed_seconds=round(time.perf_counter() - started, 3))
        return success

    expires = started + timeout
    ready_at = started + 1.05
    next_confirmation = started
    attempts = 0
    previous = None

    while time.perf_counter() < expires:
        checkpoint()
        now = time.perf_counter()
        if now >= expires:
            return finish(False)
        if now >= next_confirmation:
            if confirmed():
                return finish(True)
            next_confirmation = time.perf_counter() + .5
        now = time.perf_counter()
        if now >= expires:
            return finish(False)
        if now < ready_at or attempts >= max_attempts:
            previous = None
            time.sleep(min(.05, expires - now))
            continue

        before = time.perf_counter()
        auto.take_screenshot(crop=CROP)
        captured = time.perf_counter()
        score, center = match_gold(auto.screenshot, template)
        frame_at = (before + captured) / 2
        valid = score >= .70 and 430 <= center[1] <= 500
        descending = (valid and previous is not None
                      and 0 < frame_at - previous[0] <= .25
                      and center[1] > previous[1][1] + 1)
        previous = (frame_at, center) if valid else None
        if not descending:
            remaining = expires - time.perf_counter()
            if remaining > 0:
                time.sleep(min(.02, remaining))
            continue

        previous = None
        deadline = frame_at + (560 - center[1]) / 640
        while time.perf_counter() < min(deadline, expires):
            checkpoint()
            remaining = min(deadline, expires) - time.perf_counter()
            if remaining > 0:
                time.sleep(min(.02, remaining))
        checkpoint()
        now = time.perf_counter()
        # Recheck after pause hooks and slow screenshots; an old aim cannot fire.
        if now >= expires:
            return finish(False)
        if now > deadline + .04:
            continue
        # 后端在暂停卡点/鼠标准备之后、真正按下之前再次核对期限。
        shot = {"at_seconds": round(now - started, 4), "score": round(score, 4),
                "center": list(center), "deadline_lag_ms": round((now - deadline) * 1000, 1),
                "input_status": "unknown"}
        evidence["shots"].append(shot)
        try:
            accepted = auto.press_mouse(.02, button="right", deadline=deadline + .04)
        except BaseException:
            evidence["status"] = "input_outcome_unknown"
            raise
        if accepted is False:
            shot["input_status"] = "rejected"
            evidence["status"] = "input_rejected"
            raise RuntimeError("Gold-balloon right-click was rejected")
        shot["input_status"] = "sent"
        attempts += 1
        evidence["shots_sent"] = attempts
        ready_at = time.perf_counter() + 2.5
        next_confirmation = 0

    return finish(False)
