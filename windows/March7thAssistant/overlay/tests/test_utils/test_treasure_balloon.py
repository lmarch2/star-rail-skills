from itertools import cycle
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from utils import treasure_balloon as balloon


class Clock:
    now = 0.0

    def sleep(self, seconds):
        self.now += seconds


class Auto:
    def __init__(self, clock, detections, capture_times=None):
        self.clock = clock
        self.detections = iter(detections)
        self.capture_times = iter(capture_times or [])
        self.captures = 0
        self.shots = []

    def take_screenshot(self, crop):
        assert crop == balloon.CROP
        self.clock.sleep(next(self.capture_times, .0333))
        self.screenshot = next(self.detections, (.2, (850, 450)))
        self.captures += 1

    def press_mouse(self, wait_time, button="left", deadline=None):
        if deadline is not None and self.clock.now > deadline:
            return False
        self.shots.append((self.clock.now, button))
        self.clock.sleep(wait_time)
        return True


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(balloon, "time", SimpleNamespace(
        perf_counter=lambda: clock.now, sleep=clock.sleep))
    return clock


@pytest.fixture
def matched_frames(monkeypatch):
    monkeypatch.setattr(balloon, "match_gold", lambda frame, template: frame)


def test_stored_template_matches_at_native_and_half_resolution():
    template = cv2.imread(str(balloon.TEMPLATE), cv2.IMREAD_GRAYSCALE)
    assert template is not None
    height, width = template.shape
    roi = np.zeros((400, 500, 3), np.uint8)
    roi[90:90 + height, 210:210 + width] = template[:, :, None]
    expected = (550 + 210 + width / 2, 300 + 90 + height / 2)
    for image in (roi, cv2.resize(roi, (250, 200))):
        score, center = balloon.match_gold(image, template)
        assert score > .70
        assert np.allclose(center, expected, atol=1)


def test_recorded_descent_fires_once_then_waits_for_confirmation(clock, matched_frames):
    # Saved target-4718 detections at video frames 402 and 403.
    auto = Auto(clock, [(.741, (859, 430)), (.734, (849, 456))])
    confirmed = lambda: bool(auto.shots) and clock.now >= auto.shots[0][0] + .25
    assert balloon.run(auto, lambda: None, confirmed, timeout=3, max_attempts=1)
    assert len(auto.shots) == 1
    assert auto.shots[0][1] == "right"
    second_frame_at = 1.05 + .0333 + .02 + .0333 / 2
    assert auto.shots[0][0] == pytest.approx(second_frame_at + (560 - 456) / 640)


@pytest.mark.parametrize("detections", [
    [(.747, (830, 498)), (.749, (842, 473)), (.734, (849, 456)), (.741, (859, 430))],
    [(.741, (859, 430)), (.69, (849, 456)), (.734, (842, 473))],
])
def test_rising_or_nonconsecutive_matches_do_not_fire(clock, matched_frames, detections):
    auto = Auto(clock, detections)
    assert not balloon.run(auto, lambda: None, lambda: False, timeout=2)
    assert auto.shots == []


def test_cooldown_and_attempt_limit_do_not_claim_success(clock, matched_frames):
    auto = Auto(clock, cycle([(.741, (859, 430)), (.734, (849, 456))]))
    evidence = {}
    assert not balloon.run(auto, lambda: None, lambda: False, timeout=10, evidence=evidence)
    assert len(auto.shots) == 3
    assert evidence["shots_sent"] == 3
    assert [shot["input_status"] for shot in evidence["shots"]] == ["sent"] * 3
    assert not evidence["condition_confirmed"]
    assert evidence["status"] == "timed_out"
    assert all(second[0] - first[0] >= 2.5
               for first, second in zip(auto.shots, auto.shots[1:]))
    assert clock.now == pytest.approx(10)


def test_no_target_times_out_without_input(clock, matched_frames):
    auto = Auto(clock, [])
    assert not balloon.run(auto, lambda: None, lambda: False, timeout=2)
    assert auto.shots == []
    assert clock.now == pytest.approx(2, abs=.04)


def test_already_confirmed_does_not_capture_or_fire(clock, matched_frames):
    auto = Auto(clock, [])
    evidence = {}
    assert balloon.run(auto, lambda: None, lambda: True, evidence=evidence)
    assert auto.captures == 0
    assert auto.shots == []
    assert evidence["condition_confirmed"]
    assert evidence["shots_sent"] == 0


def test_pause_past_firing_deadline_discards_old_aim(clock, matched_frames):
    auto = Auto(clock, [(.741, (859, 430)), (.734, (849, 456))])
    paused = False

    def checkpoint():
        nonlocal paused
        if auto.captures == 2 and not paused:
            paused = True
            clock.sleep(.5)

    assert not balloon.run(auto, checkpoint, lambda: False, timeout=3)
    assert paused
    assert auto.shots == []


def test_slow_capture_past_firing_deadline_does_not_fire(clock, matched_frames):
    auto = Auto(clock, [(.749, (842, 473)), (.747, (830, 498))], [.0333, .4])
    assert not balloon.run(auto, lambda: None, lambda: False, timeout=3)
    assert auto.shots == []


def test_input_pause_cannot_send_an_expired_shot(clock, matched_frames):
    auto = Auto(clock, [(.741, (859, 430)), (.734, (849, 456))])
    send = auto.press_mouse

    def paused_input(*args, **kwargs):
        clock.sleep(.5)
        return send(*args, **kwargs)

    auto.press_mouse = paused_input
    evidence = {}
    with pytest.raises(RuntimeError, match="rejected"):
        balloon.run(auto, lambda: None, lambda: False, timeout=3, evidence=evidence)
    assert auto.shots == []
    assert evidence["shots_sent"] == 0
    assert evidence["shots"][0]["input_status"] == "rejected"


def test_stop_exception_propagates_before_input(clock, matched_frames):
    auto = Auto(clock, [])

    def checkpoint():
        raise InterruptedError("stopped")

    with pytest.raises(InterruptedError, match="stopped"):
        balloon.run(auto, checkpoint, lambda: False)
    assert auto.shots == []
