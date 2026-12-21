"""Monitor the execution log of one Lumine 2 run."""
import argparse
import base64
from collections import deque
import json
import os
import tempfile
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent
LAST_FRAME = ROOT / "_watchdog_last_frame.jpg"


class Detector:
    def __init__(self, options):
        self.options = options
        self.steps = self.stale_streak = 0
        self.seen_normal = False
        self.transition_frames = 0
        self.motion = deque(maxlen=options.idle_limit)
        self.previous = self.jpeg = None

    def observe(self, row):
        self.steps += 1
        current = None
        if row["processed_frame"]:
            self.jpeg = base64.b64decode(row["processed_frame"])
            gray = cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            current = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        if self.options.detect_transition and current is not None:
            mean, std = current.mean(), current.std()
            normal = 18 <= mean <= 235 and std >= 12
            if self.transition_frames >= 2 and normal:
                return "scene_transition"
            if self.seen_normal and (mean < 14 or mean > 242 or std < 6):
                self.transition_frames += 1
            elif normal:
                self.seen_normal = True
                self.transition_frames = 0
            elif self.transition_frames < 2:
                self.transition_frames = 0
        elif current is None and self.transition_frames < 2:
            self.transition_frames = 0
        stale = (current is not None and self.previous is not None
                 and cv2.absdiff(current, self.previous).mean() < 2.5)
        self.previous = current
        if self.steps <= self.options.grace_steps:
            return
        self.stale_streak = self.stale_streak + 1 if stale else 0
        actions = row["action_string"]
        if any(keys or wheel for (_, _, wheel), keys in actions):
            self.motion.clear()
        else:
            self.motion.append(sum(abs(x) + abs(y) for (x, y, _), _keys in actions))
            while sum(self.motion) > 4:
                self.motion.popleft()
        if len(self.motion) >= self.options.idle_limit:
            return "idle_streak"
        if self.stale_streak >= self.options.stale_limit:
            return "stale_frame"


def monitor(process, path, offset, detector, interval):
    while True:
        finished = process.poll() is not None
        if path.exists():
            with path.open("rb") as stream:
                stream.seek(offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    offset = stream.tell()
                    reason = detector.observe(json.loads(line))
                    if reason:
                        return reason
        if finished:
            return "completed" if process.returncode == 0 else "error"
        time.sleep(interval)


def stop(process):
    # Windows venv launchers can delegate execution to a second interpreter.
    children = psutil.Process(process.pid).children(recursive=True) if process.poll() is None else []
    for child in reversed(children):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    process.terminate()
    _, alive = psutil.wait_procs(children, timeout=3)
    for child in alive:
        child.kill()
        child.wait()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def release_inputs():
    from lumine2_client.env.windows_input import set_key, set_mouse_button
    results = [set_key(key, False) for key in ("w", "a", "s", "d", "shift", "f")]
    if not set_mouse_button("left", False) or not all(results):
        raise RuntimeError("Windows rejected a key or mouse release")


def main(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--detect-transition", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--idle-limit", type=int, default=8)
    parser.add_argument("--stale-limit", type=int, default=12)
    parser.add_argument("--grace-steps", type=int, default=4)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--instruction-b64")
    inputs.add_argument("--instruction-file", type=Path)
    parser.add_argument("--log-path", type=Path)
    parser.add_argument("--transition-settle-sec", type=float, default=0.8)
    split = argv.index("--") if "--" in argv else len(argv)
    options, forwarded = parser.parse_known_args(argv[:split])
    forwarded.extend(argv[split + 1:])
    if min(options.idle_limit, options.stale_limit) < 1 or options.grace_steps < 0 or options.poll_interval <= 0:
        parser.exit(1, "Invalid watchdog limits\n")

    paths = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    paths.add_argument("--execution-data-path", type=Path)
    try:
        if options.instruction_b64 is not None:
            forwarded.extend(["--instruction", base64.b64decode(options.instruction_b64, validate=True).decode("utf-8")])
        if options.instruction_file is not None:
            forwarded.extend(["--instruction", options.instruction_file.read_text(encoding="utf-8-sig").rstrip("\r\n")])
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Invalid instruction: {exc}\n")
    paths.add_argument("--instruction")
    args = paths.parse_known_args(forwarded)[0]
    instruction = args.instruction
    if instruction and any(marker in instruction for marker in ("\ufffd", "ɫ")):
        parser.exit(1, "Corrupt instruction\n")
    path = args.execution_data_path
    if path is None:
        path = Path("execution_data") / f"watchdog_{uuid4().hex}.jsonl"
        forwarded.extend(["--execution-data-path", str(path)])
    path = ROOT / path
    detector = Detector(options)
    started = time.monotonic()
    process = saved = None
    reason = "error"
    log = options.log_path.open("w+", encoding="utf-8") if options.log_path else tempfile.TemporaryFile(mode="w+", encoding="utf-8")
    try:
        for attempt in range(2):
            log_offset = log.tell()
            offset = path.stat().st_size if path.exists() else 0
            process = subprocess.Popen([ROOT / ".venv/Scripts/python.exe", "-u", "run.py", *forwarded],
                                       cwd=ROOT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                                       env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"),
                                       stdout=log, stderr=subprocess.STDOUT)
            try:
                reason = monitor(process, path, offset, detector, options.poll_interval)
                if reason == "scene_transition":
                    time.sleep(options.transition_settle_sec)
            finally:
                if process.poll() is None:
                    if reason == "scene_transition" and process.poll() is None:
                        try:
                            process.send_signal(signal.CTRL_BREAK_EVENT)
                            process.wait(timeout=3)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
                    if process.poll() is None:
                        stop(process)
            log.seek(log_offset)
            handshake = False
            for line in log:
                if not options.log_path:
                    print(line, end="", flush=True)
                if any(term in line.lower() for term in ("handshake", "connectionrefusederror", "connectionreseterror")):
                    handshake = True
            if attempt or reason != "error" or detector.steps or not handshake:
                break
            time.sleep(1.5)
    except (Exception, KeyboardInterrupt) as exc:
        reason = "error"
        print(str(exc), file=log or sys.stderr)
    finally:
        try:
            release_inputs()
        except Exception as exc:
            reason = "error"
            print(str(exc), file=log or sys.stderr)
        if detector.jpeg is not None:
            LAST_FRAME.write_bytes(detector.jpeg)
            saved = str(LAST_FRAME)
    result = json.dumps(dict(reason=reason, instruction=instruction, steps=detector.steps,
          idle_streak=len(detector.motion), stale_streak=detector.stale_streak,
          jsonl_path=str(path), last_frame=saved, elapsed_sec=round(time.monotonic() - started, 3)),
          ensure_ascii=True)
    if log:
        print("WATCHDOG_RESULT", result, file=log)
        log.close()
    print("WATCHDOG_RESULT", result, flush=True)
    return {"completed": 0, "error": 1, "scene_transition": 3}.get(reason, 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
