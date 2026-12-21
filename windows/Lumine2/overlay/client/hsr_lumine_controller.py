"""Persistent Star Rail exploration controller."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import time

import cv2

from lumine2_client.cli import build_system_prompt, list_games, load_prompt
from lumine2_client.config import apply_config
from lumine2_client.env.stop_hotkey import StopController
from lumine2_client.hsr_visual_prompt import auto_battle_is_off, classify, has_prompt, save_frame, visual_prompt
from lumine2_client.model.action_protocol import parse_output
from lumine2_client.model.client import make_model_client
from lumine2_client.model.inference import ThinkingCadence, process_frame


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instruction")
    p.add_argument("--config", type=Path)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-seconds", type=float, default=0)
    p.add_argument("--think-every", type=int)
    p.add_argument("--think-on-stuck", type=int)
    p.add_argument("--idle-kick-steps", type=int, default=3, help="Kick after this many empty batches (0 disables)")
    for flag in ("hybrid-thinking", "reset-on-start"):
        p.add_argument("--"+flag, action=argparse.BooleanOptionalAction)
    p.add_argument("--hold-movement-keys", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--auto-battle", action="store_true")
    p.add_argument("--auto-interact", action="store_true")
    ui = p.add_mutually_exclusive_group()
    ui.add_argument("--daemon", action="store_true")
    ui.add_argument("--exit-on-ui", dest="daemon", action="store_false")
    p.set_defaults(daemon=False, game="star_rail_events_cn", process_name=None)
    p.add_argument("--vp-mode", choices=("auto","enemy","portal","interact","off"), default="auto")
    p.add_argument("--vp-debug-dir", type=Path)
    p.add_argument("--vp-debug-every", type=int, default=0)
    args = p.parse_args(argv)
    apply_config(args, list_games())
    if args.think_every < 1 or args.think_on_stuck < 1 or min(args.max_steps,args.max_seconds,args.vp_debug_every,args.idle_kick_steps)<0:
        p.error("Cadence intervals must be positive and episode limits nonnegative")
    return args


def episode(game, client, stop, args, prompt):
    start = time.monotonic()
    stats = dict(steps=0, reasoning_turns=0, action_only_turns=0, combat_pauses=0,
                 auto_interacts=0, vp_hits=0, idle_kicks=0, accidental_menu_keys=0,
                 last_frame=None, vp_debug_frame=None)
    non_empty_batches = empty_streak = 0
    force_reasoning = False
    frame = None
    cadence = ThinkingCadence(args.think_every,args.think_on_stuck)
    paused = None
    combat_since = None
    missed = 0
    interacted = False
    reason = "max_steps"
    stats["vp_skipped_low_conf"] = 0
    http = {"action_only": 0., "reasoning": 0.}
    overlap = 0.
    ui_polls = explore_polls = 0
    pending = None
    holding = False
    action_interval = (0., 0.)
    worker = ThreadPoolExecutor(1, thread_name_prefix="hsr-inference")
    quality = int(os.getenv("LUMINE_JPEG_QUALITY", "70"))

    def observe():
        return cv2.resize(game.observe()[0], (1280, 720))

    def infer(image, index, force_reasoning=False):
        action_only = cadence.action_only(image) if args.hybrid_thinking else None
        if force_reasoning:
            action_only = False
        annotated, meta = visual_prompt(image, args.vp_mode)
        if meta["target"] is not None:
            stats["vp_hits"] += 1
        elif args.vp_mode != "off" and not meta["has_interact_prompt"]:
            stats["vp_skipped_low_conf"] += 1
        if args.vp_debug_every and (index+1) % args.vp_debug_every == 0:
            directory = args.vp_debug_dir or Path("execution_data/hsr_vp")
            stats["vp_debug_frame"] = save_frame(directory/f"vp_{index+1:06}.jpg", annotated)
        encoded = process_frame(annotated, quality=quality)
        messages = [dict(role="system",content=prompt),dict(role="user",content=[
            dict(type="image_url",image_url="data:image/jpeg;base64,"+encoded)])]
        begin = time.monotonic()
        reply = stop.call(client.complete, messages, observation_index=index, action_only=action_only)
        end = time.monotonic()
        instant = not client.server_reasoning or (action_only and client.server_hybrid_action_only)
        kind = "action_only" if instant else "reasoning"
        http[kind] += end-begin
        stats[kind+"_turns"] += 1
        return parse_output(reply)[1], meta, begin, end

    try:
        if args.reset_on_start:
            stop.call(client.reset)
        frame = observe()
        while not args.max_steps or stats["steps"] < args.max_steps:
            if args.max_seconds and time.monotonic()-start >= args.max_seconds:
                reason = "max_seconds"
                break
            raw = classify(frame, uncertain=paused == "COMBAT")
            ui_polls = ui_polls+1 if raw == "UI_2D" else 0
            explore_polls = explore_polls+1 if raw == "EXPLORE_3D" else 0
            state = raw
            if paused == "COMBAT" and explore_polls < 3 and ui_polls < 2:
                state = "COMBAT"
            if state != "EXPLORE_3D":
                game._execute_no_op_action()
                holding = False
                empty_streak = 0
                force_reasoning = False
                if pending is not None and pending.cancel():
                    pending = None
                if state == "COMBAT":
                    if paused != state:
                        stats["combat_pauses"] += 1
                        combat_since = time.monotonic()
                    if (raw == "COMBAT" and args.auto_battle and combat_since is not None
                            and time.monotonic()-combat_since >= 1 and auto_battle_is_off(frame)):
                        game.step([((0,0,0),["v"])])
                        combat_since = None
                elif ui_polls >= 2 and not args.daemon:
                    reason = "ui_2d"
                    break
                paused = state
                stop.wait(.8)
                frame = observe()
                continue
            if paused:
                if pending is not None:
                    pending.result()
                    pending = None
                stop.call(client.reset)
                paused = None
                cadence = ThinkingCadence(args.think_every,args.think_on_stuck)
                missed = 0
                interacted = False
            if pending is None:
                pending = worker.submit(infer, frame, stats["steps"], force_reasoning)
                force_reasoning = False
            unsafe = False
            while holding and not pending.done():
                stop.wait(.033)
                frame = observe()
                if classify(frame) != "EXPLORE_3D":
                    game._execute_no_op_action()
                    holding = False
                    unsafe = True
                    break
            if unsafe:
                continue
            actions, meta, begin, end = pending.result()
            pending = None
            overlap += max(0., min(end,action_interval[1])-max(begin,action_interval[0]))
            frame = observe()
            if classify(frame) != "EXPLORE_3D":
                empty_streak = 0
                continue
            if args.max_seconds and time.monotonic()-start >= args.max_seconds:
                reason = "max_seconds"
                break
            non_empty = any(any(mouse) or keys for mouse, keys in actions)
            non_empty_batches += non_empty
            empty_streak = 0 if non_empty else empty_streak + 1
            pressed = any("f" in [k.lower() for k in keys] for _,keys in actions)
            present = meta["has_interact_prompt"]
            if not present:
                interacted = False
            missed = missed+1 if present and not pressed else 0
            if args.auto_interact and missed >= 2 and not interacted and has_prompt(frame):
                actions = [((0,0,0),["f"])]
                stats["auto_interacts"] += 1
                interacted = True
                empty_streak = 0
            else:
                interacted |= pressed and present
            if args.idle_kick_steps and empty_streak >= args.idle_kick_steps:
                # Five 30 Hz input slices give a brief W hold and 30 px of yaw.
                game._execute_no_op_action()
                target = meta["target"]
                yaw = 6 if target is None else max(-6, min(6, round((target[0]-640)/16)))
                actions = [((yaw, 0, 0), ["w"])] * 5
                empty_streak = 0
                force_reasoning = True
                stats["idle_kicks"] += 1
            stats["steps"] += 1
            # Reason on a fresh frame after the kick has moved the camera.
            if not force_reasoning and (not args.max_steps or stats["steps"] < args.max_steps):
                pending = worker.submit(infer, frame, stats["steps"])

            def guarded_slices():
                nonlocal frame
                for index, action in enumerate(actions):
                    if index:
                        frame = observe()
                        if classify(frame) != "EXPLORE_3D":
                            return
                    stats["accidental_menu_keys"] += sum(key in {"esc", "m", "tab", "enter", "j", "i", "c", "b", "f1", "f2", "f3", "f4"} for key in action[1])
                    yield action

            begin_action = time.monotonic()
            holding = False
            def retain_movement():
                nonlocal holding
                if len(actions) != 6 or classify(frame) != "EXPLORE_3D":
                    return False
                game._release_keys(game.active_keys - {"w", "a", "s", "d", "shift"})
                holding = bool(game.active_keys)
                return holding

            if args.hold_movement_keys and pending is not None:
                game.step(guarded_slices(), keep_inputs=retain_movement)
            else:
                game.step(guarded_slices())
            action_interval = (begin_action,time.monotonic())
            # Preserve the first unsafe frame for the state machine.
            if classify(frame) == "EXPLORE_3D":
                frame = observe()
    except KeyboardInterrupt:
        game._execute_no_op_action()
        reason = "stopped"
    finally:
        game._execute_no_op_action()
        worker.shutdown(wait=True, cancel_futures=True)
    elapsed = time.monotonic()-start
    if frame is not None:
        stats["last_frame"] = save_frame(Path("execution_data")/"hsr_last.jpg", frame)
    turns = sum(stats[k+"_turns"] for k in http)
    for kind in http:
        stats["avg_"+kind+"_ms"] = round(1000*http[kind]/max(1,stats[kind+"_turns"]),2)
    steps = stats["steps"]
    return dict(stats, elapsed_sec=round(elapsed,3), effective_hz=round(steps/elapsed,3),
                non_empty_action_ratio=round(non_empty_batches/max(1,steps),3),
                avg_step_ms=round(1000*elapsed/steps,2) if steps else 0.,
                avg_http_ms=round(1000*sum(http.values())/max(1,turns),2),
                pipeline_overlap_saved_ms=round(1000*overlap/max(1,steps),2), reason=reason)


def main(argv=None):
    args = options(argv)
    cv2.setNumThreads(1)
    from lumine2_client.env.game_env import GeneralGameEnv
    with redirect_stdout(sys.stderr), StopController() as stop, make_model_client() as client:
        health = stop.call(client.check_server_config, log_path="execution_data/hsr")
        prompt = build_system_prompt(load_prompt(args.game,client.mode),args.instruction,
                                     health.get("reasoning_history_rounds"))
        game = GeneralGameEnv(process_name=args.process_name,stop_event=stop.event)
        try:
            game.reset()
            result = episode(game,client,stop,args,prompt)
        finally:
            game.close()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
