import json
from pathlib import Path
import time
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from lumine2_client.hsr_visual_prompt import classify, visual_prompt
from lumine2_client.model.client import ModelClient
from lumine2_client.model.inference import ThinkingCadence


def blank():
    return np.zeros((720, 1280, 3), np.uint8)


def test_screen_states():
    f = blank()
    cv2.rectangle(f,(300,210),(990,490),(220,220,220),3)
    assert classify(f) == "UI_2D"
    cv2.circle(f,(104,104),72,(240,240,240),3)
    assert classify(f) == "EXPLORE_3D"
    f = blank()
    for x,y,r in [(1100,620,38),(1180,620,38),(1100,52,15),(1190,52,15),
                  (52,84,15),(52,155,15),(52,219,15),(52,280,15)]:
        cv2.circle(f,(x,y),r,(250,250,250),4)
    assert classify(f) == "COMBAT"


def test_waypoint_and_prompt():
    f = blank()
    cv2.circle(f,(104,104),72,(240,240,240),3)
    cv2.circle(f,(140,104),4,(0,0,255),-1)
    annotated, meta = visual_prompt(f)
    assert meta["source"] == "minimap" and abs(meta["bearing_deg"]-90)<3
    assert annotated[:,1170:].any() and not f[:,1170:].any()


def test_cadence():
    cadence = ThinkingCadence(4,2)
    f = blank()
    assert [cadence.action_only(item) for item in (f,f,f,255-f,f)] == [False, True, False, False, True]


@pytest.mark.parametrize("hybrid,override,forced", [(True,True,True),(True,False,False),(False,True,False)])
def test_hybrid_payload(hybrid, override, forced):
    with ModelClient("http://unused","Lumine2") as client:
        client.server_reasoning = True
        client.server_hybrid_action_only = hybrid
        body = {"choices":[{"message":{"content":"action"}}]}
        if not forced:
            body["reasoning_context"] = {"history":[]}
        client._request = Mock(return_value=Mock(content=json.dumps(body).encode(),headers={}))
        client.complete([{"role":"user","content":"image"}],action_only=override)
        payload = json.loads(client._request.call_args.kwargs["data"])
        assert ("action_only" in payload) == forced
        assert ("include_reasoning_context" in payload) != forced


def test_episode_crosses_combat_then_exits_on_menu(tmp_path, monkeypatch):
    from hsr_lumine_controller import episode, options
    monkeypatch.chdir(tmp_path)
    f = blank()
    game, client, stop = Mock(), Mock(), Mock()
    game.observe.return_value = (f, {})
    frames = iter([1,1,2,0,2,2,2,2,3,3])
    game.observe.side_effect = lambda: (f + next(frames), {})
    monkeypatch.setattr("hsr_lumine_controller.classify", lambda frame, **kw:
                        ["UNKNOWN","COMBAT","EXPLORE_3D","UI_2D"][frame[0,0,0]])
    client.server_reasoning = client.server_hybrid_action_only = True
    client.complete.return_value = "<|action_start|>0 0 0<|action_sep|> W<|action_end|>"
    stop.call.side_effect = lambda call, *args, **kwargs: call(*args, **kwargs)
    result = episode(game, client, stop, options(["--exit-on-ui"]), "explore")
    assert result["reason"] == "ui_2d"
    assert result["steps"] == result["combat_pauses"] == 1
    assert client.reset.call_count == 2
    assert stop.wait.call_count == 7
    game.step.assert_called_once()

DATA = Path(__file__).resolve().parents[1] / "execution_data"


def test_saved_visual_replay():
    paths = sorted(p for p in DATA.rglob("*")
                   if p.suffix.lower() in (".jpg", ".png"))
    if not paths:
        pytest.skip("Local HSR capture corpus unavailable")
    timings = []
    hits = []
    prompts = 0
    for path in paths:
        frame = cv2.resize(cv2.imread(str(path)), (1280,720))
        start = time.perf_counter()
        out, meta = visual_prompt(frame)
        timings.append((time.perf_counter()-start)*1000)
        prompts += meta["has_interact_prompt"]
        sequence = path.parent.name
        named_portals = {"v2_live_start","bench_room4","bench_room4_clear",
                         "bench_exit","bench_portal","bench_portal_f","bench_door_current",
                         "bench_door_full","bench_door_key","bench_near","bench_prompt",
                         "bench_f","bench_key","bench_live","bench_next_menu"}
        portal_expected = (sequence in {"door", "door_retest", "door_final"}
                           or (sequence == "wealth" and path.stem != "vp_000035")
                           or path.stem in named_portals)
        assert bool(meta.get("portal_center")) == portal_expected, path
        if portal_expected and not meta["has_interact_prompt"]:
            assert meta["source"] == "portal" and meta["confidence"] >= .9, path
            hits.append(path)
        else:
            assert out is frame and meta["target"] is None, path
        if path.stem == "bench_room4_clear":
            x, y = meta["target"]
            assert 485 < x < 550 and 230 < y < 280
        if path.stem == "bench_door_full":
            assert meta["has_interact_prompt"]
    print(f"Replay: {len(paths)} frames, hits={hits}, prompts={prompts}, "
          f"mean={np.mean(timings):.2f} ms, p95={np.percentile(timings,95):.2f} ms, max={max(timings):.2f} ms")


def test_saved_combat_sequence(tmp_path,monkeypatch):
    from hsr_lumine_controller import episode, options
    from lumine2_client.hsr_visual_prompt import auto_battle_is_off
    if not (DATA/"bench4_now.png").exists():
        pytest.skip("Local combat captures unavailable")
    paths = [DATA/"bench4_now.png"] + [DATA/f"bench4_on{i}.jpg" for i in range(20)]
    paths += [DATA/f"bench4_seq{i}.jpg" for i in range(40)]
    frames = [cv2.resize(cv2.imread(str(p)),(1280,720)) for p in paths]
    assert auto_battle_is_off(frames[0])
    assert not any(auto_battle_is_off(f) for f in frames[2:21])
    game,client,stop = Mock(),Mock(),Mock()
    game.observe.side_effect = [(f,{}) for f in frames]+[KeyboardInterrupt()]
    monkeypatch.chdir(tmp_path)
    result = episode(game,client,stop,options(["--auto-battle"]), "explore")
    assert result["combat_pauses"] == 1 and result["reason"] == "stopped"
    assert result["steps"] == 0
    client.complete.assert_not_called()


def test_pipeline_timing(tmp_path,monkeypatch):
    from hsr_lumine_controller import episode, options
    monkeypatch.chdir(tmp_path)
    game,client,stop = Mock(),Mock(),Mock()
    game.observe.return_value = (blank(),{})
    def complete(*args,**kwargs):
        time.sleep(.3)
        return "<|action_start|>0 0 0<|action_sep|> W<|action_end|>"
    def execute(actions, **kwargs):
        for _ in actions:
            time.sleep(.2/6)
    client.server_reasoning = False
    client.complete.side_effect = complete
    game.step.side_effect = execute
    stop.call.side_effect = lambda fn,*a,**kw: fn(*a,**kw)
    result = episode(game,client,stop,options(["--max-steps","16"]), "explore")
    print(result)
    assert 300 <= result["avg_step_ms"] <= 340
    assert result["pipeline_overlap_saved_ms"] > 160
    assert result["vp_debug_frame"] is None

def test_menu_interrupts_batch_and_discards_prefetch(tmp_path,monkeypatch):
    from hsr_lumine_controller import episode, options
    monkeypatch.chdir(tmp_path)
    explore = blank()
    menu = explore.copy()
    cv2.rectangle(menu,(300,210),(990,490),(220,220,220),3)
    game,client,stop = Mock(),Mock(),Mock()
    game.observe.side_effect = [(f,{}) for f in (explore,explore,menu,menu)]
    client.complete.return_value = "<|action_start|>0 0 0<|action_sep|> W<|action_end|>"
    stop.call.side_effect = lambda fn,*a,**kw: fn(*a,**kw)
    executed = []
    game.step.side_effect = lambda actions, **kwargs: executed.extend(actions)
    result = episode(game,client,stop,options([]),"explore")
    assert result["reason"] == "ui_2d" and len(executed) == 1
    assert game.step.call_count == 1 and stop.wait.call_count == 1

def test_compact_enemy_marker():
    frame = blank()
    cv2.fillConvexPoly(frame,np.int32([(492,240),(516,240),(504,264)]),(0,90,255))
    _,meta = visual_prompt(frame,"enemy")
    assert meta["source"] == "enemy" and meta["confidence"] >= .65


@pytest.mark.parametrize(("target", "yaw"), [(None, 6), ((520, 250), -6)])
def test_empty_batches_kick_then_reason_on_fresh_frame(tmp_path, monkeypatch, target, yaw):
    from hsr_lumine_controller import episode, options

    monkeypatch.chdir(tmp_path)
    game, client, stop = Mock(), Mock(), Mock()
    frame = blank()
    game.observe.side_effect = lambda: (frame.copy(), {})
    client.server_reasoning = client.server_hybrid_action_only = True
    client.complete.return_value = "<|action_start|>0 0 0<|action_sep|><|action_end|>"
    stop.call.side_effect = lambda fn, *args, **kwargs: fn(*args, **kwargs)
    executed = []

    def step(actions, **kwargs):
        batch = list(actions)
        executed.append(batch)
        if any(keys for _, keys in batch):
            frame[:] = 80

    game.step.side_effect = step
    monkeypatch.setattr("hsr_lumine_controller.visual_prompt", lambda image, mode:
                        (image, dict(target=target, has_interact_prompt=False)))
    args = options(["--max-steps", "5", "--idle-kick-steps", "4", "--hybrid-thinking",
                    "--think-on-stuck", "100", "--think-every", "100"])
    result = episode(game, client, stop, args, "explore")
    assert result["idle_kicks"] == 1
    assert result["non_empty_action_ratio"] == 0
    assert executed[3] == [((yaw, 0, 0), ["w"])] * 5
    assert [call.kwargs["action_only"] for call in client.complete.call_args_list] == [
        False, True, True, True, False
    ]
    before, after = client.complete.call_args_list[-2:]
    assert before.args[0][1]["content"] != after.args[0][1]["content"]

def test_daemon_resumes_after_menu(tmp_path, monkeypatch):
    from hsr_lumine_controller import episode, options
    monkeypatch.chdir(tmp_path)
    game, client, stop = Mock(), Mock(), Mock()
    game.observe.return_value = (blank(), {})
    states = iter(["UI_2D", "UI_2D", "EXPLORE_3D"])
    monkeypatch.setattr("hsr_lumine_controller.classify", lambda *a, **k: next(states, "EXPLORE_3D"))
    stop.call.side_effect = lambda fn, *a, **k: fn(*a, **k)
    client.complete.return_value = "<|action_start|>0 0 0<|action_sep|> W<|action_end|>"
    game.step.side_effect = list
    result = episode(game, client, stop, options(["--daemon","--max-steps","1"]), "explore")
    assert result["steps"] == 1 and stop.wait.call_count == 2
    assert client.reset.call_count == 2
    game.step.assert_called_once()
