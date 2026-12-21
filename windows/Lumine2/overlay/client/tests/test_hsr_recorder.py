import json
from unittest.mock import Mock

import numpy as np
import pytest

from hsr_dataset_builder import action, build
from hsr_recorder import SCANS, aggregate, calibration, scale
from lumine2_client.model.action_protocol import parse_output


def test_slices_round_trip_and_carry():
    held = set()
    events = [(1.01,SCANS[17],True),(1.04,SCANS[33],True),(1.05,"F",False),
              (1.11,"motion",(-8,4,120)),(1.15,"LB",True),(1.16,"LB",False)]
    row = aggregate(events,held,1,.5)
    assert row["slices"] == [["W"],["F","W"],["W"],["W"],["LB","W"],["W"]]
    acts = parse_output(action(row))[1]
    assert tuple(map(sum,zip(*(m for m,_ in acts)))) == (-4,2,1)
    assert acts[4][1] == ["LMB","w"]
    assert aggregate([],held,1.2,1)["slices"] == [["W"]]*6


def test_calibration(tmp_path):
    assert scale(tmp_path) == 1
    (tmp_path/"calibration.json").write_text(json.dumps(calibration(-1800,3600,"800 DPI")))
    row = aggregate([(0,"motion",(-6,2,0))],set(),0,scale(tmp_path))
    assert (row["raw_dx"],row["raw_dy"],row["dx"],row["dy"]) == (-6,2,-12,4)
    with pytest.raises(ValueError):
        calibration(0,3600,"")


def test_session_split_and_cleanup(tmp_path):
    for tag in ["divergent_universe","overworld_chest","currency_war","chess"]:
        session = tmp_path/("session_"+tag)
        session.mkdir()
        (session/"session_meta.json").write_text(json.dumps(dict(tag=tag)))
        rows = []
        for scene, segment, keys in ([("EXPLORE_3D",1,[])]*12 +
                [("EXPLORE_3D",1,["W"]),("EXPLORE_3D",1,["W"]),("EXPLORE_3D",1,["F"]),
                 ("UI_2D",1,["LB"]),("COMBAT",1,["E"]),("LOADING",1,[]),("EXPLORE_3D",2,["A"])]):
            rows.append(dict(scene=scene,segment=segment,frame=f"{len(rows)}.jpg",dx=0,dy=0,wheel=0,
                             slices=[keys]*6,highlight=False))
        (session/"raw_windows.jsonl").write_text("\n".join(map(json.dumps,rows)))
    stats = build(tmp_path,"3d_only")
    def read(split):
        return list(map(json.loads,(tmp_path/"built_dataset"/(split+".jsonl")).read_text(encoding="utf8").splitlines()))
    train,val = read("train"),read("val")
    assert stats["episodes"]==8 and val
    assert {r["episode"] for r in train}.isdisjoint(r["episode"] for r in val)
    all_rows = train+val
    assert len(all_rows)==20 and all(r["scene"]=="EXPLORE_3D" for r in all_rows)
    for row in all_rows:
        assert len(parse_output(row["action"])[1])==6
        index = row["image"].split("/")[-1]
        assert row["sample_weight"] == {"11.jpg":.2,"12.jpg":3,"13.jpg":1,"14.jpg":3,"18.jpg":3}[index]
    build(tmp_path,"all_scenes")
    assert {r["scene"] for r in read("train")+read("val")} == {"EXPLORE_3D","UI_2D","LOADING","COMBAT"}


@pytest.mark.parametrize("end",["COMBAT","UI_2D","stop","exception"])
def test_hold_then_release(tmp_path,monkeypatch,end):
    import hsr_lumine_controller as ctrl
    monkeypatch.chdir(tmp_path)
    game,client,stop = Mock(),Mock(),Mock()
    frame = np.zeros((720,1280,3),np.uint8)
    state = "EXPLORE_3D"
    monkeypatch.setattr(ctrl,"classify",lambda *a,**kw:state)
    game.observe.return_value = frame,{}
    stop.call.side_effect = lambda fn,*args,**kw:fn(*args,**kw)
    client.complete.return_value = "<|action_start|>0 0 0"+"<|action_sep|>W Shift F E LB"*6+"<|action_end|>"
    game.active_keys = set()
    game._release_keys.side_effect = game.active_keys.difference_update
    game._execute_no_op_action.side_effect = game.active_keys.clear
    def step(slices,keep_inputs):
        nonlocal state
        for _,keys in slices:
            game.active_keys.update(keys)
        assert keep_inputs()
        assert game.active_keys == {"w","shift"}
        if end=="stop":
            raise KeyboardInterrupt
        if end=="exception":
            raise ValueError("test")
        state = end
    game.step.side_effect = step
    def wait(seconds):
        assert not game.active_keys
        raise KeyboardInterrupt
    stop.wait.side_effect = wait
    if end=="exception":
        with pytest.raises(ValueError,match="test"):
            ctrl.episode(game,client,stop,ctrl.options([]),"test")
    else:
        ctrl.episode(game,client,stop,ctrl.options([]),"test")
    assert not game.active_keys
