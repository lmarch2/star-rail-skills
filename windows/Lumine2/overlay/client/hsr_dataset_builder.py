"""Build episode-disjoint HSR training and validation manifests."""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import random

from hsr_recorder import ROOT
from lumine2_client.model.action_protocol import parse_output

INSTRUCTIONS = dict(main_story="跟随任务指引推进主线剧情", divergent_universe="在差分宇宙中探索并前往传送门或交互目标",
                    overworld_chest="在大世界中探索并寻找宝箱或目标交互", currency_war="推进货币战争并与活动目标交互",
                    chess="完成将相王棋的当前目标", other="探索当前场景并与目标交互")


def action(row):
    if len(row["slices"]) != 6:
        raise ValueError("Expected six keyboard slices")
    parts = [f'{row["dx"]} {row["dy"]} {row["wheel"]}', *(" ".join(keys) for keys in row["slices"])]
    value = "<|action_start|>"+"<|action_sep|>".join(parts)+"<|action_end|>"
    parse_output(value)
    return value


def quiet(row):
    return not (row.get("raw_dx", row["dx"]) or row.get("raw_dy", row["dy"])
                or row.get("raw_wheel", row["wheel"]) or any(row["slices"]) or row["highlight"])


def clean(rows):
    pending = []
    count = 0
    for row in rows:
        if quiet(row):
            count += 1
            if count > 10:
                pending = [row]
            else:
                pending.append(row)
            continue
        yield from pending
        pending.clear()
        count = 0
        yield row
    if count <= 10:
        yield from pending


def build(root, profile):
    output = root/"built_dataset"
    output.mkdir(parents=True,exist_ok=True)
    sessions = sorted(p.parent for p in root.glob("session_*/session_meta.json"))

    def episodes():
        for session in sessions:
            meta = json.loads((session/"session_meta.json").read_text(encoding="utf8"))
            with (session/"raw_windows.jsonl").open(encoding="utf8") as log:
                groups = groupby(map(json.loads,log),lambda r:(r["segment"],r["scene"]))
                for index, ((_,scene),rows) in enumerate(groups):
                    if profile=="all_scenes" or scene=="EXPLORE_3D":
                        yield f"{session.name}/{index}",session,meta["tag"],clean(rows)

    ids = [key for key, _, _, rows in episodes() if next(rows, None) is not None]
    random.Random(42).shuffle(ids)
    val = set(ids[:max(1,round(.2*len(ids)))]) if len(ids)>1 else set()
    counts = Counter(train=0,val=0)
    with (output/"train.jsonl.tmp").open("w",encoding="utf8") as train, (output/"val.jsonl.tmp").open("w",encoding="utf8") as valid:
        for key,session,tag,rows in episodes():
            split = "val" if key in val else "train"
            was_idle = True
            for row in rows:
                idle = quiet(row)
                interact = any(set(keys)&{"F","E","LB"} for keys in row["slices"])
                weight = .2 if idle else 3. if was_idle or interact or row["highlight"] else 1.
                was_idle = idle
                sample = dict(image=(session/row["frame"]).relative_to(root).as_posix(),
                              episode=key, tag=tag, scene=row["scene"], instruction=INSTRUCTIONS[tag],
                              action=action(row), sample_weight=weight)
                (valid if split=="val" else train).write(json.dumps(sample,ensure_ascii=False)+"\n")
                counts[split] += 1
    for split in ("train","val"):
        (output/f"{split}.jsonl.tmp").replace(output/f"{split}.jsonl")
    stats = dict(profile=profile,episodes=len(ids),validation_episodes=len(val), **counts)
    (output/"stats.json").write_text(json.dumps(stats,indent=2))
    return stats


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=("3d_only","all_scenes"),default="3d_only")
    p.add_argument("--root",type=Path,default=ROOT)
    args = p.parse_args()
    print(build(args.root,args.profile))
