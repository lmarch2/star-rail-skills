"""Replay fixed observations against the configured model endpoint."""
import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from lumine2_client.cli import build_system_prompt, load_prompt
from lumine2_client.hsr_visual_prompt import classify, visual_prompt
from lumine2_client.model.client import make_model_client
from lumine2_client.model.inference import process_frame
from lumine2_client.model.action_protocol import parse_output

DATA = Path(__file__).parent / "execution_data"
MANIFEST = {
    "bench_room4_clear.png": "distant_portal",
    "bench_portal_f.png": "close_portal",
    "bench_door_full.png": "barrier",
    "bench_cards_ready.png": "menu",
    "bench_room2.png": "menu",
    "bench_exit.png": "cleared_room",
}
ALLOWED = set("w a s d shift e f q r v LMB RMB 1 2 3 4".split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality-check", action="store_true")
    parser.add_argument("--output", type=Path, default=DATA / "eval_baseline_zeroshot.json")
    args = parser.parse_args()
    with make_model_client() as client, TemporaryDirectory() as tmp:
        config = client.check_server_config(log_path=Path(tmp)/"eval")
        instruction = json.loads((DATA.parent/"config.json").read_text(encoding="utf8"))["games"]["star_rail_events_cn"]["instruction"]
        prompt = build_system_prompt(load_prompt("star_rail_events_cn", client.mode), instruction,
                                     config.get("reasoning_history_rounds"))
        rows = []
        try:
            cases = ([("bench_room4_clear.png", "distant_portal", q, 5) for q in (95, 70)]
                     if args.quality_check else [(f, c, 70, 1) for f,c in MANIFEST.items()])
            for file, category, quality, turns in cases:
                client.reset()
                frame = cv2.resize(cv2.imread(str(DATA/file)), (1280,720))
                image = process_frame(visual_prompt(frame, "auto")[0], quality=quality)
                messages = [dict(role="system", content=prompt), dict(role="user", content=[
                    dict(type="image_url", image_url="data:image/jpeg;base64,"+image)])]
                for i in range(turns):
                    start = time.perf_counter()
                    reply = client.complete(messages, observation_index=i)
                    ms = (time.perf_counter()-start)*1000
                    try:
                        actions = parse_output(reply)[1]
                    except ValueError:
                        actions = None
                    rows.append(dict(file=file, category=category, quality=quality, scene=classify(frame),
                                     empty=actions is not None and not any(any(m) or k for m,k in actions),
                                     compliant=actions is not None and all(set(k)<=ALLOWED for _,k in actions),
                                     http_ms=round(ms,2), reply=reply))
        finally:
            client.reset()
        if args.quality_check:
            print({q: sum(r["empty"] for r in rows if r["quality"]==q) for q in (95,70)})
            return
        menus = [r for r in rows if r["category"]=="menu"]
        hard = [r for r in rows if r["category"]!="menu"]
        metrics = dict(empty_action_rate=sum(r["empty"] for r in hard)/len(hard),
                       menu_2d_empty_rate=sum(r["empty"] or r["scene"]=="UI_2D" for r in menus)/len(menus),
                       allowed_key_compliance=sum(r["compliant"] for r in rows)/len(rows),
                       avg_http_ms=sum(r["http_ms"] for r in rows)/len(rows))
        args.output.write_text(json.dumps(dict(metrics=metrics, rows=rows, config=config), indent=2), encoding="utf8")
        print(metrics)


if __name__ == "__main__":
    main()
