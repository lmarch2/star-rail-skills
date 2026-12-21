"""Short HSR bursts. For unattended dry runs use a background-only event worker."""
import argparse
import json
from pathlib import Path
import msvcrt
import time
import uuid

from PIL import Image, ImageStat
from hsr_router_client import filter_candidates, route, pick_ui, to_candidates

METRICS = Path(__file__).with_name('autopilot_metrics.jsonl')


def request(session, **body):
    # Same lock and atomic publication as session_request.py. Never replay a timeout.
    session = Path(session)
    requests = session / 'requests'
    if not (session / 'ready.json').exists():
        raise RuntimeError('event_session is not ready')
    with (session / 'submit.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        try:
            number = 1 + max((int(p.stem) for p in requests.glob('*.json')), default=0)
            target = requests / f'{number:04d}.json'
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(body), encoding='utf-8')
            tmp.replace(target)
        finally:
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    response = session / 'responses' / target.stem / 'result.json'
    deadline = time.monotonic() + 25
    while not response.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Pending request {target.stem}')
        time.sleep(.02)
    reply = json.loads(response.read_text(encoding='utf-8'))
    if reply['status'] != 'ok':
        raise RuntimeError(reply.get('error') or f"{reply['status']} request {reply.get('request')}")
    return reply


def elapsed(start):
    return round((time.perf_counter() - start) * 1000, 2)


def is_loading(path):
    with Image.open(path) as source:
        source.draft('L', (64, 36))
        small = source.resize((64, 36)).convert('L')
    stats = ImageStat.Stat(small)
    return ((stats.mean[0] >= 245 and stats.stddev[0] <= 8)
            or (sum(small.histogram()[:32]) >= .90 * 64 * 36 and stats.stddev[0] <= 24))


def options(boxes, dialogue_pick):
    right = []
    for b in boxes:
        x, y, r, d = b['bbox_norm1000']
        text = b['text']
        if (600 <= x <= 820 and 720 <= y+d <= 1540
                and 16 <= d-y <= 100 and r-x >= 24 and len(text) >= 2
                and not (text.isascii() and len(text) <= 2)):
            right.append(b)
    if dialogue_pick:
        return right
    return [b for b in right if any(
        b is not c and abs(b['bbox_norm1000'][0]-c['bbox_norm1000'][0]) <= 30
        and 40 <= abs(b['bbox_norm1000'][1]-c['bbox_norm1000'][1]) <= 125
        for c in right)]


def unchanged(before, after):
    old, new = before[1], after[1]
    return before[0] == after[0] and len(old ^ new) <= .1 * len(old | new)


def run_burst(session, *, goal='', max_ticks=20, threshold=.65, stale_limit=3,
              auto_battle_key='none', owner=None, dialogue_pick=False, dry_run=False, metrics=METRICS):
    if max_ticks < 1 or stale_limit < 1 or not 0 <= threshold <= 1:
        raise ValueError('Require positive tick limits and threshold in [0,1]')
    burst = uuid.uuid4().hex
    external_owner = owner is not None
    owner = owner or 'autopilot-' + burst
    previous = None
    blocked = []
    last_click = None
    streak = 0
    rows = []
    image, texts = None, []
    claimed = False
    with Path(metrics).open('a', encoding='utf-8') as log:
        try:
            for tick in range(1, max_ticks + 1):
                start = time.perf_counter()
                row = dict(burst=burst, tick=tick, dry_run=dry_run, observe_ocr_ms=0,
                           vlx_route_ms=0, vlx_pick_ms=0, action_ms=0, regime=None,
                           confidence=None, handled_locally=False, escalated=False)
                def timed(field, fn, *args, **kwargs):
                    t = time.perf_counter()
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        row[field] = elapsed(t)

                reason = None
                try:
                    frame = timed('observe_ocr_ms', request, session, action='snapshot',
                                  observe=True, ocr=True, image_width=960, image_height=540)
                    image, texts = frame['image'], frame['texts']
                    if is_loading(image):
                        result = dict(regime='loading', confidence=None)
                    else:
                        result = timed('vlx_route_ms', route, image, confidence_threshold=threshold)
                    regime = result['regime']
                    row.update(regime=regime, confidence=result['confidence'], image=image)
                    state = regime, frozenset(t.strip() for t in texts)
                    streak = streak + 1 if previous == state else 1
                    if last_click and unchanged(previous, state):
                        blocked.append(last_click)
                    else:
                        blocked.clear()
                    last_click = None
                    boxes = to_candidates(frame, frame['canvas']) if regime in ('dialogue', 'ui_menu') else []
                    actions = []
                    candidates = None
                    instruction = goal
                    if regime == 'loading':
                        pass
                    elif regime == 'team_setup':
                        reason = 'team_setup_handover'
                    elif len(blocked) >= 2:
                        reason = 'repeat_click_no_effect'
                    elif (result['escalate_to_vlm'] or not result['confidence'] >= threshold
                            or regime == 'special_puzzle'):
                        reason = 'escalate_low_confidence_or_puzzle'
                    elif regime == 'nav_3d':
                        reason = 'nav_3d_handover'
                    elif regime == 'ui_menu' and not goal.strip():
                        reason = 'ui_menu_need_goal'
                    elif streak >= stale_limit and not blocked:
                        reason = 'stale_stuck'
                    elif regime == 'battle':
                        if auto_battle_key != 'none' and (not previous or previous[0] != 'battle'):
                            actions = [dict(action='key', key=auto_battle_key)]
                    elif regime == 'dialogue':
                        candidates = options(boxes, dialogue_pick)
                        if candidates:
                            instruction = '选择自然、能继续剧情的对话回复。没有明确选项时选 none。'
                        else:
                            candidates = None
                            actions = [dict(action='key', key='space', seconds=.08, wait=.27)
                                       for _ in range(6)]
                    elif regime == 'ui_menu':
                        candidates = boxes
                    else:
                        reason = 'unknown_regime'
                    previous = state
                    if candidates is not None:
                        candidates = filter_candidates([b for b in candidates if not any(
                            max(abs(x-y) for x, y in zip(b['center_px'], point)) <= 24
                            for point in blocked)], instruction)
                        row['candidate_count'] = len(candidates)
                        if not candidates:
                            reason = 'repeat_click_no_effect' if blocked else 'escalate_pick_ui'
                    if candidates:
                        pick = timed('vlx_pick_ms', pick_ui, image, instruction, candidates,
                                     include_none=True, confidence_threshold=threshold)
                        row.update(selected_id=pick['selected_id'], pick_confidence=pick['confidence'])
                        target = next((b for b in candidates if b['id'] == pick['selected_id']), None)
                        if not target or pick['escalate_to_vlm'] or not pick['confidence'] >= threshold:
                            reason = 'escalate_pick_ui'
                        else:
                            last_click = target['center_px']
                            actions = [dict(action='click', point=target['center_px'])]
                    if not reason:
                        row['planned_actions'] = actions
                        if not dry_run:
                            t = time.perf_counter()
                            try:
                                if actions:
                                    if not claimed and not external_owner:
                                        request(session, action='claim', owner=owner)
                                        claimed = True
                                    request(session, owner=owner, actions=actions, observe=False)
                                if regime == 'loading':
                                    time.sleep(1.5)
                                elif regime == 'battle':
                                    time.sleep(5)
                            finally:
                                row['action_ms'] = elapsed(t)
                            row['handled_locally'] = True
                except Exception as exc:
                    reason = 'error'
                    row['error'] = str(exc)
                row.update(total_tick_ms=elapsed(start), escalated=bool(reason),
                           stop_reason=reason or ('max_ticks' if tick == max_ticks else None))
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
                if reason:
                    break
        finally:
            if claimed:
                request(session, action='release', owner=owner)
    local = [r['regime'] for r in rows if r['handled_locally']]
    return dict(burst=burst, dry_run=dry_run, goal=goal, ticks=len(rows), image=image, texts=texts,
                stop_reason=rows[-1]['stop_reason'], local_ticks=len(local),
                local_ratio=len(local)/len(rows), estimated_gpt_views_saved=len(local),
                local_battle_ticks=local.count('battle'), local_dialogue_ticks=local.count('dialogue'),
                local_ui_ticks=local.count('ui_menu'), escalated=rows[-1]['escalated'], metrics=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True, type=Path)
    parser.add_argument('--goal', default='')
    parser.add_argument('--max-ticks', type=int, default=20)
    parser.add_argument('--threshold', type=float, default=.65)
    parser.add_argument('--stale-limit', type=int, default=3)
    parser.add_argument('--auto-battle-key', default='none')
    parser.add_argument('--owner', help='Use an already claimed session')
    parser.add_argument('--metrics-path', dest='metrics', type=Path, default=METRICS)
    parser.add_argument('--dialogue-pick', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    print(json.dumps(run_burst(**vars(parser.parse_args()))))
