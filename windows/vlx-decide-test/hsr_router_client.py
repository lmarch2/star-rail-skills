import argparse
import base64
import ctypes
import io
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageGrab

BASE = 'http://localhost:18432'
ASSISTANT = Path(__file__).resolve().parents[1] / 'upstream' / 'March7thAssistant'
BRIDGE = '''
import io, json, sys
import numpy as np
from PIL import Image
from module.ocr import ocr
image = Image.open(io.BytesIO(sys.stdin.buffer.read())).convert('RGB')
records = ocr.run(np.asarray(image))
if isinstance(records, str):
    raise RuntimeError(records)
print('OCR_RESULT=' + json.dumps([dict(txt=row['txt'], box=np.asarray(row['box']).tolist()) for row in records or []]))
'''


def request(path, **body):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(BASE + path, data, {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode()) from error


def health():
    return request('/health')


def route(image, **options):
    return request('/v1/hsr/route', image=image, **options)


def pick_ui(image, instruction, candidates, **options):
    return request('/v1/hsr/pick_ui', image=image, instruction=instruction, candidates=candidates, **options)


def capture():
    handle = int(subprocess.check_output(['powershell.exe', '-NoProfile', '-Command',
                 '(Get-Process StarRail -ErrorAction Stop).MainWindowHandle'], creationflags=subprocess.CREATE_NO_WINDOW))
    if not handle:
        raise RuntimeError('StarRail window not found')
    ctypes.windll.user32.SetProcessDpiAwarenessContext(-4)
    frame = ImageGrab.grab(window=handle)
    return frame.resize((960, 540), Image.Resampling.LANCZOS)


def local_ocr(data):
    python = ASSISTANT / '.venv/Scripts/python.exe'
    proc = subprocess.run([python, '-X', 'utf8', '-c', BRIDGE], input=data, cwd=ASSISTANT,
                          stdout=subprocess.PIPE, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    return json.loads(proc.stdout.split(b'OCR_RESULT=')[-1].splitlines()[0])


def to_candidates(payload, size, canvas=None):
    if isinstance(payload, dict):
        canvas = canvas or payload.get('canvas')
        payload = payload['records']
    width, height = canvas or size
    result = []
    for row in payload:
        text = row['txt'].strip()
        horizontal, vertical = zip(*row['box'])
        left, right = max(0, min(horizontal))/width, min(width, max(horizontal))/width
        top, bottom = max(0, min(vertical))/height, min(height, max(vertical))/height
        box = [round(value*1000) for value in (left, top, right, bottom)]
        if text and box[0] < box[2] and box[1] < box[3]:
            center = [round((left+right)*size[0]/2), round((top+bottom)*size[1]/2)]
            result.append(dict(id=f'r{len(result)+1}', text=text, bbox_norm1000=box, center_px=center))
    return result


def overlap(a, b):
    x, y, r, d = a
    u, v, w, h = b
    intersection = max(0, min(r, w)-max(x, u)) * max(0, min(d, h)-max(y, v))
    return intersection / ((r-x)*(d-y) + (w-u)*(h-v) - intersection)


def filter_candidates(boxes, goal):
    goal = goal.casefold()
    ranked = []
    for b in boxes:
        x, y, r, d = b['bbox_norm1000']
        text = b['text'].casefold()
        if r-x < 10 or d-y < 13 or len(text) > 32 or text.startswith('uid:'):
            continue
        matches = sum(text[i:i+2] in goal for i in range(len(text)-1))
        score = (text in goal, matches, 1 <= (r-x)/(d-y) <= 6, len(text) <= 10)
        ranked.append((score, b))
    kept = []
    for _, b in sorted(ranked, key=lambda pair: pair[0], reverse=True):
        if all(overlap(b['bbox_norm1000'], k['bbox_norm1000']) < .7 for k in kept):
            kept.append(b)
            if len(kept) == 14:
                break
    return [b for b in boxes if b in kept]


def timed(function, *args, **kwargs):
    start = time.perf_counter()
    value = function(*args, **kwargs)
    return value, round((time.perf_counter()-start)*1000, 1)


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path)
    source.add_argument('--live-readonly', action='store_true')
    parser.add_argument('--goal')
    parser.add_argument('--ocr-json', type=Path, help='event_session result.json or texts.json')
    parser.add_argument('--canvas', type=int, nargs=2, help='OCR coordinate size for bare records (default 1920 1080)')
    parser.add_argument('--confidence-threshold', type=float, default=.65)
    parser.add_argument('--check-battle', action='store_true')
    args = parser.parse_args()
    times = dict(capture_ms=0, pick_ui_ms=0)
    if args.live_readonly:
        frame, times['capture_ms'] = timed(capture)
        buffer = io.BytesIO()
        frame.save(buffer, format='PNG')
        data = buffer.getvalue()
        image = 'data:image/png;base64,' + base64.b64encode(data).decode()
    else:
        image = str(args.image.resolve())
        data = args.image.read_bytes()
        frame = Image.open(io.BytesIO(data))

    def candidates():
        if args.ocr_json:
            payload = json.loads(args.ocr_json.read_text(encoding='utf-8-sig'))
            canvas = args.canvas or ([1920, 1080] if isinstance(payload, list) else None)
            return to_candidates(payload, frame.size, canvas)
        return to_candidates(local_ocr(data), frame.size)

    boxes, times['ocr_ms'] = timed(candidates)
    decision, times['route_ms'] = timed(route, image, check_battle=args.check_battle,
                                         confidence_threshold=args.confidence_threshold)
    boxes = filter_candidates(boxes, args.goal or '')
    result = dict(size=frame.size, candidate_count=len(boxes), route=decision, timings=times)
    if args.goal and not decision['escalate_to_vlm'] and decision['regime'] == 'ui_menu':
        result['pick_ui'], times['pick_ui_ms'] = timed(pick_ui, image, args.goal, boxes,
                                                       confidence_threshold=args.confidence_threshold)
    final = result.get('pick_ui', decision)
    result['escalate_to_vlm'] = final['escalate_to_vlm']
    result['suggested_handler'] = 'escalate_gpt' if final['escalate_to_vlm'] else decision['suggested_handler']
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
