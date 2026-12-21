import base64
import io
import json
import os
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
HANDLERS = dict(nav_3d='lumine2_or_walk', dialogue='skip_dialogue', battle='auto_battle',
                loading='wait_loading', team_setup='team_setup_handover',
                ui_menu='ocr_or_vlx_click', special_puzzle='escalate_gpt')
lock = threading.Lock()
served = 0
elapsed = 0.0


def image_from(source, size):
    if source.startswith('data:'):
        source = io.BytesIO(base64.b64decode(source.split(',', 1)[1], validate=True))
    with Image.open(source) as original:
        image = original.convert('RGB')
    return image.resize(tuple(size), Image.Resampling.LANCZOS) if size else image


def gate(answer, threshold, pick=False):
    key = answer['choice']
    confidence = answer['probabilities'][key]
    reason = None
    if pick and key == 'none':
        reason = 'no_match'
    elif not pick and key == 'special_puzzle':
        reason = 'special_puzzle'
    if not reason and confidence < threshold:
        reason = 'low_confidence'
    return dict(confidence=confidence, probabilities=answer['probabilities'],
                escalate_to_vlm=bool(reason), escalate_reason=reason)


def opposite_action(text, instruction):
    match = re.match(r'^[^一-鿿]*(停止|取消)(.+)', text)
    return bool(match and match[1] not in instruction and match[2] in instruction)


def decide(path, body):
    image = image_from(body['image'], body.get('resize'))
    threshold = float(body.get('confidence_threshold', .65))
    if path == '/v1/decide':
        return runtime.decide(dict(images=[image], coords=body.get('coords', 'norm1000'), questions=body['questions']))
    if path == '/v1/hsr/route':
        questions = route.copy()
        if body.get('check_battle'):
            questions['is_in_battle'] = binary['is_in_battle']
        answers = runtime.decide(dict(images=[image], coords='norm1000', questions=questions))
        regime = answers['route']['choice']
        result = gate(answers['route'], threshold)
        result.update(regime=regime, suggested_handler='escalate_gpt' if result['escalate_to_vlm'] else HANDLERS[regime])
        if 'is_in_battle' in answers:
            result['is_in_battle'] = answers['is_in_battle']['noul'] >= .5
        return result
    candidates = {str(item['id']): item for item in body['candidates']}
    if 'none' in candidates or len(candidates) != len(body['candidates']):
        raise ValueError('Duplicate or reserved candidate id')
    instruction = body['instruction']
    if body.get('include_none', True):
        candidates = {key: item for key, item in candidates.items()
                      if not opposite_action(item['text'], instruction)}
    if not candidates:
        return dict(selected_id='none', selected_candidate=None, confidence=0, probabilities={},
                    escalate_to_vlm=True, escalate_reason='no_candidates')
    criteria = {key: dict(text=item['text'], region=dict(image=0, bbox=item['bbox_norm1000']))
                for key, item in candidates.items()}
    if body.get('include_none', True):
        criteria['none'] = 'None of the candidate regions matches the target.'
    question = dict(type='choice', instructions=instruction, render='marks', criteria=criteria)
    answer = runtime.decide(dict(images=[image], coords='norm1000', questions={'pick': question}))['pick']
    result = gate(answer, threshold, pick=True)
    selected = candidates.get(answer['choice'])
    if body.get('include_none', True) and result['escalate_to_vlm']:
        selected = None
    return dict(selected_id=selected['id'] if selected else 'none', selected_candidate=selected,
                model_choice=answer['choice'], **result)


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, status=200):
        payload = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path != '/health':
            return self.send_error(404)
        self.reply(dict(status='ok', pid=os.getpid(), model=MODEL.name, device='cuda:0', quantization='NF4 4-bit',
                        fla_enabled=fla, vram_allocated_mib=round(torch.cuda.memory_allocated()/2**20, 1),
                        vram_reserved_mib=round(torch.cuda.memory_reserved()/2**20, 1), requests_served=served,
                        avg_latency_ms=round(elapsed/served, 1) if served else 0, warmup_ms=warmup))

    def do_POST(self):
        global served, elapsed
        if self.path == '/shutdown':
            self.reply(dict(status='stopping'))
            self.server.shutdown()
            return
        if self.path not in ('/v1/decide', '/v1/hsr/route', '/v1/hsr/pick_ui'):
            return self.send_error(404)
        try:
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            started = time.perf_counter()
            with lock:
                result = decide(self.path, body)
                torch.cuda.synchronize()
                duration = (time.perf_counter() - started)*1000
                elapsed += duration
                served += 1
                if self.path != '/v1/decide':
                    result['latency_ms'] = round(duration, 1)
            self.reply(result)
        except (ValueError, KeyError, TypeError, OSError, IndexError) as error:
            self.reply(dict(error=str(error)), 400)
        except Exception as error:
            traceback.print_exc()
            self.reply(dict(error=str(error)), 500)


if __name__ == '__main__':
    sys.stdout = sys.stderr = open(ROOT/'vlx_server.log', 'a', encoding='utf8', buffering=1)
    with ThreadingHTTPServer(('localhost', 18432), Handler, bind_and_activate=False) as server:
        server.server_bind()
        server.daemon_threads = False
        from bench_accel import load, kernel_report, torch, MODEL, route as original_route, binary
        criteria = dict(original_route['route']['criteria'],
                        nav_3d='Free movement with exploration HUD, minimap and party list visible, never pre-battle team formation.',
                        dialogue='Story dialogue, cutscene or interaction with numbered dialogue options, movement blocked.',
                        team_setup='Party formation screen: multiple full-body heroes standing side by side, team tabs and deployment or start challenge buttons.',
                        loading='Black or white transition, or dark loading screen with small centered artwork and lore tips near the bottom.')
        route = {'route': dict(original_route['route'], criteria=criteria)}
        fla = kernel_report()['torch_chunk_gated_delta_rule'].startswith('fla.')
        if not fla:
            raise RuntimeError('FLA unavailable')
        runtime, layers = load()
        started = time.perf_counter()
        decide('/v1/hsr/route', dict(image=str(ROOT/'frames/rail-world.jpg')))
        torch.cuda.synchronize()
        warmup = round((time.perf_counter() - started)*1000, 1)
        torch.cuda.empty_cache()
        server.server_activate()
        print('Ready', os.getpid(), warmup)
        server.serve_forever(poll_interval=.1)
