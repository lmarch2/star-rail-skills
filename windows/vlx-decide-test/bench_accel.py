import csv
import ctypes as ct
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from importlib.metadata import version
from unittest.mock import patch

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
if '--off' in sys.argv:
    sys.modules['fla'] = None

import torch
import bitsandbytes as bnb
from PIL import Image
from transformers import BitsAndBytesConfig
from bench_hsr import ROOT, MODEL, VLXDecide, truth, route, binary, gui
from vlx_decide.compat.core_runtime import backbone_class, kernel_report

frames = {name: label for name, label in truth.items() if name != 'yukong-bird.jpg'}
dest = ROOT / 'accel_summary.json'


class Memory:
    def __init__(self):
        self.pdh = ct.windll.pdh
        self.query = ct.c_void_p()
        self.pdh.PdhOpenQueryW(None, 0, ct.byref(self.query))
        self.counters = []
        paths = ct.create_unicode_buffer(65536)
        for kind in ['Dedicated', 'Shared']:
            pattern = rf'\GPU Process Memory(*)\{kind} Usage'
            size = ct.c_ulong(len(paths))
            assert not self.pdh.PdhExpandWildCardPathW(None, pattern, paths, ct.byref(size), 0)
            matches = [path for path in paths[:size.value].split('\0') if f'(pid_{os.getpid()}_' in path.lower()]
            print(matches, flush=True)
            assert len(matches) == 1
            handle = ct.c_void_p()
            assert not self.pdh.PdhAddCounterW(self.query, matches[0], 0, ct.byref(handle))
            self.counters.append(handle)
        self.samples = []
        self.smi = subprocess.Popen(['nvidia-smi', '-i', '0', '--query-gpu=memory.used', '--format=csv,noheader,nounits', '-lms', '200'], stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self.collect, daemon=True).start()

    def collect(self):
        for line in self.smi.stdout:
            self.pdh.PdhCollectQueryData(self.query)
            values = []
            for handle in self.counters:
                result = (ct.c_longlong * 2)()
                assert not self.pdh.PdhGetFormattedCounterValue(handle, 0x400, None, result)
                values.append(round(result[1] / 2**20, 2))
            self.samples.append([round(time.time(), 3), int(line), *values])


def summarize(rows, samples):
    timings = [(row[key], row['image'], key) for row in rows for key in ('ms', 'pair_ms', 'gui_ms') if key in row]
    marks = [row for row in rows if 'gui' in row]
    return dict(single_ms=statistics.median(row['ms'] for row in rows),
                pair_ms=statistics.median(row['pair_ms'] for row in rows), worst=max(timings),
                route_hits=sum(row['route']['choice'] == row['truth'] for row in rows),
                battle_hits=sum((row['is_in_battle']['noul'] >= .5) == (row['truth'] == 'battle') for row in rows),
                total=len(rows), gui_hits=sum(row['gui']['choice'] == row['gui_truth'] for row in marks),
                gui_prob=[row['gui']['probabilities'][row['gui_truth']] for row in marks],
                dedicated_MiB=max(sample[2] for sample in samples), shared_MiB=max(sample[3] for sample in samples),
                smi_MiB=max(sample[1] for sample in samples), calls=len(timings))


def baseline():
    rows = [json.loads(line) for line in (ROOT/'cuda.jsonl').read_text().splitlines()]
    rows = [row for row in rows if row['image'] in frames]
    with (ROOT/'gpu.csv').open(encoding='utf-8-sig') as source:
        samples = [[row['time'], 0, int(row['DedicatedUsage'])/2**20, int(row['SharedUsage'])/2**20]
                   for row in csv.DictReader(source) if row['Name'].startswith('pid_24036_')]
    stats = summarize(rows, samples)
    stats['smi_MiB'] = max(int(row['smi_used_free'].split(',')[0]) for row in rows)
    return dict(**stats, rows=rows, peak_MiB=max(row['peak_MiB'] for row in rows), fla=False,
                note='Previous run; process peaks from entire gpu.csv incl. collage; smi sampled per frame.')


def load():
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    cls = backbone_class('qwen3_5')
    original = cls.from_pretrained

    def quantized(*args, **kwargs):
        assert kwargs['device_map'] == {'': 'cuda:0'}
        return original(*args, **kwargs, quantization_config=config)

    with patch.object(cls, 'from_pretrained', quantized):
        runtime = VLXDecide.from_pretrained(str(MODEL), device='cuda:0', batch_size=2, verify='size')
    model = runtime.model
    assert all(param.device == torch.device('cuda:0') for param in model.parameters())
    assert all(param.dtype == torch.float32 for head in (model.readout, model.pointer) for param in head.parameters())
    checks = []
    count = 0
    for param in model.parameters():
        if isinstance(param, bnb.nn.Params4bit):
            assert param.quant_type == 'nf4' and param.quant_state.nested
            count += 1
            checks.append(torch.isfinite(bnb.functional.dequantize_4bit(param.data, param.quant_state)).all())
        else:
            checks.extend(torch.isfinite(chunk).all() for chunk in param.detach().flatten().split(4194304))
    assert count and torch.stack(checks).all().item()
    print('validated NF4 layers:', count, flush=True)
    return runtime, count


def run(runtime, size, rounds, monitor):
    def timed(name, questions):
        torch.cuda.synchronize()
        start = time.perf_counter()
        image = str(ROOT/'frames'/name)
        if size:
            image = Image.open(image).convert('RGB').resize(size, Image.Resampling.LANCZOS)
        answer = runtime.decide(dict(images=[image], coords='norm1000', questions=questions))
        torch.cuda.synchronize()
        elapsed = round((time.perf_counter()-start)*1000, 1)
        json.dumps(answer, allow_nan=False)
        return answer, elapsed

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    offset = len(monitor.samples)
    warmup = timed(next(iter(frames)), route)[1]
    print(size, 'warmup', warmup, flush=True)
    rows = []
    for trial in range(rounds):
        for name, label in frames.items():
            single, ms = timed(name, route)
            pair, pair_ms = timed(name, binary)
            row = dict(image=name, truth=label, trial=trial+1, **single, ms=ms, **pair, pair_ms=pair_ms)
            if name in gui:
                prompt, key, boxes = gui[name]
                question = dict(type='choice', instructions=prompt, render='marks', criteria={
                    f'r{index}': dict(region=dict(image=0, bbox=box)) for index, box in enumerate(boxes, 1)})
                answer, elapsed = timed(name, {'gui': question})
                row.update(**answer, gui_truth=key, gui_ms=elapsed)
            rows.append(row)
    samples = monitor.samples[offset:]
    stats = summarize(rows, samples)
    print(stats, flush=True)
    return dict(**stats, warmup_ms=warmup, rows=rows, samples=samples, peak_MiB=round(torch.cuda.max_memory_allocated()/2**20, 1),
                reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20, 1))


def main():
    kernels = kernel_report()
    print(kernels, flush=True)
    enabled = kernels['torch_chunk_gated_delta_rule'].startswith('fla.')
    if '--on' in sys.argv:
        assert enabled
    torch.ones(1, device='cuda:0')
    monitor = Memory()
    try:
        runtime, count = load()
        data = json.loads(dest.read_text(encoding='utf8')) if dest.exists() else {}
        data['BF16_original'] = baseline()
        data['method'] = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, bnb=version('bitsandbytes'),
                              triton_windows=version('triton-windows'), fla=version('flash-linear-attention'),
                              transformers=version('transformers'), python=sys.version, batch_size=2,
                              original_sizes={name: Image.open(ROOT/'frames'/name).size for name in frames},
                              sizes={'640': [640, 360], '480': [480, 270]}, coords='norm1000',
                              quantization='NF4 double quant, BF16 compute, backbone only',
                              order=['original_off', '640_off', '480_off', '480_on', '640_on', 'original_on', '640x5_on'],
                              metrics='MiB incl warmup, excluding load. Single=route; pair=binary; worst includes GUI. GUI target probabilities: Go, Black Swan. Off masks fla import.',
                              output_finite=True, sample_interval_ms=200,
                              nf4_layers=count, heads='FP32', weights_finite=True, device='cuda:0',
                              timing='decode + optional Lanczos + decide + sync; one route warmup excluded; battle >=0.5',
                              samples=['unix_s', 'smi_gpu_MiB', 'pid_dedicated_MiB', 'pid_shared_MiB'])
        sizes = {'original': None, '640': (640, 360), '480': (480, 270)}
        for key in sys.argv[2:] or sizes:
            label = 'NF4_' + key + ('_on' if enabled else '_off')
            result = run(runtime, sizes[key.split('x')[0]], 5 if key.endswith('x5') else 1, monitor)
            data[label] = dict(**result, fla=enabled, kernels=kernels, pid=os.getpid())
            dest.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
    finally:
        monitor.smi.terminate()


if __name__ == '__main__':
    main()
