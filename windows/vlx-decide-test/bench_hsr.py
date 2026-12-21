from pathlib import Path
import json, sys, time, subprocess
import torch

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'VLX-Decide-1.0-2B'
sys.path.insert(0, str(MODEL))
from vlx_decide_runtime import VLXDecide

truth = {
    'rail-world.jpg':'nav_3d', 'rail-missions.jpg':'ui_menu',
    'rail-sms.jpg':'ui_menu', 'rail-map.jpg':'ui_menu',
    'nav_museum.jpg':'nav_3d', 'bench_real_combat.png':'battle',
    'v2_T3_menu.jpg':'dialogue', '_watchdog_last_frame.jpg':'dialogue',
    'yukong-bird.jpg':'special_puzzle', # supplemental annotated collage
}
route = {'route':dict(type='choice', instructions='Which state best describes the current Honkai: Star Rail screen?', criteria={
    'nav_3d':'Free movement in the 3D overworld, with exploration HUD and character visible.',
    'dialogue':'Story dialogue, cutscene or interaction with dialogue options, movement blocked.',
    'battle':'Turn-based battle with combat controls or turn order.',
    'ui_menu':'2D system menu, map, quest list, messages or popup.',
    'special_puzzle':'Remote control view such as a mechanical bird, or a mechanism puzzle.'})}
binary = {
    'is_in_battle':dict(type='noul', instructions='Is the player currently in turn-based combat?'),
    'is_3d_overworld':dict(type='noul', instructions='Can the player freely move in the 3D overworld now, outside dialogue, menus, puzzles and combat?')}
gui = {
    'rail-missions.jpg':('Click the 前往 (Go) button.', 'r3',
        [[45,888,148,942],[571,882,752,940],[763,882,962,940],[950,32,989,87]]),
    'rail-sms.jpg':('Select 黑天鹅 (Black Swan) from the contact list.', 'r2',
        [[163,249,373,336],[163,435,373,520],[163,527,373,611],[163,618,373,702]])}

def run(device):
    gpu = device.startswith('cuda')
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(6)
    model = VLXDecide.from_pretrained(str(MODEL), device=device, batch_size=2, verify='size')
    def timed(name,questions):
        record = dict(images=[str(ROOT/'frames'/name)], coords='norm1000', questions=questions)
        if gpu: torch.cuda.synchronize()
        start=time.perf_counter()
        ans=model.decide(record)
        if gpu: torch.cuda.synchronize()
        return ans,round((time.perf_counter()-start)*1000,1)
    print('warmup', timed(next(iter(truth)),route)[1],flush=True)
    with (ROOT/(device.split(':')[0]+'.jsonl')).open('w',encoding='utf8') as f:
        for name,label in truth.items():
            a,ms=timed(name,route)
            b,pair_ms=timed(name,binary)
            row=dict(image=name,truth=label,**a,ms=ms,**b,pair_ms=pair_ms)
            if name in gui:
                prompt,key,boxes=gui[name]
                q=dict(type='choice',instructions=prompt,render='marks',criteria={
                    f'r{i}':dict(region=dict(image=0,bbox=box)) for i,box in enumerate(boxes,1)})
                g,t=timed(name,{'gui':q})
                row.update(**g,gui_truth=key,gui_ms=t)
            if gpu:
                row['peak_MiB']=round(torch.cuda.max_memory_allocated()/2**20,1)
                row['reserved_MiB']=round(torch.cuda.max_memory_reserved()/2**20,1)
                row['smi_used_free']=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip()
            print(json.dumps(row),file=f,flush=True)
            print(row,flush=True)

if __name__=='__main__':
    run(sys.argv[1] if len(sys.argv)>1 else 'cuda:0')
