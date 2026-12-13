"""Offline only. Project simulator geometry into approximate semantic masks.
No RGB inference or real-time latency. Never include in submission.
Run from aiad-RL with python rl/bench_masks.py SEED ...
For a reference run pass --baseline pointing to the original guard.py.
"""
import os,sys,math
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"]="1"
root=Path(__file__).resolve().parents[1]/'assignment3'
sys.path[:0]=[str(root),str(root/"env")]
import numpy as np
import pygame
from assignment3_sim import FinalDrivingEnv,rectangle,signal_is_red
from types import SimpleNamespace
from assignment3_scene import road_markings
C=SimpleNamespace(CAM_PITCH=math.radians(8),CAM_HEIGHT=1.5,CAM_FOCAL=190.68,CAM_X=1.2)
sn,cs=math.sin(C.CAM_PITCH),math.cos(C.CAM_PITCH)

def render(env,surface):
    surface.fill(1)
    hull=env.car.hull
    eye=np.array(hull.position)+np.array(hull.GetWorldVector((0,C.CAM_X)))
    rot=np.array([hull.GetWorldVector((0,1)),hull.GetWorldVector((1,0))]).T
    def project(p,h=0):
        x,y=p[...,0],p[...,1]
        z=C.CAM_HEIGHT-h
        scale=C.CAM_FOCAL/np.maximum(x*cs+z*sn,.15)
        return np.stack([160+y*scale,90+(z*cs-x*sn)*scale],-1).round().astype(int)
    def clip(q):
        out=[]
        for a,b in zip(q,np.roll(q,-1,axis=0)):
            if a[0]>=.5: out.append(a)
            if (a[0]>=.5)!=(b[0]>=.5):
                out.append(a+(b-a)*((.5-a[0])/(b[0]-a[0])))
        return np.array(out)
    road=(env._geometry.quads-eye)@rot
    road=road[(road[:,:,0].max(1)>.5)&(road[:,:,0].min(1)<110)]
    for pts in project(road[road[:,:,0].min(1)>=.5]).tolist():
        pygame.draw.polygon(surface,2,pts)
    for q in road[road[:,:,0].min(1)<.5]:
        pygame.draw.polygon(surface,2,project(clip(q)).tolist())
    marking=(env.lines-eye)@rot
    marking=marking[(marking[:,:,0].min(1)>.5)&(marking[:,:,0].max(1)<70)]
    for pts in project(marking).tolist():
        pygame.draw.polygon(surface,3,pts)
    for s in env.scenario["signals"]:
        line=(np.array(s["stop_polygon"])-eye)@rot
        if line[:,0].min()>1:
            pygame.draw.polygon(surface,4,project(line).tolist())
        p=(np.array([s["x"],s["y"]])-eye)@rot
        if p[0]>1 and line[:,0].mean()>-3:
            u,v=project(p,3.1)
            w=C.CAM_FOCAL/p[0]
            pygame.draw.rect(surface,7 if signal_is_red(s,env.step_count) else 8,(u-.7*w,v-.5*w,1.4*w,w))
    for o in env.scenario["obstacles"]:
        dx,dy=o["x"]-eye[0],o["y"]-eye[1]
        x=dx*rot[0,0]+dy*rot[1,0]
        if x < -7 or x>90 or abs(dx*rot[0,1]+dy*rot[1,1])>x+10: continue
        q=(np.array(rectangle(o["x"],o["y"],o["angle"],o["width"],o["length"]))-eye)@rot
        if q[:,0].min()<.5:q=clip(q)
        if len(q)<3:continue
        lower,upper=project(q).tolist(),project(q,o["height"]).tolist()
        for poly in [lower,upper]+[[lower[i-1],lower[i],upper[i],upper[i-1]] for i in range(len(q))]:
            pygame.draw.polygon(surface,6,poly)
    return pygame.surfarray.array2d(surface).T.copy()


def run(seed, model, module, baseline):
    guard, shield = module.Guard(), module.SteerGuard()
    model.reset()
    surface = pygame.Surface((320,180), depth=8)
    with FinalDrivingEnv(render_camera=False) as env:
        env.reset(seed=seed)
        env.lines = np.asarray(road_markings(env.track, env.half_width))
        while True:
            mask = render(env, surface)
            state = env.vehicle_state()
            v, a = state['speed_kmh'], state['steering_deg']
            st, sp = model.act(mask, v, a)
            if baseline:
                cap, _ = guard.cap(mask, v, a)
                st, sp, _ = shield.filter_cmd(mask, v, a, st, min(sp, cap))
            else:
                st, sp, _ = guard.command(shield, mask, v, a, st, sp)
            _, _, done, timeout, info = env.step([st, sp])
            if done or timeout:
                break
        keys = ('termination_reason', 'elapsed', 'progress', 'lane_reward',
                'collision_count', 'traffic_violations')
        return dict(seed=seed, **{k: info[k] for k in keys})


if __name__ == '__main__':
    import argparse
    import importlib.util
    import json
    import torch
    from rlpkg.student import StudentPolicy
    from rlpkg import guard
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seeds', nargs='+', type=int)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    if args.baseline:
        spec = importlib.util.spec_from_file_location('reference_guard', args.baseline)
        guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guard)
    torch.set_num_threads(1)
    model = StudentPolicy(root / 'models/student.pt', 'cpu')
    for seed in args.seeds:
        print(json.dumps(run(seed, model, guard, bool(args.baseline))), flush=True)
