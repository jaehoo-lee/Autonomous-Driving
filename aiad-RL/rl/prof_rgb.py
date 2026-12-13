"""per-frame cost breakdown of the RGB loop"""
import sys, os, time
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import teacher_env, numpy as np, torch
from assignment3_sim import FinalDrivingEnv
from eval_rgb import drive_fn
torch.set_num_threads(1)
for cam in (True, False):
    e = FinalDrivingEnv(render_camera=cam, max_steps=6000)
    t = time.time(); e.reset(seed=7000000); print('cam', cam, 'reset', time.time() - t)
    t = time.time(); e.reset(seed=7000001); print('reset2', time.time() - t)
    if cam: reset, act = drive_fn('runs/variants/orig'); reset()
    ta = ts = 0; n = 1500; A = []
    if not cam: A = A0
    for i in range(n):
        t = time.perf_counter()
        if cam:
            vs = e.vehicle_state(); a = act(e.camera_image(), vs['speed_kmh'], vs['steering_deg'])[:2]; A.append(a)
        else: a = A[i]
        t2 = time.perf_counter(); e.step(list(a)); ts += time.perf_counter() - t2; ta += t2 - t
    A0 = A
    print('act ms', ta / n * 1e3, 'step ms', ts / n * 1e3)
