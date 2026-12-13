import sys, os; sys.dont_write_bytecode=True
sys.path.insert(0,'rl'); sys.path.insert(0,'assignment3'); os.environ['RL_TL_STEPS']='8000'
import numpy as np, cv2
from teacher_env import TeacherEnv
from rlpkg.segnet import SegModel
from rlpkg.student import StudentPolicy
from rlpkg.guard import Guard, SteerGuard
seg = SegModel('assignment3/models/segnet.pt', device='cuda', warmup=3)
pol = StudentPolicy(sys.argv[1], 'cuda'); guard = Guard(); sg = SteerGuard()
env = TeacherEnv(repeat=1, render_camera=True, max_time=150.0)
os.makedirs('runs/trace', exist_ok=True)
for seed in [int(x) for x in sys.argv[2:]]:
    env.reset(seed); pol.reset(); guard.reset(); e=env.env; m=e.metrics; H=[]; off=None; imgs=[]
    while not (m.finished or m.aborted or e.step_count >= e.max_steps-1):
        vs=e.vehicle_state(); rgb=e.camera_image(); mm=seg.predict(rgb)
        st0,sp=pol.act(mm, vs['speed_kmh'], vs['steering_deg']); c,why=guard.cap(mm, vs['speed_kmh'])
        st,sp2,sw=sg.filter_cmd(mm, vs['speed_kmh'], vs['steering_deg'], float(np.clip(st0,-30,30)), min(sp,c))
        e.step([st, sp2]); env._ego_update()
        H.append((round(e.step_count*0.02,1), round(vs['speed_kmh']), round(st0), round(st), round(sp), round(sp2), why+sw, round(env.d,2), int(e._on_road()), round(m.result()['progress'],1)))
        imgs.append(rgb); imgs = imgs[-200:]
        if off is None and not e._on_road(): off=len(H); snap=list(imgs)
    print(seed, m.result()['termination_reason'], 'hw', round(float(e.half_width),2))
    if off:
        for h in H[off-150:off+20:10]: print('  ', h)
        for k in (-150, -100, -50, -1):
            cv2.imwrite(f'runs/trace/{seed}_{k}.png', cv2.cvtColor(snap[k], cv2.COLOR_RGB2BGR))
