import sys, os; sys.dont_write_bytecode=True
sys.path.insert(0,'rl'); sys.path.insert(0,'assignment3'); os.environ['RL_TL_STEPS']='8000'
import numpy as np, cv2
from teacher_env import TeacherEnv, wrap
from rlpkg.segnet import SegModel
from rlpkg.student import StudentPolicy
from rlpkg.guard import Guard, SteerGuard, RED, GREEN, STOP
from assignment3_sim import signal_is_red
seg = SegModel('assignment3/models/segnet.pt', device='cuda', warmup=3)
pol = StudentPolicy(sys.argv[1], 'cuda'); guard = Guard(); sg = SteerGuard()
env = TeacherEnv(repeat=1, render_camera=True, max_time=150.0)
os.makedirs('runs/trace', exist_ok=True)
for seed in [int(x) for x in sys.argv[2:]]:
    env.reset(seed); pol.reset(); guard.reset(); e=env.env; m=e.metrics; H=[]
    sig=e.scenario['signals'][0]
    while not (m.finished or m.aborted or e.step_count >= e.max_steps-1):
        vs=e.vehicle_state(); rgb=e.camera_image(); mm=seg.predict(rgb)
        st0,sp=pol.act(mm, vs['speed_kmh'], vs['steering_deg']); c,why=guard.cap(mm, vs['speed_kmh'])
        st,sp2,sw=sg.filter_cmd(mm, vs['speed_kmh'], vs['steering_deg'], float(np.clip(st0,-30,30)), min(sp,c))
        e.step([st, sp2]); env._ego_update()
        dstop = wrap(sig['stop_s'] - env.s, env.cl.L)
        H.append((round(e.step_count*0.02,1), round(vs['speed_kmh']), round(sp), round(c), why+sw, round(dstop,1), int(signal_is_red(sig, e.step_count)),
                  int((mm[:110]==RED).sum()), int((mm[:110]==GREEN).sum()), int((mm[63:]==STOP).sum()), round(guard.last_stop or -1,1)))
        if m.aborted and len(H)%1==0: cv2.imwrite(f'runs/trace/stop_{seed}.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    print(seed, m.result()["termination_reason"]); vi=[i for i,ev in enumerate(m.events)]; print([ev for ev in m.events if ev["kind"]!="collision"])
    k=[i for i,h in enumerate(H) if 0<h[5]<40]; [print("  ",H[i]) for i in k[::12]]
