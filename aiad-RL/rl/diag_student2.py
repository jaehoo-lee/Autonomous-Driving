import sys, os; sys.dont_write_bytecode=True
sys.path.insert(0,'rl'); sys.path.insert(0,'assignment3')
os.environ['RL_TL_STEPS']='8000'
import numpy as np
from teacher_env import TeacherEnv, wrap
from rlpkg.segnet import SegModel
from rlpkg.student import StudentPolicy
from rlpkg.guard import Guard, SteerGuard; sg=SteerGuard()
seg = SegModel('assignment3/models/segnet.pt', device='cuda', warmup=3)
pol = StudentPolicy(sys.argv[1], 'cuda'); guard = Guard()
env = TeacherEnv(repeat=1, render_camera=True, max_time=150.0)
for seed in range(int(sys.argv[2]), int(sys.argv[3])):
    env.reset(seed); pol.reset(); guard.reset(); e=env.env; m=e.metrics; nev=0; H=[]
    while not (m.finished or m.aborted or e.step_count >= e.max_steps-1):
        vs=e.vehicle_state(); mm=seg.predict(e.camera_image())
        st,sp=pol.act(mm, vs['speed_kmh'], vs['steering_deg']); c,why=guard.cap(mm, vs['speed_kmh'])
        st,c,sw=sg.filter_cmd(mm, vs['speed_kmh'], vs['steering_deg'], float(np.clip(st,-30,30)), c); why=why+sw; e.step([st, min(sp,c)]); env._ego_update(); H.append((round(vs['speed_kmh']), round(st), round(sp), round(c), why, round(env.d,2)))
        if len(m.events)>nev:
            ev=m.events[-1]; nev=len(m.events)
            if ev['kind']!='collision': print(seed, ev); continue
            i=int(ev['object_id'].split(':')[0].split('_')[1]); tl=e._traffic_timeline; k=e.step_count; ob=e.scenario['obstacles'][i]
            dsr=wrap(tl.travel[k,i]%env.cl.L-env.s, env.cl.L)
            print(seed, 't=%.1f'%(k*0.02), ob['vehicle_type'], 'ds=%.1f lat=%.2f latv=%.2f egod=%.2f'%(dsr, tl.lateral[k,i], (tl.lateral[k,i]-tl.lateral[k-25,i])/0.5, env.d), H[-50::10])
    print(seed, m.result()['termination_reason'], m.result()['lap_time'])
