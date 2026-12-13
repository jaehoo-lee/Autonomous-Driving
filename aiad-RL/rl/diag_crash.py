import sys; sys.path.insert(0,'rl')
import numpy as np, collections
from dagger import load_teacher
from teacher_env import TeacherEnv, wrap
pol = load_teacher(sys.argv[1]); env = TeacherEnv()
for seed in range(6000000, 6000000+int(sys.argv[2])):
    o = env.reset(seed); hist=[]
    while True:
        a = pol(o); o,r,d,to,info = env.step(a)
        hist.append((round(env.env.step_count*0.02,2), round(o[0]*100), round(float(a[0]),2), round(env.d,2)))
        if d or to: break
    if info.get('why')=='crash':
        e=env.env; ev=e.metrics.events[-1]; i=int(ev['object_id'].split(':')[0].split('_')[1])
        tl=e._traffic_timeline; k=e.step_count; ob=e.scenario['obstacles'][i]
        dsr=wrap(tl.travel[k,i]%env.cl.L-env.s, env.cl.L)
        print(seed, ob['vehicle_type'], 'aggr' if ob.get('aggressive') else '', 'ds=%.1f lat=%.2f latv=%.2f egod=%.2f hw=%.2f'%(dsr, tl.lateral[k,i], (tl.lateral[k,i]-tl.lateral[k-25,i])/0.5, env.d, e.half_width), hist[-25::6])
    else: print(seed, info.get('why'))
