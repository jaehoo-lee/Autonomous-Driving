import sys; sys.path.insert(0,'rl')
import numpy as np, collections
from dagger import load_teacher
from teacher_env import TeacherEnv
pol = load_teacher(sys.argv[1])
env = TeacherEnv()
C=collections.Counter()
for seed in range(6000000, 6000000+int(sys.argv[2])):
    o = env.reset(seed); hist=[]
    while True:
        a = pol(o); o,r,d,to,info = env.step(a)
        hist.append((env.env.step_count*0.02, o[0]*100, a[0], o[-3], o[-2]*50, o[-1]))
        if d or to: break
    why=info.get('why'); C[why]+=1
    if why in ('offroad','crash','stop_timeout','red'):
        print(seed, why, 't=%.1f prog=%.0f'%(info['t'],info['prog']), 'last:', [tuple(round(float(x),2) for x in h) for h in hist[-4:]])
    else: print(seed, why, info.get('lap'))
print(C)
