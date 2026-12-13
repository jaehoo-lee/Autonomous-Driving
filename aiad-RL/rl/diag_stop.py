import sys; sys.path.insert(0,'rl')
import numpy as np
from dagger import load_teacher
from teacher_env import TeacherEnv
pol = load_teacher(sys.argv[1]); env = TeacherEnv()
for seed in [int(x) for x in sys.argv[2:]]:
    o = env.reset(seed); H=[]
    while True:
        a = pol(o); cmd = env.command(a); o,r,d,to,info = env.step(a)
        H.append((round(env.env.step_count*0.02,1), round(o[0]*100), round(float(a[0]),2), round((a[1]+1)*50), round(cmd[1]), round(env.d,2), round(float(o[-2])*50,1), o[-1]))
        if d or to: break
    print(seed, info.get('why'), H[-300::25])
