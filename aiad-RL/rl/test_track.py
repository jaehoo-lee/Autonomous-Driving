import sys; sys.path.insert(0,'rl')
import numpy as np
from teacher_env import TeacherEnv
for a0, v in [(1,100),(-1,100),(1,60)]:
    env = TeacherEnv()
    o = env.reset(11); e=env.env
    for b in e._obstacles: e.world.DestroyBody(b)
    e._obstacles=[]; e._prepare_traffic=lambda:None; e._finish_traffic=lambda:None
    dmax=0
    while True:
        sig=o[-3:]
        vv = v if not (sig[0] and sig[2] and sig[1]*50<25) else 10
        o,r,d,to,info = env.step([a0, vv/50-1]); dmax=max(dmax,abs(o[2]))
        if d or to: break
    print(a0, v, info, 'max|d|/hw', round(dmax,2))
