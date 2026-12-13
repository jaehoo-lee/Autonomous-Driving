import sys, time, math
sys.path.insert(0,'rl')
import numpy as np
from teacher_env import TeacherEnv, PREVIEW
env = TeacherEnv()
o = env.reset(11)
e=env.env
for b in e._obstacles: e.world.DestroyBody(b)
e._obstacles=[]; e._prepare_traffic=lambda:None; e._finish_traffic=lambda:None
n=0
while True:
    fx = o[8+3]*60; ry = o[8+len(PREVIEW)+3]*20
    steer = math.degrees(math.atan2(2*3.24*ry, fx*fx+ry*ry))
    sig = o[-3:]
    v = 60 if not (sig[0] and sig[2] and sig[1]*50<20) else 5
    o,r,d,to,info = env.step([np.clip(steer/30,-1,1), v/50-1]); n+=1
    if n%250==0: print(info['t'], round(info['prog']), o[2], sig)
    if d or to: break
print(info, e.metrics.result())
