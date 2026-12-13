import sys, time, math
sys.path.insert(0,'rl')
import numpy as np
from teacher_env import TeacherEnv, PREVIEW, OBS_DIM
env = TeacherEnv()
for seed in [11,12]:
    o = env.reset(seed)
    print('obsdim', o.shape, OBS_DIM)
    t=time.time(); n=0; R=0
    while True:
        fx = o[8+4]*60; ry = o[8+len(PREVIEW)+4]*20  # point at 12m
        steer = math.degrees(math.atan2(2*3.24*ry, fx*fx+ry*ry))
        o,r,d,to,info = env.step([np.clip(steer/30,-1,1), 40/50-1])
        R+=r; n+=1
        if d or to: break
    print(seed, info, 'R',round(R,1), 'steps/s', n*2/(time.time()-t))
