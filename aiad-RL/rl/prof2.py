import sys, cProfile, pstats
sys.path.insert(0,'rl')
import numpy as np
from teacher_env import TeacherEnv
env = TeacherEnv(); env.reset(5)
def go():
    for i in range(1500):
        o,r,d,to,_=env.step(np.array([0.3*np.sin(i/20), 0.0]))
        if d or to: env.reset()
cProfile.run('go()', 'rl/prof.out')
pstats.Stats('rl/prof.out').sort_stats('tottime').print_stats(12)
