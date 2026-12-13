import sys, cProfile, pstats
sys.path.insert(0,'rl')
from teacher_env import TeacherEnv
env = TeacherEnv()
env.reset(5)
cProfile.run('for i in range(5): env.reset(10+i)', 'rl/prof.out')
pstats.Stats('rl/prof.out').sort_stats('cumtime').print_stats(18)
