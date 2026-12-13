import sys; sys.path.insert(0,'rl')
from dagger import load_teacher
from teacher_env import TeacherEnv
pol=load_teacher(sys.argv[1]); env=TeacherEnv()
for seed in range(6000000,6000008):
    o=env.reset(seed)
    while True:
        o,r,d,to,info=env.step(pol(o))
        if d or to: break
    print(seed, info.get('why'), round(info['t'],1), round(info['prog']))
