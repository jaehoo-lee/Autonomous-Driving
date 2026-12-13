import sys; sys.path.insert(0,'rl')
from dagger import load_teacher
from teacher_env import TeacherEnv
pol=load_teacher(sys.argv[1])
for ps in [False, True]:
    env=TeacherEnv(path_shield=ps); env.crash_pen=0; out=[]
    for seed in range(6000000,6000016):
        o=env.reset(seed); m=env.env.metrics
        while not (m.finished or m.aborted or env.env.step_count>=env.env.max_steps-2):
            o,r,d,to,info=env.step(pol(o))
        rr=m.result(); out.append((rr['lap_time'], rr['collision_count']))
    fin=[x[0] for x in out if x[0]]
    print(ps, len(fin), sum(x[1] for x in out), sum(fin)/len(fin))
