import sys; sys.path.insert(0,'rl')
import numpy as np, collections
from dagger import load_teacher
from teacher_env import TeacherEnv
pol = load_teacher(sys.argv[1]); env = TeacherEnv()
T=collections.Counter(); laps=[]
for seed in range(6000000, 6000000+int(sys.argv[2])):
    o=env.reset(seed)
    while True:
        a=pol(o); pv=(a[1]+1)*50; cap=env.speed_cap(a[0]); fl=env.floor
        v=o[0]*100
        if v>=95: k='full'
        elif cap<pv-3 and cap<95: k='shield_sig' if env.floor>0 or (o[-3] and o[-1] and o[-2]*50<120) else 'shield_veh'
        else: k='policy_slow'
        T[k]+=0.04*(1-v/100)  # time lost vs 100km/h approx
        o,r,d,to,info=env.step(a)
        if d or to: break
    laps.append(info.get('lap'))
print({k:round(v/len(laps),2) for k,v in T.items()}, laps)
