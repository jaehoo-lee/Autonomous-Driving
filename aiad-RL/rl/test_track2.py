import sys; sys.path.insert(0,'rl')
from teacher_env import TeacherEnv
for look in [(0.45,7,16),(0.32,6,13),(0.25,5,10)]:
  for a0 in [0, 0.8, -0.8]:
    res=[]
    for seed in [11,12,13,14]:
        env = TeacherEnv(look=look, shield=False); o=env.reset(seed); e=env.env
        for b in e._obstacles: e.world.DestroyBody(b)
        e._obstacles=[]; e._prepare_traffic=lambda:None; e._finish_traffic=lambda:None
        e.scenario['signals'][0]['stop_s'] = -1000
        while True:
            o,r,d,to,info = env.step([a0, 1])
            if d or to: break
        res.append(info.get('lap') or info['why'])
    print(look, a0, res)
