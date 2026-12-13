import sys, time, os
sys.dont_write_bytecode=True
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'assignment3', 'env'))
from assignment3_sim import FinalDrivingEnv
env = FinalDrivingEnv(render_camera=False, max_steps=3000)
t=time.time(); env.reset(seed=123); print('reset', time.time()-t)
t=time.time(); env.reset(seed=124); print('reset2', time.time()-t)
t=time.time()
for i in range(1000):
    obs,r,term,trunc,info = env.step([0.0, 20.0])
    if term or trunc: break
print('steps', i+1, 'per sec', (i+1)/(time.time()-t))
print(env.scenario['obstacles'][0].keys())
print(env.scenario['signals'][0].keys())
print(env._traffic_timeline.travel.shape, hasattr(env._traffic_timeline,'lateral'))
