"""where the student loses time: per-frame 0.02*(1-v/100) attributed to the active limiter."""
import sys, os, multiprocessing as mp; sys.dont_write_bytecode = True
sys.path.insert(0, 'rl'); sys.path.insert(0, 'assignment3'); os.environ['RL_TL_STEPS'] = '8000'
import numpy as np
from collections import Counter

def run(job):
    ck, seeds = job
    import torch; torch.set_num_threads(1)
    from teacher_env import TeacherEnv
    from rlpkg.segnet import SegModel
    from rlpkg.student import StudentPolicy
    from rlpkg.guard import Guard, SteerGuard
    seg = SegModel('assignment3/models/segnet.pt', device='cuda', warmup=3)
    pol = StudentPolicy(ck, 'cuda'); guard = Guard(); sg = SteerGuard()
    env = TeacherEnv(repeat=1, render_camera=True, max_time=150.0)
    lost = Counter(); laps = []
    for seed in seeds:
        env.reset(seed); pol.reset(); guard.reset(); sg.reset(); e = env.env; m = e.metrics
        while not (m.finished or m.aborted or e.step_count >= e.max_steps - 1):
            vs = e.vehicle_state(); mm = seg.predict(e.camera_image())
            st, sp0 = pol.act(mm, vs['speed_kmh'], vs['steering_deg'])
            c, why = guard.cap(mm, vs['speed_kmh'], vs['steering_deg'])
            sp = min(sp0, c)
            st, sp, sw = sg.filter_cmd(mm, vs['speed_kmh'], vs['steering_deg'], float(np.clip(st, -30, 30)), sp)
            key = ('stop:' + sw) if (sw == 'block' and sp == 0) else (sw if sw in ('release', 'creep') else (why if c < sp0 else 'student'))
            lost[key] += 0.02 * max(0.0, 1 - vs['speed_kmh'] / 100)
            e.step([float(np.clip(st, -30, 30)), float(np.clip(sp, 0, 100))])
        if m.finished: laps.append(m.result()['lap_time'])
    return lost, laps

if __name__ == '__main__':
    ck, base, n, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), 14
    seeds = [base + i for i in range(n)]
    with mp.get_context('spawn').Pool(w) as p:
        res = p.map(run, [(ck, seeds[i::w]) for i in range(w)])
    tot = Counter(); laps = []
    for l, la in res: tot.update(l); laps += la
    print('laps', len(laps), 'mean %.2f' % np.mean(laps))
    print('lost per lap (s):', {k: round(v / len(seeds), 2) for k, v in tot.most_common()})
