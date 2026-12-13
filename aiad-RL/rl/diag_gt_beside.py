import sys, os, multiprocessing as mp; sys.dont_write_bytecode = True
sys.path.insert(0, 'rl')
import numpy as np
from collections import Counter

def run(job):
    seeds, sets = job
    from gtteacher import GTTeacher
    from autodrive.v2 import config as C
    for k, v in sets: setattr(C, k, type(getattr(C, k))(v))
    from assignment3_sim import FinalDrivingEnv
    env = FinalDrivingEnv(render_camera=False, max_steps=7500)
    out = {'free': [], 'beside': [], 'ahead': []}; rs = {'free': Counter(), 'beside': Counter(), 'ahead': Counter()}; laps = []
    for seed in seeds:
        env.reset(seed=seed); T = GTTeacher(env)
        while True:
            t = env.step_count * 0.02
            cmd = T.command(); v = env.vehicle_state()['speed_kmh']
            es, d = T.ctx.ego_s, T.d; beside = ahead = False
            for tr in T.tracks_all:
                sr, sf, lo, hi = tr.now(t)
                gap = max(lo - (d + 1.38), (d - 1.38) - hi)
                if sf > es - 2.4 and sr < es + 8.0 and 0.2 < gap < 2.5: beside = True
                if sr > es and sr < es + 25 and gap <= 0.2: ahead = True
            cls = 'ahead' if ahead else ('beside' if beside else 'free')
            if v > 20: out[cls].append((v, cmd[1])); rs[cls][T.reason.split('+')[0]] += 1
            _, _, term, trunc, info = env.step(list(cmd))
            if term or trunc: break
        if info.get('lap_time'): laps.append(info['lap_time'])
    return out, rs, laps

if __name__ == '__main__':
    sets = [tuple(x.split('=')) for x in sys.argv[2:]]
    seeds = [7000000 + i for i in range(int(sys.argv[1]))]; w = 14
    with mp.get_context('spawn').Pool(w) as p:
        res = p.map(run, [(seeds[i::w], sets) for i in range(w)])
    print('set', sets, 'laps', sum(len(r[2]) for r in res), 'mean %.2f' % np.mean([l for r in res for l in r[2]]))
    for cls in ('free', 'beside', 'ahead'):
        a = np.array([x for r in res for x in r[0][cls]]); rc = Counter()
        for r in res: rc.update(r[1][cls])
        tot = sum(rc.values())
        print(cls, len(a), 'v %.1f cmd %.1f' % tuple(a.mean(0)), {k: round(v / tot, 2) for k, v in rc.most_common(6)})
