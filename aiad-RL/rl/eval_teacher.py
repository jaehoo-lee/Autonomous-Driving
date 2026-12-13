"""deterministic teacher eval on fixed seeds (does not terminate on crash: real metrics)."""
import sys, json, argparse, multiprocessing as mp
sys.path.insert(0, 'rl')
import numpy as np

def run(job):
    path, seed, kw = job
    from dagger import load_teacher
    from teacher_env import TeacherEnv
    pol = load_teacher(path)
    env = TeacherEnv(**kw)
    env.crash_pen = env.off_pen = env.red_pen = 0
    o = env.reset(seed)
    m = env.env.metrics
    # real rules: keep driving after crash/offroad, end only on sim termination
    while True:
        a = pol(o)
        o, r, done, to, info = env.step(a)
        if m.finished or m.aborted or env.env.step_count >= env.env.max_steps - 2:
            break
    res = m.result()
    return seed, res['lap_time'], res['collision_count'], res['traffic_violations'], round(res['lane_reward'], 1), res['termination_reason'], round(res['progress'],1)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('ck'); ap.add_argument('--n', type=int, default=32); ap.add_argument('--w', type=int, default=8)
    a = ap.parse_args()
    seeds = [6000000 + i for i in range(a.n)]
    with mp.get_context('spawn').Pool(a.w) as p:
        res = p.map(run, [(a.ck, s, dict(max_time=120.0)) for s in seeds])
    for r in res: print(*r)
    fin = [r for r in res if r[1]]
    clean = [r for r in fin if r[2] == 0 and r[3] == 0 and r[4] >= 99.99]
    print(f'finished {len(fin)}/{len(res)} clean {len(clean)} mean lap {np.mean([r[1] for r in fin]) if fin else 0:.2f} '
          f'clean lap {np.mean([r[1] for r in clean]) if clean else 0:.2f} best clean {min([r[1] for r in clean]) if clean else 0:.2f} '
          f'coll {sum(r[2] for r in res)} red {sum(r[3] for r in res)}')
