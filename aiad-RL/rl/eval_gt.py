"""eval GT teacher (no camera). python rl/eval_gt.py --cv 1 --n 32"""
import sys, os, argparse, multiprocessing as mp
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np

def run(job):
    seeds, cv, sets = job
    from gtteacher import GTTeacher
    from autodrive.v2 import config as C
    for k, v in sets: setattr(C, k, type(getattr(C, k))(v))
    from assignment3_sim import FinalDrivingEnv
    env = FinalDrivingEnv(render_camera=False, max_steps=7500)
    out = []
    for seed in seeds:
        env.reset(seed=seed); t = GTTeacher(env, cv=cv)
        while True:
            _, _, term, trunc, info = env.step(list(t.command()))
            if term or trunc: break
        r = env.metrics.result()
        out.append((seed, r['lap_time'], r['collision_count'], r['traffic_violations'], round(r['lane_reward'], 1), r['termination_reason']))
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=32); ap.add_argument('--w', type=int, default=14)
    ap.add_argument('--base', type=int, default=6000000); ap.add_argument('--cv', type=int, default=0); ap.add_argument('--set', action='append', default=[])
    a = ap.parse_args()
    sets = [tuple(x.split('=')) for x in a.set]
    seeds = [a.base + i for i in range(a.n)]
    with mp.get_context('spawn').Pool(a.w) as p:
        res = sorted(x for r in p.map(run, [(seeds[i::a.w], bool(a.cv), sets) for i in range(a.w)]) for x in r)
    for r in res:
        if r[2] or r[3] or r[4] < 99.99 or not r[1]: print(*r)
    fin = [r for r in res if r[1]]; clean = [r for r in fin if r[2] == 0 and r[3] == 0 and r[4] >= 99.99]
    print(f'cv={a.cv} set={a.set} fin {len(fin)}/{len(res)} clean {len(clean)} mean {np.mean([r[1] for r in fin]):.2f} median {np.median([r[1] for r in fin]):.2f} '
          f'coll {sum(r[2] for r in res)} red {sum(r[3] for r in res)}')
