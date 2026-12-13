"""Real-RGB lock-step evaluation of a packaged controller (a folder with rlpkg/ and models/).

python rl/eval_rgb.py assignment3 --base 7000000 --n 32 --w 8 --out runs/eval/x.csv
python rl/eval_rgb.py runs/variants/orig --seeds 60000,9200061
Panda3D camera -> SegNet -> policy -> guard -> physics, one command per frame (= launch.py when latency < 1 frame).
--delay N adds N frames of latency. Simulator truth is used for scoring only.
"""
import argparse, csv, os, sys, time, multiprocessing as mp
sys.dont_write_bytecode = True
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
import numpy as np
COLS = ['seed', 'lap', 'coll', 'red', 'lane', 'why', 'prog', 'weather', 'hw', 't_slow', 't_mid', 't_stop', 'events']


def drive_fn(pkg, device='cuda'):
    """Same calls as <pkg>/controller.py. Returns (reset, act)."""
    sys.path.insert(0, pkg)
    from pathlib import Path
    if (Path(pkg) / 'models' / 'policy2.pt').exists():
        from rlpkg.driver import Driver
        d = Driver(pkg, device=device, warmup=3, benchmark=False); d.k = 0

        def reset2():
            d.reset(); d.k = 0

        def act2(rgb, v, st):
            d.k += 1
            return (*d.act(rgb, v, st, d.k - 1), '')
        return reset2, act2
    from rlpkg.segnet import SegModel
    from rlpkg.student import StudentPolicy, EnsemblePolicy
    from rlpkg.guard import Guard, SteerGuard
    m = Path(pkg) / 'models'
    seg = SegModel(m / 'segnet.pt', device=device, warmup=3, benchmark=False)
    ens = sorted(m.glob('student_e*.pt'))
    pol = EnsemblePolicy(ens, seg.device) if ens else StudentPolicy(m / 'student.pt', seg.device)
    g, sg = Guard(), SteerGuard()

    def reset():
        pol.reset(); g.reset(); sg.reset()

    def act(rgb, v, st):
        s = seg.predict(rgb)
        a, sp = pol.act(s, v, st)
        if hasattr(g, 'command'):
            a, sp, why = g.command(sg, s, v, st, a, sp)
        else:
            sp = min(sp, g.cap(s, v, st)[0])
            a, sp, why = sg.filter_cmd(s, v, st, float(np.clip(a, -30, 30)), sp)
        return float(np.clip(a, -30, 30)), float(np.clip(sp, 0, 100)), why
    return reset, act


def work(pkg, jobs, res, delay, maxt):
    import torch; torch.set_num_threads(1)
    sys.path.insert(0, HERE)
    import teacher_env  # noqa: shortens the traffic table, same trajectories
    from assignment3_sim import FinalDrivingEnv
    reset, act = drive_fn(pkg)
    env = FinalDrivingEnv(render_camera=True, max_steps=int(maxt * 50))
    while True:
        seed = jobs.get()
        if seed is None:
            return
        try:
            env.reset(seed=seed)
        except ValueError:
            res.put((seed, None)); continue
        reset(); m = env.metrics; q = [[0., 0.]] * delay; V = []; done = False
        while not done:
            vs = env.vehicle_state()
            a, sp, _ = act(env.camera_image(), vs['speed_kmh'], vs['steering_deg'])
            q.append([a, sp]); V.append(vs['speed_kmh'])
            _, _, t1, t2, r = env.step(q.pop(0))
            done = t1 or t2
        V = np.array(V)
        ev = ';'.join(f"{e['kind'][:4]}@{e['time']:.1f}" for e in m.events)
        res.put((seed, [seed, r['lap_time'], r['collision_count'], r['traffic_violations'], round(r['lane_reward'], 2),
                 r['termination_reason'], round(r['progress'], 1), env.scenario['weather'], round(env.half_width, 2),
                 round(float((V < 20).sum() * .02), 1), round(float(((V >= 20) & (V < 80)).sum() * .02), 1), round(float((V < 2).sum() * .02), 1), ev]))


def summary(rows, name=''):
    fin = [r for r in rows if r[1]]
    cl = [r for r in fin if r[2] == 0 and r[3] == 0 and r[4] >= 99.99]
    f = lambda x: float(np.mean(x)) if len(x) else 0.
    return (f'{name} fin {len(fin)}/{len(rows)} clean {len(cl)} lap {f([r[1] for r in fin]):.2f} med {np.median([r[1] for r in fin]) if fin else 0:.2f} '
            f'best {min([r[1] for r in fin], default=0):.2f} coll {sum(r[2] for r in rows)} red {sum(r[3] for r in rows)} '
            f'lane {f([r[4] for r in rows]):.2f} slow {f([r[9] for r in rows]):.1f}s mid {f([r[10] for r in rows]):.1f}s')


def evaluate(pkg, seeds, w=8, delay=0, maxt=140., out=None, verbose=False):
    ctx = mp.get_context('spawn'); jobs, res = ctx.Queue(), ctx.Queue()
    for s in list(seeds) + [None] * w:
        jobs.put(s)
    ps = [ctx.Process(target=work, args=(os.path.abspath(pkg), jobs, res, delay, maxt), daemon=True) for _ in range(w)]
    [p.start() for p in ps]
    rows, got = [], 0
    while got < len(seeds):
        try:
            s, r = res.get(timeout=20)
        except Exception:
            if not any(p.is_alive() for p in ps):
                raise RuntimeError('workers died')
            continue
        got += 1
        if r:
            rows.append(r)
            if verbose: print(*r, flush=True)
    [p.join(10) for p in ps]
    rows.sort()
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, 'w', newline='') as f:
            c = csv.writer(f); c.writerow(COLS); c.writerows(rows)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('pkg'); ap.add_argument('--base', type=int, default=7000000); ap.add_argument('--n', type=int, default=16)
    ap.add_argument('--seeds'); ap.add_argument('--w', type=int, default=8); ap.add_argument('--delay', type=int, default=0)
    ap.add_argument('--out'); ap.add_argument('-q', action='store_true')
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(',')] if a.seeds else [a.base + i for i in range(a.n)]
    t = time.time()
    rows = evaluate(a.pkg, seeds, a.w, a.delay, out=a.out, verbose=not a.q)
    print(summary(rows, a.pkg), f'[{time.time() - t:.0f}s]', flush=True)
