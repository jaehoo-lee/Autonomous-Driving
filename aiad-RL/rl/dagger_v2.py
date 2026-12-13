"""DAgger with the v2 GT planner as teacher (labels = planner command).

python rl/dagger_v2.py --name g1 --rounds 8 --frames 120000 --workers 12 [--init runs/s3/student_r09.pt]
"""
import argparse
import glob
import os
import sys
import time
import multiprocessing as mp
from collections import Counter

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
A3 = os.path.join(HERE, '..', 'assignment3')
sys.path.insert(0, HERE)
sys.path.insert(0, A3)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


def collect(job):
    idx, rnd, beta, nframes, student_path, out_dir, seed0, use_guard = job
    import torch
    torch.set_num_threads(1)
    from gtteacher import GTTeacher
    from assignment3_sim import FinalDrivingEnv
    from rlpkg.segnet import SegModel
    from rlpkg.student import StudentPolicy, small
    from rlpkg.guard import Guard
    seg = SegModel(os.path.join(A3, 'models', 'segnet.pt'), device='cuda', warmup=3)
    student = StudentPolicy(student_path, 'cuda') if student_path else None
    guard = Guard()
    from rlpkg.guard import SteerGuard
    sg = SteerGuard() if use_guard >= 2 else None
    env = FinalDrivingEnv(render_camera=True, max_steps=6000)
    rng = np.random.default_rng(seed0)
    got, k, stats = 0, 0, []
    while got < nframes:
        while True:
            seed = int(rng.integers(100_000_000, 2_000_000_000))
            try:
                env.reset(seed=seed)
                break
            except ValueError:
                pass
        teacher = GTTeacher(env)
        if student:
            student.reset()
        guard.reset()
        if sg is not None:
            sg.reset()
        S, SC, Y = [], [], []
        use_t, info = True, {}
        while True:
            if env.step_count % 50 == 0:
                use_t = (student is None) or (rng.random() < beta)
            m = seg.predict(env.camera_image())
            vs = env.vehicle_state()
            st_t, sp_t = teacher.command()
            S.append(small(m))
            SC.append([vs['speed_kmh'] / 100.0, vs['steering_deg'] / 30.0])
            Y.append([st_t / 30.0, sp_t / 50.0 - 1.0])
            if student is not None:
                sa = student.act(m, vs['speed_kmh'], vs['steering_deg'])
            if use_t:
                cmd = [st_t, sp_t]
            else:
                sp = sa[1]
                if use_guard:
                    sp = min(sp, guard.cap(m, vs['speed_kmh'], vs['steering_deg'])[0])
                st = float(np.clip(sa[0], -30, 30))
                if sg is not None:
                    st, sp, _ = sg.filter_cmd(m, vs['speed_kmh'], vs['steering_deg'], st, sp)
                cmd = [st, sp]
            _, _, term, trunc, info = env.step(cmd)
            if term or trunc:
                break
        n = len(S)
        got += n
        np.savez(os.path.join(out_dir, f'r{rnd:02d}_w{idx:02d}_e{k:04d}.npz'), seg=np.stack(S),
                 scal=np.array(SC, np.float32), y=np.array(Y, np.float32))
        stats.append((info.get('termination_reason'), info.get('lap_time'), info.get('progress', 0.0),
                      info.get('collision_count', 0), info.get('traffic_violations', 0), n))
        k += 1
    return stats


def main():
    from dagger import train
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--rounds', type=int, default=8)
    ap.add_argument('--frames', type=int, default=120000)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--start-round', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--max-files-frames', type=int, default=600000)
    ap.add_argument('--hist', default=None)
    ap.add_argument('--init', default=None)
    ap.add_argument('--betas', default='1,.5,.3,.15,.05,0')
    ap.add_argument('--guard', type=int, default=1)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--data-from', default=None, help='also train on this data dir')
    args = ap.parse_args()
    out = os.path.join(HERE, '..', 'runs', args.name)
    ddir = os.path.join(out, 'data')
    os.makedirs(ddir, exist_ok=True)
    logf = open(os.path.join(out, 'log.txt'), 'a', encoding='utf-8')

    def P(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + '\n'); logf.flush()

    betas = [float(x) for x in args.betas.split(',')]
    ctx = mp.get_context('spawn')
    student = args.init or (os.path.join(out, f'student_r{args.start_round - 1:02d}.pt') if args.start_round > 0 else None)
    hist = tuple(int(x) for x in args.hist.split(',')) if args.hist else None
    for rnd in range(args.start_round, args.rounds):
        beta = betas[min(rnd, len(betas) - 1)]
        if student is None:
            beta = 1.0
        t0 = time.time()
        jobs = [(i, rnd, beta, args.frames // args.workers, student, ddir, rnd * 1000 + i + 77, args.guard)
                for i in range(args.workers)]
        with ctx.Pool(args.workers) as pool:
            res = pool.map(collect, jobs)
        eps = [e for r in res for e in r]
        laps = [e[1] for e in eps if e[1]]
        P(f'round {rnd} beta {beta} eps {len(eps)} fin {len(laps)} lap {np.mean(laps) if laps else 0:.1f} '
          f'coll {sum(e[3] for e in eps)} viol {sum(e[4] for e in eps)} why {dict(Counter(e[0] for e in eps))} '
          f'prog {np.mean([e[2] for e in eps]):.1f} collect {time.time()-t0:.0f}s')
        files = sorted(glob.glob(os.path.join(ddir, '*.npz')))
        if args.data_from:
            files = sorted(glob.glob(os.path.join(args.data_from, 'r09_*.npz')) + glob.glob(os.path.join(args.data_from, 'r08_*.npz'))) + files
        keep, tot = [], 0
        for f in reversed(files):
            n = int(os.path.getsize(f) / (90 * 160 + 16))
            if tot + n > args.max_files_frames:
                break
            keep.append(f); tot += n
        P(f'  training on {len(keep)} files ~{tot} frames')
        student = train(keep, os.path.join(out, f'student_r{rnd:02d}.pt'), init=student, epochs=args.epochs, log=P, hist=hist, lr=args.lr)


if __name__ == '__main__':
    main()
