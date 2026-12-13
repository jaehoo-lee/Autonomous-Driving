"""DAgger: distill the privileged teacher into the camera-only student.

python rl/dagger.py --name s1 --teacher runs/t1/best.pt --rounds 6 --frames 60000 --workers 8
"""
import argparse
import glob
import os
import sys
import time
import multiprocessing as mp

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
A3 = os.path.join(HERE, '..', 'assignment3')
sys.path.insert(0, HERE)
sys.path.insert(0, A3)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


def load_teacher(path):
    import torch
    from ppo import ActorCritic
    from teacher_env import OBS_DIM
    ck = torch.load(path, map_location='cpu', weights_only=False)
    ac = ActorCritic(OBS_DIM)
    ac.load_state_dict(ck['model'])
    ac.eval()
    mean, var = ck['norm']['mean'], ck['norm']['var']

    def act(o):
        x = np.clip((o - mean) / np.sqrt(var + 1e-8), -8, 8).astype(np.float32)
        with torch.no_grad():
            return np.clip(ac.pi(torch.from_numpy(x)[None])[0].numpy(), -1, 1)
    return act


def collect(job):
    idx, rnd, beta, nframes, teacher_path, student_path, out_dir, seed0 = job
    import torch
    torch.set_num_threads(1)
    from teacher_env import TeacherEnv
    from rlpkg.segnet import SegModel
    from rlpkg.student import StudentPolicy, small
    teacher = load_teacher(teacher_path)
    seg = SegModel(os.path.join(A3, 'models', 'segnet.pt'), device='cuda', warmup=3)
    student = StudentPolicy(student_path, 'cuda') if student_path else None
    from rlpkg.guard import Guard
    guard = Guard()
    env = TeacherEnv(repeat=1, render_camera=True, seed_base=seed0)
    rng = np.random.default_rng(seed0)
    got = 0
    k = 0
    stats = []
    while got < nframes:
        o = env.reset()
        if student:
            student.reset()
        guard.reset()
        S, SC, Y = [], [], []
        # beta: probability the teacher drives this frame (switch in 1 s blocks so recoveries are seen)
        use_t = True
        while True:
            if (env.env.step_count % 50) == 0:
                use_t = (student is None) or (rng.random() < beta)
            rgb = env.env.camera_image()
            m = seg.predict(rgb)
            vs = env.env.vehicle_state()
            ta = teacher(o)
            st_t, sp_t = env.command(ta)
            y = np.array([st_t / 30.0, sp_t / 50.0 - 1.0], np.float32)
            S.append(small(m))
            SC.append([vs['speed_kmh'] / 100.0, vs['steering_deg'] / 30.0])
            Y.append(y)
            gcap = guard.cap(m, vs['speed_kmh'])[0]
            if student is not None:
                sa = student.act(m, vs['speed_kmh'], vs['steering_deg'])
            if use_t:
                cmd = (st_t, sp_t)
            else:
                cmd = (sa[0], min(sa[1], gcap))
            o, r, done, timeout, info = env.step(ta, raw_cmd=cmd)
            if done or timeout:
                break
        n = len(S)
        got += n
        np.savez(os.path.join(out_dir, f'r{rnd:02d}_w{idx:02d}_e{k:04d}.npz'), seg=np.stack(S),
                 scal=np.array(SC, np.float32), y=np.array(Y, np.float32))
        stats.append((info.get('why'), info.get('lap'), info.get('prog'), n))
        k += 1
    return stats


class Data:
    def __init__(self, files, hist=None):
        from rlpkg.student import HIST
        self.H = hist or HIST
        segs, scal, y, idx = [], [], [], []
        off = 0
        for f in files:
            z = np.load(f)
            n = len(z['y'])
            segs.append(z['seg']); scal.append(z['scal']); y.append(z['y'])
            # index of each frame and the start of its episode
            idx.append(np.stack([np.arange(n) + off, np.full(n, off)], 1))
            off += n
        self.seg = np.concatenate(segs)
        self.scal = np.concatenate(scal)
        self.y = np.concatenate(y)
        self.idx = np.concatenate(idx)

    def batch(self, rows):
        i = self.idx[rows, 0][:, None]
        st = self.idx[rows, 1][:, None]
        hist = np.maximum(i - np.array(self.H)[None], st)
        return self.seg[hist], self.scal[rows], self.y[rows]


def train(files, out, init=None, epochs=4, bs=256, lr=3e-4, log=print, hist=None):
    import torch
    from rlpkg.student import StudentNet
    dev = torch.device('cuda')
    from rlpkg.student import HIST
    if init:
        ck0 = torch.load(init, weights_only=False)
        hist = tuple(ck0.get('hist', HIST))
    hist = tuple(hist or HIST)
    data = Data(files, hist)
    net = StudentNet(hist=hist).to(dev)
    if init:
        net.load_state_dict(ck0['model'])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    N = len(data.y)
    steps = epochs * N // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    w = torch.tensor([1.0, 0.5], device=dev)
    t0 = time.time()
    tot = 0
    for it in range(steps):
        rows = np.random.randint(0, N, bs)
        s, sc, y = data.batch(rows)
        s = torch.from_numpy(s).to(dev, non_blocking=True)
        sc = torch.from_numpy(sc).to(dev)
        y = torch.from_numpy(y).to(dev)
        p = net(s, sc)
        loss = ((p - y) ** 2 * w).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item()
        if (it + 1) % 1000 == 0:
            log(f'  train {it+1}/{steps} loss {tot/1000:.4f} {time.time()-t0:.0f}s')
            tot = 0
    torch.save(dict(model=net.state_dict(), hist=hist), out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--teacher', required=True)
    ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--frames', type=int, default=60000, help='frames per round (all workers)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--start-round', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--max-files-frames', type=int, default=400000)
    ap.add_argument('--hist', default=None)
    ap.add_argument('--init', default=None)
    args = ap.parse_args()
    out = os.path.join(HERE, '..', 'runs', args.name)
    ddir = os.path.join(out, 'data')
    os.makedirs(ddir, exist_ok=True)
    logf = open(os.path.join(out, 'log.txt'), 'a', encoding='utf-8')

    def P(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + '\n'); logf.flush()

    betas = [1.0, 0.5, 0.3, 0.15, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0]
    ctx = mp.get_context('spawn')
    student = args.init or (os.path.join(out, f'student_r{args.start_round - 1:02d}.pt') if args.start_round > 0 else None)
    hist = tuple(int(x) for x in args.hist.split(',')) if args.hist else None
    for rnd in range(args.start_round, args.rounds):
        beta = betas[min(rnd, len(betas) - 1)]
        t0 = time.time()
        jobs = [(i, rnd, beta, args.frames // args.workers, args.teacher, student, ddir,
                 rnd * 1000 + i + 7) for i in range(args.workers)]
        with ctx.Pool(args.workers) as pool:
            res = pool.map(collect, jobs)
        eps = [e for r in res for e in r]
        laps = [e[1] for e in eps if e[1]]
        from collections import Counter
        P(f'round {rnd} beta {beta} eps {len(eps)} fin {len(laps)} lap {np.mean(laps) if laps else 0:.1f} '
          f'why {dict(Counter(e[0] for e in eps))} prog {np.mean([e[2] for e in eps]):.0f} collect {time.time()-t0:.0f}s')
        files = sorted(glob.glob(os.path.join(ddir, '*.npz')))
        # keep newest data within memory budget
        sizes = []
        keep = []
        tot = 0
        for f in reversed(files):
            n = int(os.path.getsize(f) / (90 * 160 + 16))
            if tot + n > args.max_files_frames:
                break
            keep.append(f); tot += n
        P(f'  training on {len(keep)} files ~{tot} frames')
        student = train(keep, os.path.join(out, f'student_r{rnd:02d}.pt'), init=student, epochs=args.epochs, log=P, hist=hist)


if __name__ == '__main__':
    main()
