"""Minimal multiprocess PPO for the privileged teacher.

python rl/ppo.py --name t1 --workers 12 --steps 20000000
"""
import argparse
import collections
import json
import os
import sys
import time
import multiprocessing as mp

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


def worker(remote, idx, kwargs, k):
    from teacher_env import TeacherEnv
    envs = [TeacherEnv(seed_base=1000 + idx * 16 + j, **kwargs) for j in range(k)]
    while True:
        cmd, data = remote.recv()
        if cmd == 'step':
            res = []
            for env, a in zip(envs, data):
                ob2, r, done, timeout, info = env.step(a)
                ep = final = None
                if done or timeout:
                    ep = dict(info, seed=env.seed)
                    final = ob2
                    ob2 = env.reset()
                res.append((ob2, r, done, timeout, final, ep))
            remote.send(res)
        elif cmd == 'reset':
            remote.send([env.reset() for env in envs])
        elif cmd == 'close':
            break


class VecEnv:
    def __init__(self, n, kwargs, k=1):
        ctx = mp.get_context('spawn')
        self.k = k
        self.remotes, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, i, kwargs, k), daemon=True)
            p.start()
            self.remotes.append(a)
            self.procs.append(p)
        self.n = n * k

    def reset(self):
        for r in self.remotes:
            r.send(('reset', None))
        return np.stack([o for r in self.remotes for o in r.recv()])

    def step(self, actions):
        for i, r in enumerate(self.remotes):
            r.send(('step', actions[i * self.k:(i + 1) * self.k]))
        out = [x for r in self.remotes for x in r.recv()]
        obs, rew, done, timeout, final, eps = zip(*out)
        return np.stack(obs), np.array(rew, np.float32), np.array(done), np.array(timeout), final, eps


import torch
import torch.nn as nn


class RunningNorm:
    def __init__(self, dim):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -8, 8)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim=2, hidden=256):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                nn.Linear(hidden, act_dim))
        self.v = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                               nn.Linear(hidden, 1))
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.7))
        nn.init.orthogonal_(self.pi[-1].weight, 0.01)
        nn.init.zeros_(self.pi[-1].bias)

    def dist(self, x):
        mu = self.pi(x)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--per', type=int, default=4)
    ap.add_argument('--steps', type=float, default=2e7)
    ap.add_argument('--T', type=int, default=256)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--mb', type=int, default=2048)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--ent', type=float, default=0.0)
    ap.add_argument('--resume', default=None)
    ap.add_argument('--env', default='{}', help='json kwargs for TeacherEnv')
    args = ap.parse_args()

    out = os.path.join(HERE, '..', 'runs', args.name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'log.txt'), 'a', encoding='utf-8')

    def P(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()

    kwargs = json.loads(args.env)
    from teacher_env import OBS_DIM
    venv = VecEnv(args.workers, kwargs, args.per)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(2)
    ac = ActorCritic(OBS_DIM).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)
    norm = RunningNorm(OBS_DIM)
    total = 0
    if args.resume:
        ck = torch.load(args.resume, weights_only=False)
        ac.load_state_dict(ck['model'])
        norm.__dict__.update(ck['norm'])
        P('resumed', args.resume)
    P('config', vars(args))

    obs = venv.reset()
    N, T = venv.n, args.T
    recent = collections.deque(maxlen=200)
    t0 = time.time()
    it = 0
    best = -1e9
    while total < args.steps:
        it += 1
        buf_o = np.zeros((T, N, OBS_DIM), np.float32)
        buf_a = np.zeros((T, N, 2), np.float32)
        buf_lp = np.zeros((T, N), np.float32)
        buf_r = np.zeros((T, N), np.float32)
        buf_d = np.zeros((T, N), np.float32)
        buf_v = np.zeros((T + 1, N), np.float32)
        raw = []
        for t in range(T):
            raw.append(obs)
            on = norm(obs).astype(np.float32)
            with torch.no_grad():
                x = torch.as_tensor(on, device=dev)
                d = ac.dist(x)
                a = d.sample()
                lp = d.log_prob(a).sum(-1)
                v = ac.v(x).squeeze(-1)
            a_np = a.cpu().numpy()
            obs2, r, done, timeout, final, eps = venv.step(np.clip(a_np, -1, 1))
            # bootstrap on timeout
            for i in range(N):
                if timeout[i] and final[i] is not None:
                    with torch.no_grad():
                        fv = ac.v(torch.as_tensor(norm(final[i][None]).astype(np.float32), device=dev)).item()
                    r[i] += args.gamma * fv
                if eps[i] is not None:
                    recent.append(eps[i])
            buf_o[t], buf_a[t], buf_lp[t], buf_r[t] = on, a_np, lp.cpu().numpy(), r
            buf_d[t] = (done | timeout).astype(np.float32)
            buf_v[t] = v.cpu().numpy()
            obs = obs2
        with torch.no_grad():
            buf_v[T] = ac.v(torch.as_tensor(norm(obs).astype(np.float32), device=dev)).squeeze(-1).cpu().numpy()
        norm.update(np.concatenate(raw))
        adv = np.zeros((T, N), np.float32)
        last = 0
        for t in reversed(range(T)):
            nonterm = 1.0 - buf_d[t]
            delta = buf_r[t] + args.gamma * buf_v[t + 1] * nonterm - buf_v[t]
            last = delta + args.gamma * args.lam * nonterm * last
            adv[t] = last
        ret = adv + buf_v[:T]
        B = T * N
        fo = torch.as_tensor(buf_o.reshape(B, -1), device=dev)
        fa = torch.as_tensor(buf_a.reshape(B, -1), device=dev)
        flp = torch.as_tensor(buf_lp.reshape(B), device=dev)
        fadv = torch.as_tensor(adv.reshape(B), device=dev)
        fret = torch.as_tensor(ret.reshape(B), device=dev)
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)
        for _ in range(args.epochs):
            perm = torch.randperm(B, device=dev)
            for k in range(0, B, args.mb):
                j = perm[k:k + args.mb]
                d = ac.dist(fo[j])
                lp = d.log_prob(fa[j]).sum(-1)
                ratio = (lp - flp[j]).exp()
                l1 = ratio * fadv[j]
                l2 = ratio.clamp(1 - args.clip, 1 + args.clip) * fadv[j]
                vloss = ((ac.v(fo[j]).squeeze(-1) - fret[j]) ** 2).mean()
                loss = -torch.min(l1, l2).mean() + 0.5 * vloss - args.ent * d.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()
        total += B * 2  # sim steps (repeat=2)
        if it % 5 == 0 and recent:
            whys = collections.Counter(e.get('why') for e in recent)
            laps = [e['lap'] for e in recent if 'lap' in e]
            prog = np.mean([e['prog'] for e in recent])
            sps = total / (time.time() - t0)
            P(f"it {it} simsteps {total/1e6:.2f}M sps {sps:.0f} prog {prog:.0f} fin {len(laps)}/{len(recent)} "
              f"lap {np.mean(laps) if laps else 0:.1f} min {min(laps) if laps else 0:.1f} why {dict(whys)} "
              f"std {ac.log_std.exp().detach().cpu().numpy().round(3)} v {vloss.item():.2f}")
            score = prog + 300 * len(laps) / len(recent)
            ck = dict(model=ac.state_dict(), norm=norm.__dict__, it=it, total=total)
            torch.save(ck, os.path.join(out, 'last.pt'))
            if score > best and len(recent) >= 100:
                best = score
                torch.save(ck, os.path.join(out, 'best.pt'))
        if it % 100 == 0:
            torch.save(dict(model=ac.state_dict(), norm=norm.__dict__, it=it, total=total),
                       os.path.join(out, f'it{it}.pt'))
    for r in venv.remotes:
        r.send(('close', None))


if __name__ == '__main__':
    main()
