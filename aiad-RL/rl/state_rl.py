"""Simulator-state policy for training only: imitates the planner, then improves with PPO (no camera, ~5x faster than RGB).
The result is a faster teacher for the camera policy. Never shipped.

python rl/state_rl.py --name s1 --bc-min 12 --minutes 120
"""
import argparse, math, os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'assignment3'))
os.environ.setdefault('GT_SET', 'MARGIN_LONG=0.0')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from vec_rgb import VecRGB, ep_summary, NPRIV
from rlpkg.policy2 import STEER, SPEED, NS, NV, grid, decode
NOBS = NPRIV + 4 + 2 + 4


class Body(nn.Module):
    """road/ego MLP + shared per-vehicle encoder with attention pooling"""
    def __init__(self, out, w=512):
        super().__init__()
        self.ego = nn.Sequential(nn.Linear(NOBS - 72, w), nn.LayerNorm(w), nn.SiLU())
        self.veh = nn.Sequential(nn.Linear(9 + 8, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.q = nn.Linear(w, 128 * 4); self.slot = nn.Linear(72, 256)
        self.mlp = nn.Sequential(nn.Linear(w + 512 + 256, w), nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 256), nn.SiLU(), nn.Linear(256, out))

    def forward(self, x):
        v = x[..., 50:122].reshape(*x.shape[:-1], 8, 9); o = torch.cat([x[..., :50], x[..., 122:]], -1)
        e = self.ego(o); ctx = torch.cat([v, o[..., None, :8].expand(*v.shape[:-1], 8)], -1); k = self.veh(ctx)
        q = self.q(e).reshape(*e.shape[:-1], 4, 128)
        w = (q @ k.transpose(-1, -2) / 11.3 - 50. * (v[..., None, :, 0] < .5)).softmax(-1)
        return self.mlp(torch.cat([e, (w @ k).flatten(-2), F.silu(self.slot(x[..., 50:122]))], -1))


class StatePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi, self.vf = Body(NS + NV), Body(1)
        self.register_buffer('mu', torch.zeros(NOBS)); self.register_buffer('sd', torch.ones(NOBS))

    def norm(self, x): return ((x - self.mu) / self.sd).clamp(-8, 8)
    def logits(self, x): return self.pi(self.prep(x))
    def value(self, x): return self.vf(self.prep(x))[..., 0] * 10.
    def prep(self, x):
        y = self.norm(x); y = torch.cat([y[..., :50], x[..., 50:122], y[..., 122:]], -1)  # vehicle features are already scaled
        return y


def obs_of(V, dev='cuda'):
    s = V.v['scal']
    return torch.from_numpy(np.concatenate([V.v['priv'], s, np.stack([s[:, 0] - s[:, 3], s[:, 1] - s[:, 2]], 1), V.v['dyn']], 1)).to(dev)


def load_state(net, path):
    """older checkpoints lack the last 4 inputs (slip, yaw rate, wheel angle, acceleration): start them at zero weight"""
    sd = torch.load(path, map_location='cpu', weights_only=True)['model']
    for k, v in net.state_dict().items():
        o = sd[k]
        if o.shape != v.shape:
            n = torch.zeros_like(v.cpu())
            if k == 'sd': n += .4
            n[..., :o.shape[-1]] = o; sd[k] = n
    net.load_state_dict(sd); return net


def lpe(lo, a):
    ls, lv = lo[..., :NS].log_softmax(-1), lo[..., NS:].log_softmax(-1)
    return ls.gather(-1, a[..., :1])[..., 0] + lv.gather(-1, a[..., 1:])[..., 0], -(ls.exp() * ls).sum(-1), -(lv.exp() * lv).sum(-1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--init'); ap.add_argument('--bc-min', type=float, default=12.); ap.add_argument('--minutes', type=float, default=120)
    ap.add_argument('--procs', type=int, default=15); ap.add_argument('--k', type=int, default=24); ap.add_argument('--T', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--epochs', type=int, default=4); ap.add_argument('--mb', type=int, default=4)
    ap.add_argument('--gamma', type=float, default=.997); ap.add_argument('--lam', type=float, default=.95); ap.add_argument('--clip', type=float, default=.15)
    ap.add_argument('--ent', type=float, default=1e-3); ap.add_argument('--kl', type=float, default=.012); ap.add_argument('--sharp', type=float, default=1.5); ap.add_argument('--seed0', type=int, default=900000)
    a = ap.parse_args(); out = os.path.join(HERE, '..', 'runs', a.name); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'log.txt'), 'a', encoding='utf-8')
    def P(*x):
        s = ' '.join(map(str, x)); print(s, flush=True); log.write(s + '\n'); log.flush()
    P(vars(a)); from dagger3 import bc_loss
    net = StatePolicy().cuda(); D = 'cuda'; sg, vg = grid(STEER, D), grid(SPEED, D)
    if a.init: load_state(net, a.init)
    else:   # ---- imitation of the planner, student drives
        V = VecRGB(a.procs, 16, guard=0, teacher=True, blind=True, seed0=a.seed0); n = V.n
        opt = torch.optim.AdamW(net.parameters(), 1e-3); N = 2500; X = torch.zeros(N, n, NOBS, device=D); Y = torch.zeros(N, n, 2, device=D)
        t0 = tl = time.time(); i = 0; E, L = [], []; rng = np.random.default_rng(0)
        while time.time() - t0 < a.bc_min * 60:
            x = obs_of(V); y = torch.from_numpy(V.v['label'].copy()).cuda(); X[i % N] = x; Y[i % N] = y; i += 1
            if i == 400: net.mu.copy_(X[:i].mean((0, 1))); net.sd.copy_(X[:i].std((0, 1)) + .02)
            with torch.no_grad(): u = decode(net.logits(x)).cpu().numpy()
            b = 1. if i < 600 else max(0., 1 - (time.time() - t0) / 60 / (a.bc_min * .3))
            if i % 25 == 0: ut = rng.random(n) < b
            elif i == 1: ut = np.ones(n, bool)
            V.v['act'][:] = np.where(ut[:, None], V.v['label'], u); V.send()
            if i > 400:
                for pg in opt.param_groups: pg['lr'] = 1e-3 * max(.03, 1 - (time.time() - t0) / 60 / a.bc_min)
                for _ in range(4):
                    j, k = torch.randint(0, min(i, N), (4096,), device=D), torch.randint(0, n, (4096,), device=D)
                    ls, lv = bc_loss(net.logits(X[j, k]), Y[j, k]); opt.zero_grad(); (ls + lv).backward(); opt.step()
                L.append([ls.item(), lv.item()])
            V.recv(); E += V.episodes()
            if time.time() - tl > 120: P(f'bc {(time.time() - t0) / 60:.0f}m {i * n / 1e6:.2f}M beta {b:.2f} loss {np.round(np.mean(L, 0), 3)}', ep_summary(E)); E, L, tl = [], [], time.time()
        V.close(); del X, Y
        with torch.no_grad(): net.pi.mlp[-1].weight.mul_(a.sharp); net.pi.mlp[-1].bias.mul_(a.sharp)
        torch.save(dict(model=net.state_dict()), os.path.join(out, 'bc.pt'))
    V = VecRGB(a.procs, a.k, guard=3, teacher=False, blind=True, seed0=a.seed0 + 5000); n = V.n; T = a.T
    po = torch.optim.Adam(net.pi.parameters(), a.lr, eps=1e-5); vo = torch.optim.Adam(net.vf.parameters(), 5e-4, eps=1e-5)
    t0 = tl = ts = time.time(); up = dec = 0; E, S = [], []; lr = a.lr; ema = {k: v.clone() for k, v in net.state_dict().items()}; warm = 25 if a.init else 15
    to = lambda x: torch.from_numpy(x.copy()).to(D)
    while time.time() - t0 < a.minutes * 60:
        B = {k: [] for k in 'x a lp v r d'.split()}
        for t in range(T):
            x = obs_of(V)
            with torch.no_grad():
                lo = net.logits(x); ac = torch.stack([torch.distributions.Categorical(logits=lo[:, :NS]).sample(), torch.distributions.Categorical(logits=lo[:, NS:]).sample()], -1)
                lp = lpe(lo, ac)[0]; v = net.value(x)
            V.v['act'][:] = torch.stack([sg[ac[:, 0]], vg[ac[:, 1]]], -1).cpu().numpy(); V.send(); V.recv(); dec += n
            for k, z in zip('x a lp v r d'.split(), (x, ac, lp, v, to(V.v['rew']), to(V.v['done']).float())): B[k].append(z)
        B = {k: torch.stack(z) for k, z in B.items()}
        with torch.no_grad():
            nv = net.value(obs_of(V)); adv = torch.zeros_like(B['r']); last = 0.
            for t in reversed(range(T)):
                nd = 1 - B['d'][t]; last = B['r'][t] + a.gamma * nv * nd - B['v'][t] + a.gamma * a.lam * nd * last; adv[t] = last; nv = B['v'][t]
            ret = adv + B['v']
        f = {k: z.flatten(0, 1) for k, z in B.items()}; A = adv.flatten(); A = (A - A.mean()) / (A.std() + 1e-6); Rt = ret.flatten(); ks = []; stop = False
        fr = max(1 - (time.time() - t0) / a.minutes / 60, .1)
        for pg in po.param_groups: pg['lr'] = lr * fr
        for ep in range(a.epochs):
            for i in torch.randperm(len(A), device=D).chunk(a.mb):
                vl = F.mse_loss(net.value(f['x'][i]) / 10., Rt[i] / 10.); vo.zero_grad(); vl.backward(); nn.utils.clip_grad_norm_(net.vf.parameters(), 5.); vo.step()
                if up < warm or stop: continue
                lp, es, ev = lpe(net.logits(f['x'][i]), f['a'][i]); lr_ = lp - f['lp'][i]; r = lr_.exp()
                pl = -torch.min(r * A[i], r.clamp(1 - a.clip, 1 + a.clip) * A[i]).mean(); loss = pl - a.ent * (es + ev).mean()
                po.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.pi.parameters(), .5); po.step()
                kl = ((r - 1) - lr_).mean().item(); ks.append(kl); S.append([pl.item(), vl.item(), es.mean().item(), ev.mean().item(), kl])
                stop = kl > 1.5 * a.kl
        if ks: m = np.mean(ks); lr = min(max(lr * (1.1 if m < a.kl / 2 else .9 if m > a.kl else 1.), 1e-5), 1e-3)
        for k, v in net.state_dict().items(): ema[k].lerp_(v, .02)
        up += 1; E += V.episodes()
        if time.time() - tl > 180:
            P(f'{(time.time() - t0) / 60:.0f}m dec {dec / 1e6:.1f}M up {up} {dec / (time.time() - t0):.0f}/s lr {lr * fr:.1e} pl/vl/es/ev/kl {np.round(np.mean(S, 0), 4) if S else ""} expl {float(1 - (ret - B["v"]).var() / ret.var()):.2f}', ep_summary(E)); E, S, tl = [], [], time.time()
            torch.save(dict(model=net.state_dict()), os.path.join(out, 'last.pt')); torch.save(dict(model=ema), os.path.join(out, 'ema.pt'))
        if time.time() - ts > 1800: ts = time.time(); torch.save(dict(model=net.state_dict()), os.path.join(out, f'm{(time.time() - t0) / 60:.0f}.pt'))
    torch.save(dict(model=net.state_dict()), os.path.join(out, 'last.pt')); P('done'); V.close()
