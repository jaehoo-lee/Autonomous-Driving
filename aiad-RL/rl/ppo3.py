"""PPO fine-tuning of the recurrent camera policy (critic sees simulator state, actor sees only the camera).

reward per decision = metres gained / 27.78 - elapsed time (so the return is minus the time lost against a 100 km/h lap)
minus penalties for collisions, red lights, leaving the road and aborts.
python rl/ppo3.py --name p1 --init runs/d1/last.pt --minutes 240
"""
import argparse, math, os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'assignment3'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from vec_rgb import VecRGB, ep_summary, NPRIV
from rlpkg.policy2 import *
from dagger3 import Seg, Hist, save, AUX


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu', torch.zeros(NPRIV)); self.register_buffer('var', torch.ones(NPRIV)); self.register_buffer('cnt', torch.tensor(1e-3))
        self.f = nn.Sequential(nn.Linear(NPRIV + 4, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 1))

    def update(self, x):
        x = x.reshape(-1, NPRIV); m, v, n = x.mean(0), x.var(0), x.shape[0]; d = m - self.mu; t = self.cnt + n
        self.var = (self.var * self.cnt + v * n + d * d * self.cnt * n / t) / t; self.mu = self.mu + d * n / t; self.cnt = t

    def forward(self, x, sc):
        return self.f(torch.cat([((x - self.mu) / (self.var + 1e-4).sqrt()).clamp(-6, 6), sc], -1))[..., 0] * 10.


def logp_ent(lo, a):
    ls, lv = lo[..., :NS].float().log_softmax(-1), lo[..., NS:].float().log_softmax(-1)
    lp = ls.gather(-1, a[..., :1])[..., 0] + lv.gather(-1, a[..., 1:])[..., 0]
    return lp, -(ls.exp() * ls).sum(-1), -(lv.exp() * lv).sum(-1), ls, lv


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--init', required=True); ap.add_argument('--minutes', type=float, default=240)
    ap.add_argument('--procs', type=int, default=15); ap.add_argument('--k', type=int, default=10); ap.add_argument('--rgb', type=int, default=2)
    ap.add_argument('--guard', type=int, default=1); ap.add_argument('--lr', type=float, default=1.5e-4); ap.add_argument('--T', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--mb', type=int, default=5); ap.add_argument('--gamma', type=float, default=.997)
    ap.add_argument('--lam', type=float, default=.95); ap.add_argument('--clip', type=float, default=.15); ap.add_argument('--ent', type=float, default=2e-3)
    ap.add_argument('--kl', type=float, default=.02); ap.add_argument('--anchor', type=float, default=.02, help='KL weight to the initial policy, decays to 0 over --anchor-min')
    ap.add_argument('--anchor-min', type=float, default=60.); ap.add_argument('--warm', type=int, default=12); ap.add_argument('--seed0', type=int, default=500000)
    ap.add_argument('--sharp', type=float, default=1., help='scale the initial logits (less exploration noise, same argmax)')
    a = ap.parse_args()
    out = os.path.join(HERE, '..', 'runs', a.name); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'log.txt'), 'a', encoding='utf-8')
    def P(*x):
        s = ' '.join(map(str, x)); print(s, flush=True); log.write(s + '\n'); log.flush()
    P(vars(a)); torch.backends.cudnn.benchmark = True; D = 'cuda'; amp = lambda: torch.autocast('cuda', torch.bfloat16)
    V = VecRGB(a.procs, a.k, guard=a.guard, teacher=False, rgb_procs=a.rgb, seed0=a.seed0, max_time=120.); n = V.n
    seg, hist = Seg(V), Hist(n)
    ck = torch.load(a.init, weights_only=True)
    net = Net2(naux=len(AUX), width=tuple(ck['width'])).to(D).to(memory_format=torch.channels_last); net.load_state_dict(ck['model'])
    ref = Net2(naux=len(AUX), width=tuple(ck['width'])).to(D).to(memory_format=torch.channels_last); ref.load_state_dict(ck['model'])
    if a.sharp != 1.:
        with torch.no_grad():
            for m_ in (net, ref): m_.pi[-1].weight.mul_(a.sharp); m_.pi[-1].bias.mul_(a.sharp)
    crit = Critic().to(D)
    if 'critic' in ck: crit.load_state_dict(ck['critic']); a.warm = 0
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5); copt = torch.optim.Adam(crit.parameters(), lr=5e-4, eps=1e-5)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    T, Pm = a.T, max(HIST); hidx = torch.tensor(HIST, device=D); sg, vg = grid(STEER, D), grid(SPEED, D)
    h = torch.zeros(1, n, HID, device=D); since = torch.zeros(n, dtype=torch.long, device=D)
    to = lambda x: torch.from_numpy(x.copy()).to(D)
    K0 = []; E, t0, tl, up, dec, S = [], time.time(), time.time(), 0, 0, []; lr = a.lr; tsave = t0
    g = seg(); first = to(V.v['first']).bool()
    while time.time() - t0 < a.minutes * 60:
        pre = hist.b[:Pm].flip(0).clone(); h0 = h.clone()
        B = {k: [] for k in ('g', 'sc', 'a', 'lp', 'first', 'ep', 'priv', 'r', 'd', 'v')}
        for t in range(T):
            G = hist.push(g, first); sc, pv = to(V.v['scal']), to(V.v['priv'])
            since = torch.where(first, 0, since + 1)
            with torch.no_grad():
                with amp(): lo, h, _ = net.step(G, sc, h * (~first)[None, :, None])
                h = h.float(); lo = lo.float()
                ac = torch.stack([torch.distributions.Categorical(logits=lo[:, :NS]).sample(), torch.distributions.Categorical(logits=lo[:, NS:]).sample()], -1)
                lp = logp_ent(lo, ac)[0]; val = crit(pv, sc)
            V.v['act'][:] = torch.stack([sg[ac[:, 0]], vg[ac[:, 1]]], -1).cpu().numpy()
            V.send(); V.recv()
            for k, x in (('g', g), ('sc', sc), ('a', ac), ('lp', lp), ('first', first.float()), ('ep', since), ('priv', pv), ('v', val), ('r', to(V.v['rew'])), ('d', to(V.v['done']).float())): B[k].append(x)
            g = seg(); first = to(V.v['first']).bool(); dec += n
        B = {k: torch.stack(x) for k, x in B.items()}
        with torch.no_grad():
            nv = crit(to(V.v['priv']), to(V.v['scal'])); adv = torch.zeros_like(B['r']); last = 0.
            for t in reversed(range(T)):
                nd = 1 - B['d'][t]; delta = B['r'][t] + a.gamma * nv * nd - B['v'][t]
                last = delta + a.gamma * a.lam * nd * last; adv[t] = last; nv = B['v'][t]
            ret = adv + B['v']; ad = (adv - adv.mean()) / (adv.std() + 1e-6)
        crit.update(B['priv'])
        allg = torch.cat([pre, B['g']]); back = torch.minimum(hidx[None, None], B['ep'][..., None])
        gi = Pm + torch.arange(T, device=D)[:, None, None] - back
        anchor = a.anchor * max(0., 1 - (time.time() - t0) / 60 / a.anchor_min)
        warm = up < a.warm; kls = []; stop = False; frac = (time.time() - t0) / a.minutes / 60
        lrn = lr * max(1 - frac, .1)
        for pg in opt.param_groups: pg['lr'] = lrn
        for ep in range(a.epochs):
            for i in torch.randperm(n, device=D).chunk(a.mb):
                for _ in range(1):
                    vloss = F.smooth_l1_loss(crit(B['priv'][:, i], B['sc'][:, i]), ret[:, i]); copt.zero_grad(); vloss.backward(); copt.step()
                if warm or stop: continue
                x = allg[gi[:, i], i[None, :, None]]
                with amp(): lo, o, _ = net.sequence(x, B['sc'][:, i], h0[:, i], B['first'][:, i])
                lp, es, ev, ls, lv = logp_ent(lo, B['a'][:, i]); r = (lp - B['lp'][:, i]).exp(); A = ad[:, i]
                pl = -torch.min(r * A, r.clamp(1 - a.clip, 1 + a.clip) * A).mean()
                loss = pl - a.ent * (es + ev).mean()
                with amp(): loss = loss + .5 * F.smooth_l1_loss(net.aux(o).float(), B['priv'][:, i][..., AUX])
                if anchor > 0:
                    with torch.no_grad(), amp(): rl = ref.sequence(x, B['sc'][:, i], h0[:, i] * 0, B['first'][:, i])[0].float()
                    q1, q2 = rl[..., :NS].log_softmax(-1), rl[..., NS:].log_softmax(-1)
                    loss = loss + anchor * ((q1.exp() * (q1 - ls)).sum(-1) + (q2.exp() * (q2 - lv)).sum(-1)).clamp(max=5.).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), .5); opt.step()
                kl = ((r - 1) - r.log()).mean().item(); kls.append(kl)
                if ep == 0 and len(kls) == 1: K0.append(kl)
                S.append([pl.item(), vloss.item(), es.mean().item(), ev.mean().item(), kl, gn.item()])
                if kl > 1.5 * a.kl: stop = True
        if kls:
            m = np.mean(kls); lr = min(max(lr * (1.15 if m < a.kl / 2 else .87 if m > a.kl else 1.), 5e-6), 3e-4)
            with torch.no_grad():
                for k, v in net.state_dict().items(): ema[k].lerp_(v.float(), .03) if v.is_floating_point() else ema[k].copy_(v)
        up += 1; E += V.episodes()
        if time.time() - tl > 180:
            ev_ = float(1 - (ret - B['v']).var() / ret.var())
            P(f'{(time.time() - t0) / 60:.0f}m dec {dec / 1e6:.2f}M up {up} {dec / (time.time() - t0):.0f}/s lr {lrn:.1e} pl/vl/es/ev/kl/gn {np.round(np.mean(S, 0), 4) if S else ""} expl {ev_:.2f} kl0 {np.mean(K0[-20:] or [0]):.5f}', ep_summary(E)); E, S, tl = [], [], time.time()
            save(net, os.path.join(out, 'last.pt'), critic={k: v.cpu() for k, v in crit.state_dict().items()})
            torch.save(dict(model={k: v.cpu() for k, v in ema.items()}, width=list(net.width)), os.path.join(out, 'ema.pt'))
        if time.time() - tsave > 1800:
            tsave = time.time(); torch.save(dict(model={k: v.cpu() for k, v in ema.items()}, width=list(net.width)), os.path.join(out, f'ema_{(time.time() - t0) / 60:.0f}m.pt'))
    save(net, os.path.join(out, 'last.pt'), critic={k: v.cpu() for k, v in crit.state_dict().items()})
    torch.save(dict(model={k: v.cpu() for k, v in ema.items()}, width=list(net.width)), os.path.join(out, 'ema.pt'))
    P('done'); V.close()
