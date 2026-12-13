"""Online DAgger on the vectorised simulator: student drives, planner (constant-velocity prediction) labels every decision.

python rl/dagger3.py --name d1 --minutes 60
"""
import argparse, os, sys, time, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'assignment3'))
os.environ.setdefault('GT_SET', 'MARGIN_LONG=0.0')
import numpy as np, torch, torch.nn.functional as F
from vec_rgb import VecRGB, ep_summary, NPRIV
from rlpkg.policy2 import *

AUX = list(range(2, 6)) + list(range(8, 50)) + [122, 123, 124, 125]


class Seg:
    """class maps of all envs -> small group maps on the GPU; runs SegNet for the RGB envs."""
    def __init__(self, V):
        from rlpkg.segnet import SegModel
        self.net = SegModel(os.path.join(HERE, '..', 'assignment3', 'models', 'segnet.pt'), device='cuda', warmup=0, cuda_graph=False).net
        self.V = V; self.lut = torch.tensor(GROUP_OF, dtype=torch.uint8, device='cuda')

    @torch.inference_mode()
    def __call__(self):
        V = self.V; n = V.nrgb
        if n:
            x = torch.from_numpy(V.v['rgb'][:n]).cuda().permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last).half().div_(255.)
            V.v['seg'][:n] = self.net(x).argmax(1).to(torch.uint8).cpu().numpy()
        s = torch.from_numpy(np.ascontiguousarray(V.v['seg'][:, 1::2, 1::2])).cuda()
        return self.lut[s.long()]


class Hist:
    """last max(HIST)+1 group maps per env, restarted at episode starts."""
    def __init__(self, n):
        self.b = torch.zeros(max(HIST) + 1, n, SH, SW, dtype=torch.uint8, device='cuda')

    def push(self, g, first):
        self.b = torch.cat([g[None], self.b[:-1]])
        if first.any(): self.b[:, first] = g[first][None]
        return self.b[list(HIST)].transpose(0, 1)  # (n, H, 90, 160)


def two_hot(x, vals):
    v = torch.tensor(vals, device=x.device)
    x = x.clamp(v[0], v[-1]); k = torch.searchsorted(v, x.contiguous(), right=True).clamp(1, len(vals) - 1)
    w = (x - v[k - 1]) / (v[k] - v[k - 1])
    t = torch.zeros(x.shape + (len(vals),), device=x.device)
    t.scatter_(-1, (k - 1)[..., None], (1 - w)[..., None]); t.scatter_add_(-1, k[..., None], w[..., None])
    return t


def bc_loss(lo, y):
    ls = -(two_hot(y[..., 0], STEER) * lo[..., :NS].float().log_softmax(-1)).sum(-1)
    lv = -(two_hot(y[..., 1], SPEED) * lo[..., NS:].float().log_softmax(-1)).sum(-1)
    return ls.mean(), lv.mean()


def kd_loss(lo, y):
    """KL(teacher distribution || student)"""
    y = y.float(); r = []
    for sl in (slice(0, NS), slice(NS, NS + NV)):
        q = y[..., sl].log_softmax(-1); r.append((q.exp() * (q - lo[..., sl].float().log_softmax(-1))).sum(-1).mean())
    return r


def save(net, path, **kw):
    sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    torch.save(dict(model=sd, width=list(net.width), **kw), path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--minutes', type=float, default=60); ap.add_argument('--init')
    ap.add_argument('--procs', type=int, default=14); ap.add_argument('--k', type=int, default=8); ap.add_argument('--rgb', type=int, default=3)
    ap.add_argument('--guard', type=int, default=1); ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--ring', type=int, default=24000)
    ap.add_argument('--beta-min', type=float, default=6.); ap.add_argument('--seed0', type=int, default=10000); ap.add_argument('--bs', type=int, default=48)
    ap.add_argument('--state', help='state policy (rl/state_rl.py) as teacher instead of the planner'); ap.add_argument('--reg', type=float, default=0.)
    a = ap.parse_args()
    out = os.path.join(HERE, '..', 'runs', a.name); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'log.txt'), 'a', encoding='utf-8')
    def P(*x):
        s = ' '.join(map(str, x)); print(s, flush=True); log.write(s + '\n'); log.flush()
    torch.backends.cudnn.benchmark = True
    V = VecRGB(a.procs, a.k, guard=a.guard, teacher=not a.state, rgb_procs=a.rgb, seed0=a.seed0); n = V.n
    seg, hist = Seg(V), Hist(n)
    if a.state:
        from state_rl import StatePolicy, obs_of
        tea = StatePolicy().cuda().eval(); tea.load_state_dict(torch.load(a.state, weights_only=True)['model'])
    net = Net2(naux=len(AUX)).cuda().to(memory_format=torch.channels_last)
    if a.init: net.load_state_dict(torch.load(a.init, weights_only=True)['model'], strict=False)
    act_net = Net2(naux=len(AUX)).cuda().to(memory_format=torch.channels_last); act_net.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    T, Pmax = 16, max(HIST)
    N = a.ring // n * n  # ring of chunks; each = T + Pmax group maps packed to 4 bit
    ring = dict(g=torch.zeros(N, T + Pmax, SH, SW // 2, dtype=torch.uint8, device='cuda'), sc=torch.zeros(N, T, 4, device='cuda'),
                y=torch.zeros(N, T, NS + NV if a.state else 2, device='cuda', dtype=torch.float16 if a.state else torch.float32), aux=torch.zeros(N, T, len(AUX), device='cuda'), first=torch.zeros(N, T, device='cuda'),
                ep=torch.zeros(N, T, dtype=torch.long, device='cuda'), h=torch.zeros(N, HID, device='cuda'))
    pack = lambda g: g[..., ::2] | (g[..., 1::2] << 4)
    def unpack(p): return torch.stack([p & 15, p >> 4], -1).flatten(-2)
    ptr = size = 0
    h = torch.zeros(1, n, HID, device='cuda'); since = torch.zeros(n, dtype=torch.long, device='cuda')
    hidx = torch.tensor(HIST, device='cuda')
    rng = np.random.default_rng(1); useT = np.ones(n, bool); samp = np.arange(n) % 4 == 0
    E = []; t0 = tl = time.time(); it = dec = 0; L = []; total = a.minutes * 60
    scaler_dtype = torch.bfloat16
    while time.time() - t0 < total:
        prefix = hist.b[:Pmax].flip(0).clone()   # older -> newer maps before this chunk
        h0 = h[0].clone(); C = dict(g=[], sc=[], y=[], aux=[], first=[], ep=[])
        for t in range(T):
            g = seg(); first = torch.from_numpy(V.v['first'].copy()).cuda().bool()
            G = hist.push(g, first); sc = torch.from_numpy(V.v['scal'].copy()).cuda(); y = torch.from_numpy(V.v['label'].copy()).cuda() if not a.state else None
            if a.state:
                with torch.no_grad(): tl_ = tea.logits(obs_of(V))
                V.v['label'][:] = decode(tl_).cpu().numpy(); y = torch.cat([tl_[:, :NS].log_softmax(-1), tl_[:, NS:].log_softmax(-1)], -1).clamp(min=-60.)
            since = torch.where(first, 0, since + 1)
            with torch.inference_mode(), torch.autocast('cuda', scaler_dtype):
                h = h * (~first)[None, :, None]
                lo, h, _ = act_net.step(G, sc, h)
            h = h.float().clone(); lo = lo.float()
            u = decode(lo)
            if samp.any():
                k1 = torch.distributions.Categorical(logits=lo[:, :NS]).sample(); k2 = torch.distributions.Categorical(logits=lo[:, NS:]).sample()
                w = torch.from_numpy(samp).cuda()
                u = torch.where(w[:, None], torch.stack([grid(STEER, 'cuda')[k1], grid(SPEED, 'cuda')[k2]], -1), u)
            u = u.cpu().numpy()
            beta = max(0., 1. - (time.time() - t0) / 60. / a.beta_min) if not a.init else 0.
            if dec // n % 25 == 0: useT = rng.random(n) < beta
            V.v['act'][:] = np.where(useT[:, None], V.v['label'], u)
            for k_, x in (('g', pack(g)), ('sc', sc), ('y', y), ('aux', torch.from_numpy(V.v['priv'][:, AUX].copy()).cuda()), ('first', first.float()), ('ep', since)): C[k_].append(x)
            V.send()
            if size >= 2 * n:   # learn while the simulators run
                frac = (time.time() - t0) / total
                for pg in opt.param_groups: pg['lr'] = a.lr * min(1., it / 500) * (.5 + .5 * math.cos(math.pi * min(frac, 1.))) + 1e-6
                i = torch.randint(0, size, (a.bs,), device='cuda')
                gg = unpack(ring['g'][i])                                     # B, T+P, 90, 160
                tt = torch.arange(T, device='cuda')[None, :, None]
                back = torch.minimum(hidx[None, None], ring['ep'][i][..., None])  # do not look past the episode start
                gi = gg[torch.arange(a.bs, device='cuda')[:, None, None], Pmax + tt - back]   # B,T,H,90,160
                with torch.autocast('cuda', scaler_dtype):
                    lo, o, _ = net.sequence(gi.transpose(0, 1), ring['sc'][i].transpose(0, 1), ring['h'][i][None], ring['first'][i].T)
                    au = net.aux(o)
                ls, lv = (kd_loss if a.state else bc_loss)(lo, ring['y'][i].transpose(0, 1)); la = F.smooth_l1_loss(au.float(), ring['aux'][i].transpose(0, 1))
                loss = ls + lv + 2. * la
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
                it += 1
                if it % 20 == 0: L.append([ls.item(), lv.item(), la.item()])
                if it % 50 == 0: act_net.load_state_dict(net.state_dict())
            V.recv(); dec += n
        j = slice(ptr, ptr + n)
        ring['g'][j] = torch.cat([pack(prefix), torch.stack(C['g'])]).transpose(0, 1); ring['h'][j] = h0
        for k_ in ('sc', 'y', 'aux', 'first', 'ep'): ring[k_][j] = torch.stack(C[k_]).transpose(0, 1)
        ptr = (ptr + n) % N; size = max(size, ptr if ptr else N)
        E += V.episodes()
        if time.time() - tl > 120:
            P(f'{(time.time() - t0) / 60:.0f}m dec {dec / 1e6:.2f}M it {it} {dec / (time.time() - t0):.0f}/s beta {beta:.2f} loss {np.round(np.mean(L, 0), 3) if L else ""}', ep_summary(E)); E = []; L = []; tl = time.time()
            save(net, os.path.join(out, 'last.pt'))
    save(net, os.path.join(out, 'last.pt')); P('done'); V.close()
