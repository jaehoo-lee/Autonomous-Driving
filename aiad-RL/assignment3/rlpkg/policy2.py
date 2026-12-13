"""Camera-only recurrent policy. SegNet class maps (now, 0.08 s, 0.24 s ago) + speed/steer/last command -> GRU -> binned steer and speed.

No env/ import, prints nothing to stdout. One decision per REPEAT simulator frames (25 Hz).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPEAT = 2
HIST = (0, 2, 6)                                   # decisions back
GROUP_OF = (0, 7, 1, 2, 3, 1, 4, 5, 6, 0)          # class id -> channel (0 = unused: sky, structure)
NG = 7
SH, SW = 90, 160
STEER = (-30., -26., -22., -18., -15., -12., -9.5, -7.5, -5.8, -4.4, -3.2, -2.2, -1.4, -.7, 0.,
         .7, 1.4, 2.2, 3.2, 4.4, 5.8, 7.5, 9.5, 12., 15., 18., 22., 26., 30.)
SPEED = (0., 2., 4., 6., 8., 10., 12.5, 15., 18., 22., 27., 33., 40., 48., 57., 67., 78., 89., 100.)
NS, NV, HID = len(STEER), len(SPEED), 384


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c, 3, 1, 1), nn.Conv2d(c, c, 3, 1, 1)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)

    def forward(self, x):
        return x + self.b(F.relu(self.a(F.relu(x))))


class Net2(nn.Module):
    def __init__(self, naux=0, width=(48, 96, 160, 192)):
        super().__init__()
        a, b, c, d = width
        self.width = width
        self.conv = nn.Sequential(
            nn.Conv2d(NG * len(HIST), a, 5, 2, 2), nn.ReLU(), nn.Conv2d(a, b, 3, 2, 1), Res(b), nn.ReLU(),
            nn.Conv2d(b, c, 3, 2, 1), Res(c), Res(c), nn.ReLU(), nn.Conv2d(c, d, 3, 2, 1), Res(d), nn.ReLU(), nn.Conv2d(d, 64, 1), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(64 * 6 * 10 + 4, 512), nn.LayerNorm(512), nn.ReLU())
        self.gru = nn.GRU(512, HID)
        self.pi = nn.Sequential(nn.Linear(HID + 512, 384), nn.ReLU(), nn.Linear(384, NS + NV))
        self.aux = nn.Linear(HID, naux) if naux else None
        self.register_buffer('lut', torch.tensor([GROUP_OF], dtype=torch.long)[0], persistent=False)

    def onehot(self, g):
        """group ids uint8 (B, H, 90, 160) (0 = none) -> (B, H*NG, 90, 160)"""
        B, H = g.shape[:2]
        x = g[:, :, None] == torch.arange(1, NG + 1, device=g.device, dtype=torch.uint8)[None, None, :, None, None]
        return x.reshape(B, H * NG, SH, SW).to(self.fc[0].weight.dtype)

    def encode(self, g, scal):
        z = self.conv(self.onehot(g).contiguous(memory_format=torch.channels_last)).flatten(1)
        return self.fc(torch.cat([z, scal], 1))

    def head(self, f, h):
        return self.pi(torch.cat([h, f], -1))

    def step(self, g, scal, h):
        """one time step for a batch. h (1, B, HID)"""
        f = self.encode(g, scal)
        o, h = self.gru(f[None], h)
        return self.head(f, o[0]), h, o[0]

    def sequence(self, g, scal, h, first):
        """g (T,B,H,90,160), first (T,B) = 1 where an episode starts at t"""
        T, B = g.shape[:2]
        f = self.encode(g.flatten(0, 1), scal.flatten(0, 1)).view(T, B, -1)
        cuts = [0] + [t for t in range(1, T) if bool(first[t].any())] + [T]
        out = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            h = h * (1 - first[a].to(h.dtype))[None, :, None]
            o, h = self.gru(f[a:b], h); out.append(o)
        o = torch.cat(out)
        return self.head(f, o), o, h


def grid(x, device): return torch.tensor(x, device=device)


def decode(logits):
    """bin logits -> (steer deg, speed km/h): probability-weighted mean of the best bin and its two neighbours."""
    res = []
    for lo, vals in ((logits[..., :NS], STEER), (logits[..., NS:], SPEED)):
        v = grid(vals, logits.device)
        p = lo.float().softmax(-1)
        k = p.argmax(-1, keepdim=True)
        idx = torch.arange(len(vals), device=logits.device)
        w = p * ((idx - k).abs() <= 1)
        res.append((w * v).sum(-1) / w.sum(-1))
    return torch.stack(res, -1)


class Policy2:
    """reset(); act(seg 180x320, speed, steer) -> (steer, speed), called once per decision (REPEAT frames)."""
    def __init__(self, weights, device):
        self.device = torch.device(device)
        ck = torch.load(str(weights), map_location='cpu', weights_only=True)
        self.net = Net2(width=tuple(ck['width'])).to(self.device).eval()
        self.net.load_state_dict({k: v for k, v in ck['model'].items() if not k.startswith('aux')})
        self.net.to(memory_format=torch.channels_last)
        self.lut = np.array(GROUP_OF, np.uint8)
        self.reset()

    def reset(self):
        self.buf = None; self.prev = (0., 0.)
        self.h = torch.zeros(1, 1, HID, device=self.device)

    @torch.inference_mode()
    def act(self, seg, speed_kmh, steer_deg):
        s = self.lut[seg[1::2, 1::2]]
        self.buf = [s] * (max(HIST) + 1) if self.buf is None else [s] + self.buf[:-1]
        g = torch.from_numpy(np.stack([self.buf[k] for k in HIST])[None]).to(self.device)
        sc = torch.tensor([[speed_kmh / 100., steer_deg / 30., self.prev[0] / 30., self.prev[1] / 100.]], dtype=torch.float32, device=self.device)
        lo, self.h, _ = self.net.step(g, sc, self.h)
        a = decode(lo)[0].cpu().numpy()
        self.prev = (float(a[0]), float(a[1]))
        return self.prev
