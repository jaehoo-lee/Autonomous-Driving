"""Camera-only driving policy (student). Input: SegNet class maps (history) + speed + steering.

Shipped with the submission. No env/ import, prints nothing to stdout.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HIST = (0, 4, 8, 16)           # frames back (50 Hz)
GROUPS = ((2, 5), (3,), (4,), (6,), (7,), (8,), (1,))  # road+start, lane, stop, vehicle, red, green, grass
NCH = len(GROUPS)
SH, SW = 90, 160


def small(seg):
    """(180,320) class map -> (90,160) uint8 (stride-2 sample)."""
    return np.ascontiguousarray(seg[1::2, 1::2])


_LUT = None


def lut(device):
    global _LUT
    if _LUT is None or _LUT.device != torch.device(device):
        m = torch.zeros(10, NCH)
        for c, g in enumerate(GROUPS):
            for k in g:
                m[k, c] = 1.0
        _LUT = m.to(device)
    return _LUT


def features(segs):
    """segs: uint8 tensor (B, H, 90, 160) -> float (B, H*NCH, 45, 80)."""
    B, H = segs.shape[:2]
    x = lut(segs.device)[segs.long()]            # B,H,90,160,NCH
    x = x.permute(0, 1, 4, 2, 3).reshape(B, H * NCH, SH, SW)
    return F.avg_pool2d(x, 2)


class StudentNet(nn.Module):
    def __init__(self, nscalar=2, hist=HIST, width=1):
        super().__init__()
        self.hist = tuple(hist)
        c = len(self.hist) * NCH
        self.conv = nn.Sequential(
            nn.Conv2d(c, 48, 5, 2, 2), nn.ReLU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(96, 96, 3, 1, 1), nn.ReLU(),
        )  # 45x80 -> 23x40 -> 12x20 -> 6x10
        self.fc = nn.Sequential(nn.Linear(96 * 6 * 10 + nscalar, 512), nn.ReLU(),
                                nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 2))

    def forward(self, segs, scal):
        return self.from_features(features(segs), scal)

    def from_features(self, pooled, scal):
        z = self.conv(pooled).flatten(1)
        return torch.tanh(self.fc(torch.cat([z, scal], 1)))


class StudentPolicy:
    """Stateful wrapper: call reset() then act(seg180x320, speed_kmh, steer_deg) each frame."""

    def __init__(self, weights, device):
        self.device = torch.device(device)
        ck = torch.load(str(weights), map_location='cpu', weights_only=False)
        self.hist = tuple(ck.get('hist', HIST))
        self.net = StudentNet(hist=self.hist).to(self.device).eval()
        self.net.load_state_dict(ck['model'] if 'model' in ck else ck)
        self.reset()

    def reset(self):
        self.buf = None

    def push(self, seg):
        s = small(seg)
        if self.device.type == 'cpu' and hasattr(self, 'net'):
            # Pool the new observation once. Keep the same history indices.
            s = features(torch.from_numpy(s)[None, None])
        if self.buf is None:
            self.buf = [s] * (max(self.hist) + 1)
        else:
            self.buf.pop()
            self.buf.insert(0, s)

    @torch.inference_mode()
    def act(self, seg, speed_kmh, steer_deg):
        self.push(seg)
        if self.device.type == 'cpu':
            pooled = torch.cat([self.buf[h] for h in self.hist], dim=1)
            sc = torch.tensor([[speed_kmh / 100., steer_deg / 30.]], dtype=torch.float32)
            a = self.net.from_features(pooled, sc)[0].numpy()
            return float(a[0] * 30.0), float((a[1] + 1.0) * 50.0)
        stack = np.stack([self.buf[h] for h in self.hist])[None]
        x = torch.from_numpy(stack).to(self.device)
        sc = torch.tensor([[speed_kmh / 100.0, steer_deg / 30.0]], dtype=torch.float32, device=self.device)
        a = self.net(x, sc)[0].float().cpu().numpy()
        return float(a[0] * 30.0), float((a[1] + 1.0) * 50.0)


class EnsemblePolicy(StudentPolicy):
    """Average of several student nets sharing one history buffer (all must use the same hist)."""

    def __init__(self, weights_list, device):
        self.device = torch.device(device)
        self.nets = []
        for w in weights_list:
            ck = torch.load(str(w), map_location='cpu', weights_only=False)
            self.hist = tuple(ck.get('hist', HIST))
            net = StudentNet(hist=self.hist).to(self.device).eval()
            net.load_state_dict(ck['model'] if 'model' in ck else ck)
            self.nets.append(net)
        self.reset()

    @torch.inference_mode()
    def act(self, seg, speed_kmh, steer_deg):
        self.push(seg)
        stack = np.stack([self.buf[h] for h in self.hist])[None]
        x = torch.from_numpy(stack).to(self.device)
        sc = torch.tensor([[speed_kmh / 100.0, steer_deg / 30.0]], dtype=torch.float32, device=self.device)
        a = torch.stack([n(x, sc)[0] for n in self.nets]).mean(0).float().cpu().numpy()
        return float(a[0] * 30.0), float((a[1] + 1.0) * 50.0)
