"""Steering guard that remembers vehicles after they leave the camera view.

The camera cannot see the ground closer than a few metres, so a vehicle being passed disappears about 0.3 s before
the rear of the car has cleared it. Its last seen contact points are moved by the car's own motion (speed, steering)
and checked together with the visible ones.
"""
import numpy as np
from .guard import SteerGuard, CAM_X, CURV_PER_DEG, DIST

NEAR = CAM_X + float(DIST[179]) + 1.0   # points nearer than this come from memory


class MemorySteerGuard(SteerGuard):
    def __init__(self, keep=0.6, **kw):
        super().__init__(**kw)
        self.keep, self.mem, self.age = keep, np.zeros((0, 2)), np.zeros(0)

    def reset(self):
        super().reset(); self.mem, self.age = np.zeros((0, 2)), np.zeros(0)

    def advance(self, v, steer, dt):
        """move remembered points into the current car frame"""
        if not len(self.mem): return
        th = v * steer * CURV_PER_DEG * dt; c, s = np.cos(th), np.sin(th)
        x, y = self.mem[:, 0] - v * dt, self.mem[:, 1]
        self.mem = np.stack([x * c + y * s, -x * s + y * c], 1); self.age = self.age + dt
        ok = (self.age < self.keep) & (self.mem[:, 0] > -4.0); self.mem, self.age = self.mem[ok], self.age[ok]

    def observe(self, seg, v, steer, dt):
        self.advance(v, steer, dt)
        p = SteerGuard.points(self, seg)
        if p is not None:
            q = p[(p[:, 0] < NEAR + 4.0) & (np.abs(p[:, 1]) < 6.0)][::3]
            if len(q):
                far = self.mem[:, 0] < NEAR          # visible range: the new observation replaces the old one
                self.mem = np.concatenate([self.mem[far], q]); self.age = np.concatenate([self.age[far], np.zeros(len(q))])
        near = self.mem[self.mem[:, 0] < NEAR]
        self.now = near if p is None else (p if not len(near) else np.concatenate([p, near]))
        if not len(self.now): self.now = None

    def points(self, seg):
        return self.now


class GrassRecovery:
    """Slow car with grass right in front of it: steer towards the visible road until it is back on it."""
    ON, OFF, MAX_KMH = 0.5, 0.15, 40.0

    def __init__(self): self.reset()

    def reset(self): self.t, self.active, self.side, self.floor = 0.0, False, 0.0, 0.0

    def command(self, seg, speed_kmh, steer, speed, dt):
        from .guard import GRASS
        low = seg[150:, 90:230]
        grass = np.count_nonzero(low == GRASS) / low.size
        road = (seg[75:] == 2) | (seg[75:] == 3)          # road surface and lane marking
        cols = np.nonzero(road)[1]
        if len(cols) > 150: self.side = float(np.clip((cols.mean() - 160.0) / 160.0, -1, 1))
        if not self.active:
            self.t = self.t + dt if grass > self.ON and speed_kmh < self.MAX_KMH else 0.0
            self.active = self.t > 0.2
        elif grass < self.OFF:
            self.active, self.t = False, 0.0
        self.floor = 0.0
        if not self.active: return steer, speed, ''
        self.t += dt
        if self.t > 1.5: self.floor = 12.0      # 5 s off the road ends the run: keep creeping past a blocking vehicle
        a = 45.0 * self.side if len(cols) > 150 else 30.0 * np.sign(self.side or steer)
        return float(np.clip(a, -30, 30)), 28.0, 'grass'
