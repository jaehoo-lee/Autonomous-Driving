"""Guards with a frame counter that does not assume one call per simulator frame.

mode 1: red-signal stop only. mode 2: signal + vehicle gap + steering guard (the original stack).
mode 3: mode 2 with a steering guard that remembers vehicles beside the car.
"""
import numpy as np
from .guard import Guard, SteerGuard
from .guard3 import MemorySteerGuard, GrassRecovery


class SignalGuard(Guard):
    """Guard.cap with elapsed frames `n` for its timers."""
    def __init__(self, **kw):
        super().__init__(**kw)

    def capn(self, seg, v, st, n=1):
        z, q = self.in_zone, self.quiet
        out = self.cap(seg, v, st)
        if n > 1:  # cap() advanced its timers by one frame
            if z is not None and self.in_zone is not None: self.in_zone += n - 1
            if self.quiet > q: self.quiet += n - 1
        return out


class GuardStack:
    def __init__(self, mode=1, green_frames=162, a_sig=30.0, sig_margin=2.0):
        self.mode = mode
        self.g = SignalGuard(vehicle=mode >= 2, green_frames=green_frames, a_sig=a_sig, sig_margin=sig_margin)
        self.s = MemorySteerGuard(margin_lat=0.6) if mode == 3 else SteerGuard() if mode == 2 else None
        self.r = GrassRecovery() if mode >= 2 else None

    def reset(self):
        self.g.reset()
        if self.s: self.s.reset(); self.r.reset()

    def command(self, seg, v, st, steer, speed, n=1):
        cap, why = self.g.capn(seg, v, st, n)
        steer = min(30., max(-30., float(steer))); speed = min(speed, cap)
        if self.r is not None:
            steer, speed, back = self.r.command(seg, v, steer, speed, 0.02 * n); speed = min(speed, cap)
        if self.s is not None:
            if self.mode == 3: self.s.observe(seg, v / 3.6, st, 0.02 * n)
            h = self.s.held
            steer, speed, act = self.s.filter_cmd(seg, v, st, steer, speed)
            if self.s.held > h: self.s.held += n - 1
            speed = max(speed, self.r.floor)
            if why == 'sig': speed = min(speed, cap)
            return steer, speed, act or back or why
        return steer, speed, why
