"""Guards with a frame counter that does not assume one call per simulator frame.

mode 1: red-signal stop only. mode 2: signal + vehicle gap + steering guard (the original stack).
"""
import numpy as np
from .guard import Guard, SteerGuard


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
    def __init__(self, mode=1, green_frames=152, a_sig=30.0, sig_margin=1.2):
        self.mode = mode
        self.g = SignalGuard(vehicle=mode >= 2, green_frames=green_frames, a_sig=a_sig, sig_margin=sig_margin)
        self.s = SteerGuard() if mode >= 2 else None

    def reset(self):
        self.g.reset()
        if self.s: self.s.reset()

    def command(self, seg, v, st, steer, speed, n=1):
        cap, why = self.g.capn(seg, v, st, n)
        steer = min(30., max(-30., float(steer))); speed = min(speed, cap)
        if self.s is not None:
            h = self.s.held
            steer, speed, act = self.s.filter_cmd(seg, v, st, steer, speed)
            if self.s.held > h: self.s.held += n - 1
            if why == 'sig': speed = min(speed, cap)
            return steer, speed, act or why
        return steer, speed, why
