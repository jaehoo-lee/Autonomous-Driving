"""Camera + speed + steering -> command. Shared by controller.py and the local evaluator (no env/ import)."""
import os
from pathlib import Path
import numpy as np
from .segnet import SegModel
from .policy2 import Policy2, REPEAT
from .guard2 import GuardStack


class Driver:
    def __init__(self, root, device='auto', guard=None, **kw):
        m = Path(root) / 'models'
        self.seg = SegModel(m / 'segnet.pt', device=device, **kw)
        self.pol = Policy2(m / 'policy2.pt', self.seg.device)
        self.guard = GuardStack(mode=int(os.environ.get('A3_GUARD', 2)) if guard is None else guard)
        blank = np.zeros((180, 320, 3), np.uint8)
        for _ in range(10): self.pol.act(self.seg.predict(blank), 0., 0.)
        self.reset()

    def reset(self):
        self.pol.reset(); self.guard.reset(); self.last = None; self.cmd = (0., 0.)

    def act(self, rgb, speed_kmh, steer_deg, step):
        """New command every REPEAT simulator frames; in between (and for repeated frames) the last one is returned."""
        if self.last is not None and step - self.last < REPEAT:
            return self.cmd
        n = REPEAT if self.last is None else step - self.last
        self.last = step
        s = self.seg.predict(rgb)
        a, v = self.pol.act(s, speed_kmh, steer_deg)
        a, v, _ = self.guard.command(s, speed_kmh, steer_deg, a, v, n)
        self.cmd = (float(np.clip(a, -30, 30)), float(np.clip(v, 0, 100)))
        return self.cmd
