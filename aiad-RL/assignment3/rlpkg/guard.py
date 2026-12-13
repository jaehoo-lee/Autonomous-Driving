"""Camera-side safety guard (same rules as the teacher's shield, measured from the SegNet map).

- red signal: arrive at the stop line no faster than sqrt(2*a*d)
- vehicle straight ahead in our corridor: no rear-ending
Only uses the class map; prints nothing.
"""
import math
import numpy as np

STOP, VEH, RED, GREEN, GRASS = 4, 6, 7, 8, 1
FY, CY, CX = 190.7, 90.0, 160.0
H_CAM, PITCH = 1.5, math.radians(8.0)
CAM_TO_FRONT = 1.4

ROWS = np.arange(180)
_ang = PITCH + np.arctan((ROWS - CY) / FY)
DIST = np.where(_ang > 0.01, H_CAM / np.tan(np.maximum(_ang, 0.01)), np.inf)  # ground distance per row (camera)


class Guard:
    def __init__(self, signal=True, vehicle=True, a_sig=2.6, sig_margin=0.9, corridor=1.75, a_veh=30.0, green_frames=175, arc=True):
        self.signal, self.vehicle = signal, vehicle
        self.a_sig, self.sig_margin, self.corridor, self.a_veh = a_sig, sig_margin, corridor, a_veh
        self.green_frames = green_frames
        self.arc = arc
        self.reset()

    def reset(self):
        self.left_recent = self.right_recent = 0
        self.red_seen = 0
        self.last_stop = None
        self.latched = False
        self.quiet = 0
        self.in_zone = None
        self.done = False

    def command(self, shield, seg, speed_kmh, steer_deg, steer, speed):
        """Preserve a signal stop even when the obstacle escape timer expires."""
        # A passing vehicle can leave the FOV before our rear clears it.
        # Remember the near side for 16 observations (0.32 s at 50 Hz).
        self.left_recent = (16 if np.count_nonzero(seg[120:, :44] == VEH) > 30
                            else max(0, self.left_recent - 1))
        self.right_recent = (16 if np.count_nonzero(seg[120:, -44:] == VEH) > 30
                             else max(0, self.right_recent - 1))
        if speed_kmh < 15 and abs(steer_deg) > 10:
            if self.left_recent and not self.right_recent:
                steer = max(steer, -14.)
            if self.right_recent and not self.left_recent:
                steer = min(steer, 14.)
        # Only strengthen an acceleration already requested by the student.
        # The lower image covers nearby traffic. Both safety caps run afterwards.
        if (abs(steer) < 4.0 and abs(steer_deg) < 4.0
                and speed > speed_kmh + 3.0 and not self.latched
                and not (seg[80:] == VEH).any()):
            speed = max(speed, min(speed_kmh + 15.0, 100.0))
        cap, reason = self.cap(seg, speed_kmh, steer_deg)
        steer = min(30.0, max(-30.0, float(steer)))
        steer, speed, action = shield.filter_cmd(
            seg, speed_kmh, steer_deg, steer, min(speed, cap))
        if reason == 'sig':
            speed = min(speed, cap)
        return steer, speed, action

    def cap(self, seg, speed_kmh, steer_deg=0.0):
        cap = 100.0
        why = ''
        if self.signal:
            red = int(np.count_nonzero(seg[:110] == RED))
            green = int(np.count_nonzero(seg[:110] == GREEN))
            if red > 12 and green < red:
                self.red_seen += 1
                self.quiet = 0
            else:
                self.red_seen = 0
                if green > 12:
                    self.latched = False
            if self.red_seen >= 2 and not self.done:
                self.latched = True
            if self.latched:
                counts = np.count_nonzero(seg[63:] == STOP, axis=1)
                rows = np.nonzero(counts >= 25)[0]
                if red <= 12 and len(rows) == 0:
                    self.quiet += 1
                    if self.quiet > 200 and (self.last_stop is None or self.last_stop > 3.0):
                        self.latched = False
                if self.in_zone is not None:
                    self.in_zone += 1
                    if self.in_zone > self.green_frames:   # signal turns green 3 s after entering 15 m
                        self.latched = False
                        self.done = True
                if len(rows):
                    r = int(rows.max()) + 63
                    d = DIST[r] - CAM_TO_FRONT + 0.35
                    self.last_stop = d
                    if d < 14.0 and self.in_zone is None:
                        self.in_zone = 0
                elif self.last_stop is not None and self.last_stop < 3.0:
                    d = 0.0            # line went under the bumper view while red: hold
                else:
                    d = None
                if d is not None and d < 60:
                    v = math.sqrt(2 * self.a_sig * max(d - self.sig_margin, 0.0)) * 3.6
                    if v < cap:
                        cap, why = v, 'sig'
            else:
                self.last_stop = None
        if self.vehicle:
            sub = seg[70:] == VEH
            if sub.any():
                cols = np.nonzero(sub.any(axis=0))[0]
                bottom = 179 - np.argmax(sub[::-1, cols], axis=0)  # bottom-most vehicle row per column
                dist = DIST[bottom]
                lat = (cols - CX) * dist / FY
                if self.arc:
                    # lateral offset from the arc we are already turning on (curvature from current steer)
                    x = dist + CAM_X
                    lat = lat - steer_deg * CURV_PER_DEG * x * x / 2.0
                m = np.abs(lat) < self.corridor
                if m.any():
                    gap = float(dist[m].min()) - CAM_TO_FRONT
                    v = (1.2 + math.sqrt(2 * self.a_veh * max(gap - 1.5, 0.0))) * 3.6
                    if v < cap:
                        cap, why = v, 'veh'
        return cap, why


CURV_PER_DEG = 1.0 / 240.0
STEER_RATE = 112.5             # command deg/s
CAM_X = 1.2                    # camera ahead of car centre
FRONT_X, REAR_X, HALF_W = 2.6, -2.4, 1.38


class SteerGuard:
    """Roll the commanded steer forward ~T s; if the car body would sweep a visible vehicle
    contact point, pick the nearest steer that does not (or report blocked)."""

    def __init__(self, T=1.0, dt=0.05, margin_lat=0.25, margin_lon=0.4, cands=np.arange(-30, 31, 3.0), max_shift=12.0, slow_kmh=-1.0, stop_t=0.7, road=True, edge_half=1.5, road_kmh=25.0, release=2.0):
        self.max_shift = max_shift
        self.road, self.edge_half, self.road_kmh = road, edge_half, road_kmh
        self.slow_kmh, self.stop_t, self.block_t = slow_kmh, stop_t, np.inf
        self.release, self.held = release, 0
        self.T, self.dt, self.ml, self.mo = T, dt, margin_lat, margin_lon
        self.cands = cands

    def points(self, seg):
        sub = seg[66:] == VEH
        if not sub.any():
            return None
        cols = np.nonzero(sub.any(axis=0))[0]
        bottom = 179 - np.argmax(sub[::-1, cols], axis=0)
        dist = DIST[bottom]
        ok = np.isfinite(dist) & (dist < 25.0)
        if not ok.any():
            return None
        cols, dist = cols[ok], dist[ok]
        return np.stack([CAM_X + dist, (cols - CX) * dist / FY], 1)

    def hits(self, pts, v, steer_now, cmds):
        """cmds (K,) -> earliest hit time per cmd (inf if none)."""
        # Constant targets with a steering slew limit. Integrate all time
        # steps at once, preserving the original turn-then-move order.
        v = max(v, 2.0)
        n = int(round(self.T / self.dt))
        steps = np.arange(1, n + 1, dtype=float)[:, None]
        reach = steps * (STEER_RATE * self.dt)
        st = np.clip(cmds, steer_now - reach, steer_now + reach)
        th = np.cumsum(v * st * CURV_PER_DEG * self.dt, axis=0)
        c, s = np.cos(th), np.sin(th)
        x = np.cumsum(v * c * self.dt, axis=0)
        y = np.cumsum(v * s * self.dt, axis=0)
        self.poses = list(zip(x[4::5], y[4::5], c[4::5], s[4::5]))
        if pts is None:
            return np.full(len(cmds), np.inf)
        dx = pts[:, 0] - x[..., None]
        dy = pts[:, 1] - y[..., None]
        lx = dx * c[..., None] + dy * s[..., None]
        ly = -dx * s[..., None] + dy * c[..., None]
        inside = ((lx < FRONT_X + self.mo) & (lx > REAR_X)
                  & (np.abs(ly) < HALF_W + self.ml)).any(axis=2)
        return np.where(inside.any(axis=0), (inside.argmax(axis=0) + 1) * self.dt, np.inf)

    def offroad(self, seg):
        """per candidate of the last hits() call: True if a wheel would leave the visible road."""
        bad = None
        for x, y, c, s in self.poses:
            for fx in (FRONT_X - 0.6,):
                for side in (-self.edge_half, self.edge_half):
                    gx = x + fx * c - side * s - CAM_X
                    gy = y + fx * s + side * c
                    ok = gx > 4.0
                    ang = np.arctan(H_CAM / np.maximum(gx, 0.1)) - PITCH
                    row = np.round(CY + FY * np.tan(ang)).astype(int)
                    col = np.round(CX + FY * gy / np.maximum(gx, 0.1)).astype(int)
                    vis = ok & (row >= 0) & (row < 180) & (col >= 0) & (col < 320)
                    cls = seg[np.clip(row, 0, 179), np.clip(col, 0, 319)]
                    b = (vis & (cls == GRASS)).astype(int)
                    bad = b if bad is None else (bad + b)
        self.off_count = bad
        return bad > 0

    def filter(self, seg, speed_kmh, steer_now, steer_cmd):
        v = speed_kmh / 3.6
        cands = np.append(self.cands, steer_cmd)
        if self.road and speed_kmh < self.road_kmh:
            self.hits(None, max(v, 4.0), steer_now, cands)
            off = self.offroad(seg)
        else:
            off = np.zeros(len(cands), bool)
        pts = self.points(seg)
        if pts is None:
            h = np.full(len(cands), np.inf)
        else:
            # Most commands are already clear. Only evaluate alternatives
            # when the requested steering would hit a vehicle or leave the road.
            if not off[-1] and np.isinf(self.hits(pts, v, steer_now, cands[-1:])[0]):
                return steer_cmd, ''
            h = self.hits(pts, v, steer_now, cands)
        if np.isinf(h[-1]) and not off[-1]:
            return steer_cmd, ''
        shift = self.max_shift if speed_kmh > self.slow_kmh else 60.0
        free = np.isinf(h) & ~off & (np.abs(cands - steer_cmd) <= shift)
        if free.any():
            c = cands[free]
            return float(c[np.argmin(np.abs(c - steer_cmd))]), 'steer'
        if not np.isinf(h[-1]):
            self.block_t = float(h[-1])
            return steer_cmd, 'block'
        return steer_cmd, 'edge'

    def filter_cmd(self, seg, speed_kmh, steer_now, steer_cmd, speed_cmd):
        """steer + speed: when no nearby steer is free and contact is imminent, stop.
        Held by a block for more than `release` s: search the full steer range, else creep."""
        st, why = self.filter(seg, speed_kmh, steer_now, steer_cmd)
        if why == 'block' and self.block_t < self.stop_t:
            self.held += 1
            if self.held * 0.02 > self.release:
                h = self.hits(self.points(seg), speed_kmh / 3.6, steer_now, self.cands)
                free = np.isinf(h)
                if free.any():
                    c = self.cands[free]
                    return float(c[np.argmin(np.abs(c - steer_cmd))]), max(min(speed_cmd, 8.0), 4.0), 'release'
                return float(self.cands[np.argmax(h)]), 3.0, 'creep'
            speed_cmd = 0.0
        else:
            self.held = 0
        return st, speed_cmd, why

    def reset(self):
        self.held = 0
