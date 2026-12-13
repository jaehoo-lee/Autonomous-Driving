"""Privileged-state RL environment (teacher). Reads simulator internals ONLY for training.

The observation only contains things that are, in principle, inferable from the front camera
(+ short memory): road geometry ahead, nearby vehicles (from 12 m behind to 80 m ahead),
stop-line distance and signal colour. No timer, no future traffic.
"""
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'assignment3', 'env'))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
from assignment3_sim import FinalDrivingEnv, signal_is_red, DT
from assignment3_scene import RoadGeometry
import assignment3_sim as _sim

_OrigTL = _sim.TrafficTimeline
TL_STEPS = int(os.environ.get('RL_TL_STEPS', '7000'))


def _short_timeline(geo, scenario, steps, dt):
    # identical trajectories, just fewer precomputed rows (training episodes are < TL_STEPS*dt)
    return _OrigTL(geo, scenario, min(steps, TL_STEPS), dt)


_sim.TrafficTimeline = _short_timeline

N_VEH = 8
PREVIEW = np.arange(0, 63, 3.0)  # 21 points, 0..60 m
VEH_FEAT = 9
OBS_DIM = 8 + 2 * len(PREVIEW) + N_VEH * VEH_FEAT + 3


class Centerline:
    def __init__(self, geo, ds=0.5):
        self.L = geo.length
        self.n = int(round(self.L / ds))
        self.ds = self.L / self.n
        pts, nrm = [], []
        for i in range(self.n):
            p, n = geo.pose(i * self.ds)
            pts.append(p)
            nrm.append(n / np.linalg.norm(n))
        self.P = np.array(pts)
        self.N = np.array(nrm)  # the simulator's lateral axis (traffic 'lateral' is along this)
        t = np.roll(self.P, -1, 0) - np.roll(self.P, 1, 0)
        self.T = t / np.linalg.norm(t, axis=1)[:, None]

    def project(self, pos, hint):
        idx = (hint + np.arange(-40, 41)) % self.n
        j = int(idx[np.argmin(np.sum((self.P[idx] - pos) ** 2, axis=1))])
        rel = pos - self.P[j]
        s = (j * self.ds + float(rel @ self.T[j])) % self.L
        return s, float(rel @ self.N[j]), j

    def idx(self, s):
        return (np.round(np.asarray(s) / self.ds).astype(int)) % self.n


def wrap(x, L):
    return (x + L / 2) % L - L / 2


class TeacherEnv:
    """decision every `repeat` sim steps. action in [-1,1]^2 -> (steer deg, speed km/h)."""

    def __init__(self, repeat=2, max_time=120.0, render_camera=False, seed_base=None,
                 crash_pen=30.0, off_pen=30.0, red_pen=30.0, mode='track', shield=True, look=(0.45, 7.0, 16.0), sig_floor=True, time_pen=0.0, path_shield=False):
        self.path_shield = path_shield
        self.sig_floor = sig_floor
        self.time_pen = time_pen
        self.look_k, self.look_min, self.look_max = look
        self.mode = mode
        self.shield = shield
        self.env = FinalDrivingEnv(render_camera=render_camera, max_steps=int(max_time / DT))
        self.repeat = repeat
        self.rng = np.random.default_rng(seed_base)
        self.crash_pen, self.off_pen, self.red_pen = crash_pen, off_pen, red_pen
        self.max_time = max_time

    # ---------------------------------------------------------------- helpers
    def _ego(self):
        car = self.env.car
        pos = np.array(car.hull.position, float)
        fwd = np.array(car.hull.GetWorldVector((0., 1.)), float)
        s, d, j = self.cl.project(pos, self.hint)
        self.hint = j
        self.d = d
        T = self.cl.T[j]
        psi = math.atan2(fwd[0] * T[1] - fwd[1] * T[0], fwd @ T)  # sign arbitrary but consistent
        return pos, fwd, s, d, psi

    def obs(self):
        e = self.env
        pos, fwd, s, d, psi = self._ego()
        self.s = s
        vs = e.vehicle_state()
        hw = e.half_width
        right = np.array([fwd[1], -fwd[0]])
        o = [vs['speed_kmh'] / 100.0, vs['steering_deg'] / 30.0, d / hw, math.sin(psi), math.cos(psi),
             hw / 5.0, self.prev_a[0], self.prev_a[1]]
        # road preview in ego frame
        ii = self.cl.idx(s + PREVIEW)
        rel = self.cl.P[ii] - pos
        o += list((rel @ fwd) / 60.0)
        o += list((rel @ right) / 20.0)
        # vehicles
        tl = e._traffic_timeline
        k = min(e.step_count, tl.steps - 1)
        trav = tl.travel[k] % self.cl.L
        ds_rel = wrap(trav - s, self.cl.L)
        cand = np.where((ds_rel > -12) & (ds_rel < 80))[0]
        cand = cand[np.argsort(np.abs(ds_rel[cand] - 5))][:N_VEH]
        cand = cand[np.argsort(ds_rel[cand])]
        feats = np.zeros((N_VEH, VEH_FEAT))
        obsts = e.scenario['obstacles']
        for r, i in enumerate(cand):
            ob = obsts[i]
            lat = float(tl.lateral[k, i])
            latv = float(tl.lateral[k + 1, i] - tl.lateral[k, i]) / DT
            px, py, ang = tl.poses[k, i]
            vf = np.array([-math.sin(ang), math.cos(ang)])
            Tj = self.cl.T[self.cl.idx(trav[i])]
            hrel = math.atan2(vf[0] * Tj[1] - vf[1] * Tj[0], vf @ Tj)
            moto = 1.0 if 'motorcycle' in ob['vehicle_type'] else 0.0
            feats[r] = [1.0, ds_rel[i] / 40.0, (lat - d) / hw, lat / hw, latv, hrel * 3,
                        ob['width'] / 2.5, ob['length'] / 10.0, moto]
        o += list(feats.ravel())
        # signal
        sig = e.scenario['signals'][0]
        crossed = sig['id'] in e._crossed_signals
        dstop = wrap(sig['stop_s'] - s, self.cl.L) - 2.6
        if not crossed and -1 < dstop < 100:
            red = 1.0 if signal_is_red(sig, e.step_count) else 0.0
            o += [1.0, dstop / 50.0, red]
        else:
            o += [0.0, 0.0, 0.0]
        return np.asarray(o, np.float32)

    def _ego_update(self):
        pos, fwd, s, d, psi = self._ego()
        self.s = s

    def track_steer(self, a0):
        """pure pursuit toward the centerline offset d* = a0*(hw-1.2) (privileged low-level tracker)."""
        e = self.env
        car = e.car
        pos = np.array(car.hull.position, float)
        fwd = np.array(car.hull.GetWorldVector((0., 1.)), float)
        hw = e.half_width
        dstar = float(a0) * (hw - 1.6)
        v = max(0.0, e._forward_speed())
        L = float(np.clip(self.look_k * v, self.look_min, self.look_max))
        rear = pos - 1.62 * fwd
        s, _, _ = self.cl.project(pos, self.hint)
        j = self.cl.idx(s + L - 1.62)
        tgt = self.cl.P[j] + self.cl.N[j] * dstar
        rel = tgt - rear
        right = np.array([fwd[1], -fwd[0]])
        x, y = rel @ fwd, rel @ right
        ld2 = max(x * x + y * y, 1.0)
        delta = math.atan(2 * 3.24 * y / ld2)
        return float(np.clip(delta / 0.4 * 30.0, -30, 30))

    def speed_cap(self, a0):
        """rule layer (km/h): signal approach profile + no rear-ending. Uses only visible quantities."""
        e = self.env
        cap = 100.0
        self.floor = 0.0
        s = self.s
        L = self.cl.L
        # signal: arrive at the stop line no sooner than ~3 s after entering the 15 m zone
        sig = e.scenario['signals'][0]
        if sig['id'] not in e._crossed_signals and signal_is_red(sig, e.step_count):
            dstop = wrap(sig['stop_s'] - s, L) - 2.6
            if -1 < dstop < 120:
                v = math.sqrt(2 * 3.0 * max(dstop - 0.6, 0.0))           # inside zone: 15 m -> ~3.1 s
                if dstop > 15:
                    v = math.sqrt(2 * 3.0 * 14.4 + 2 * 50.0 * (dstop - 15))
                cap = min(cap, v * 3.6)
                self.floor = v * 3.6 if self.sig_floor else 0.0
        # vehicles ahead overlapping our corridor (current position and target)
        tl = e._traffic_timeline
        k = min(e.step_count, tl.steps - 1)
        trav = tl.travel[k] % L
        ds_rel = wrap(trav - s, L)
        hw = e.half_width
        d = self.d
        dstar = float(a0) * (hw - 1.6)
        lo, hi = min(d, dstar) - 1.45, max(d, dstar) + 1.45
        for i in np.where((ds_rel > 0) & (ds_rel < 60))[0]:
            ob = e.scenario['obstacles'][i]
            lat = float(tl.lateral[k, i])
            latv = float(tl.lateral[min(k + 1, tl.steps), i] - tl.lateral[k, i]) / DT
            lat2 = lat + latv * 1.0
            half = ob['width'] / 2 + 0.25
            if self.path_shield:
                v_now = max(e._forward_speed(), 1.0)
                Lc = 1.3 * float(np.clip(self.look_k * v_now, self.look_min, self.look_max))
                x = max(ds_rel[i] - ob['length'] / 2 - 2.6, 0.0)
                f = min(1.0, x / Lc)
                dp = d + (dstar - d) * f
                lo2, hi2 = min(d, dp) - 1.5, max(d, dp) + 1.5
                if x > 0.5:
                    lo2, hi2 = dp - 1.5 - 0.4 * (1 - f), dp + 1.5 + 0.4 * (1 - f)
                if max(lat, lat2) + half < lo2 or min(lat, lat2) - half > hi2:
                    continue
            elif max(lat, lat2) + half < lo or min(lat, lat2) - half > hi:
                continue
            gap = ds_rel[i] - ob['length'] / 2 - 2.6
            vv = 0.8 * float(tl.speed[k, i]) / 3.6 + math.sqrt(2 * 35.0 * max(gap - 1.2, 0.0))
            cap = min(cap, vv * 3.6)
        return max(cap, 0.0)

    # ---------------------------------------------------------------- api
    def reset(self, seed=None):
        while True:
            if seed is None:
                seed = int(self.rng.integers(100_000_000, 2_000_000_000))
            try:
                self.env.reset(seed=seed)
                break
            except ValueError:
                seed = None
        self.seed = seed
        geo = RoadGeometry(self.env.track, self.env.half_width)
        self.cl = Centerline(geo)
        self.hint = 0
        _, _, s, _, _ = self._ego()
        self.s0 = s
        self.prog = 0.0
        self.prev_a = np.zeros(2)
        return self.obs()

    def command(self, a):
        """teacher action -> final simulator command (steer deg, speed km/h)."""
        a = np.clip(np.asarray(a, float), -1, 1)
        speed = float((a[1] + 1) * 50.0)
        steer = self.track_steer(a[0]) if self.mode == 'track' else float(a[0] * 30.0)
        if self.shield:
            cap = self.speed_cap(a[0])
            speed = min(max(speed, self.floor), cap)
        return steer, speed

    def step(self, a, raw_cmd=None):
        a = np.clip(np.asarray(a, float), -1, 1)
        e = self.env
        if raw_cmd is not None:
            steer, speed = raw_cmd
        else:
            steer, speed = self.command(a)
        self.last_cmd = (steer, speed)
        m = e.metrics
        r = 0.0
        done = False
        info = {}
        c0, v0 = m.collision_count, m.traffic_violations
        s_prev = self.s
        for rep in range(self.repeat):
            if rep > 0 and self.mode == 'track' and raw_cmd is None:
                self._ego_update()
                steer = self.track_steer(a[0])
            _, _, term, trunc, res = e.step([steer, speed])
            if not e._on_road():
                done = True; r -= self.off_pen; info['why'] = 'offroad'; break
            if m.collision_count > c0:
                done = True; r -= self.crash_pen; info['why'] = 'crash'; break
            if m.traffic_violations > v0:
                done = True; r -= self.red_pen; info['why'] = 'red'; break
            if term or trunc:
                done = True
                info['why'] = res['termination_reason']
                if info['why'] == 'stop_timeout':
                    r -= self.crash_pen
                break
        ob = self.obs()
        dsp = wrap(self.s - s_prev, self.cl.L)
        self.prog += dsp
        r += 0.1 * dsp - self.time_pen
        # mild smoothness penalty
        r -= 0.02 * (a[0] - self.prev_a[0]) ** 2
        self.prev_a = a
        if m.finished:
            info['lap'] = m.lap_time
        info['t'] = e.step_count * DT
        info['prog'] = self.prog
        timeout = (not done) and e.step_count * DT >= self.max_time
        if timeout:
            info['why'] = 'timeout'
        return ob, r, done, timeout, info
