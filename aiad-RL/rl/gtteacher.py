"""v2 GT planner (snapshot of aiad-v2 6699d2e in rl/gtplan) as a per-frame privileged teacher.

GTTeacher(env) after env.reset(); cmd = t.command() each frame (before env.step).
Works whoever drives: it only reads the true env state.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(HERE, 'gtplan', 'assignment3')
for p in (os.path.join(GT, 'tools', 'v2'), GT, os.path.join(GT, 'env')):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import v2_gt as G

ACC_LIMIT_MIN_KMH = float(os.environ.get("ACC_LIMIT_MIN_KMH", "0"))


def _apply_gt_set():
    """GT_SET="MARGIN_LONG=0.0,L_MIN_K=9" overrides planner config (inherited by DAgger workers)."""
    from autodrive.v2 import config as C
    for kv in filter(None, os.environ.get("GT_SET", "").split(",")):
        k, v = kv.split("=")
        setattr(C, k, type(getattr(C, k))(float(v)))


_apply_gt_set()  # below this speed the teacher may accelerate while steering


class CVTrack(G.GTTrack):
    """No future oracle: constant-velocity extrapolation from the current (observable) state."""
    LAT_T = 1.0

    def predict(self, times):
        times = np.asarray(times, float)
        ctx, tl = self.ctx, self.tl
        r = int(min(max(round(ctx.t_now / G.DT), 0), tl.steps))
        r0 = max(r - 10, 0)
        trav = tl.travel[:, self.id]
        vs = (trav[r] - trav[r0]) / max((r - r0) * G.DT, 1e-6)
        latv = self.sign * float(tl.lateral[r, self.id] - tl.lateral[r0, self.id]) / max((r - r0) * G.DT, 1e-6)
        dt = times - ctx.t_now
        c0 = ctx.ego_s + G.wrap(trav[r] % ctx.L - ctx.ego_mod, ctx.L)
        center = c0 + vs * dt
        hl, hw = self.ext[0][r, self.id], self.ext[1][r, self.id]
        lat = self.sign * float(tl.lateral[r, self.id]) + latv * np.clip(dt, 0.0, self.LAT_T)
        k = ctx.kappa[int(round((trav[r] % ctx.L) / ctx.ds)) % len(ctx.kappa)]
        k = k / np.maximum(1.0 - k * lat, 0.3)
        bulge = k * hl ** 2 / 2
        return center - hl, center + hl, lat - hw - np.maximum(bulge, 0.0), lat + hw + np.maximum(-bulge, 0.0)


class GTTeacher:
    def __init__(self, env, cv=False):
        from assignment3_scene import RoadGeometry
        from autodrive.v2 import config as C
        from autodrive.v2.plan import Planner
        from autodrive.v2.state import SignalState
        self.C = C
        self.env = env
        geo = RoadGeometry(env.track, env.half_width)
        self.cl = cl = G.Centerline(geo)
        self.hw = float(env.half_width)
        self.tl = tl = env._traffic_timeline
        obs = env.scenario["obstacles"]
        self.sig = env.scenario["signals"][0]
        beta0 = np.asarray(env.track, float)[0, 1]
        _, _, n0, _ = cl.at(geo.starts[0])
        sign = 1.0 if n0 @ np.array([math.cos(beta0), math.sin(beta0)]) > 0 else -1.0
        ext = G.extents(tl, geo, obs) if obs else None
        self.ctx = ctx = G.Context()
        ctx.L, ctx.kappa, ctx.ds = cl.L, cl.kappa, cl.ds
        ctx.t_now = 0.0
        self.tracks_all = [(CVTrack if cv else G.GTTrack)(i, o, tl, ext, sign, ctx) for i, o in enumerate(obs)]
        self.planner = Planner()
        self.signal = SignalState()
        self.hint, self.s_prev, self.s_un = 0, None, 0.0
        self.reason = ''

    def command(self):
        from assignment3_sim import signal_is_red
        from autodrive.v2.control import limit_accel, pursuit, safe_command, safety_check, track
        from autodrive.v2.state import EgoState
        C, env, cl, tl = self.C, self.env, self.cl, self.tl
        step = env.step_count
        t = step * G.DT
        self.ctx.t_now = t
        hull = env.car.hull
        pos = np.asarray(hull.position, float)
        a = float(hull.angle)
        forward = np.array((-math.sin(a), math.cos(a)))
        right = np.array((math.cos(a), math.sin(a)))
        s_mod, d, self.hint = cl.project(pos, self.hint)
        if self.s_prev is not None:
            self.s_un += G.wrap(s_mod - self.s_prev, cl.L)
        self.s_prev = s_mod
        self.ctx.ego_s, self.ctx.ego_mod = self.s_un, s_mod
        _, T, N, kap = cl.at(s_mod)
        i_s = int(round(s_mod / cl.ds)) % cl.n
        psi = math.atan2(float(forward @ cl.Ns[i_s]), float(forward @ cl.Ts[i_s]))
        state = env.vehicle_state()
        v = state["speed_kmh"] / 3.6
        steer_now = state["steering_deg"]
        self.d = d
        ego = EgoState(self.s_un, d, psi, v, float(kap), self.hw, t, steer_now)
        road = G.road_model(cl, pos, forward, right, s_mod, self.hw)
        row = min(step, tl.steps)
        tracks = [tr for tr in self.tracks_all
                  if -30.0 < G.wrap(tl.travel[row, tr.id] % cl.L - s_mod, cl.L) < 90.0]
        sig, signal = self.sig, self.signal
        stop_rel = G.wrap(sig["stop_s"] - s_mod, cl.L)
        crossed = sig["id"] in env._crossed_signals
        if not crossed and -1.0 < stop_rel < C.SIGNAL_RANGE:
            signal.red = signal_is_red(sig, step)
            signal.stop_s = self.s_un + stop_rel
            if signal.t_trigger is None and signal.red and stop_rel - C.FRONT_X <= C.SIGNAL_ZONE:
                signal.t_trigger = t
        else:
            signal.red, signal.stop_s = False, None
        plan = self.planner.plan(ego, road, tracks, signal, t)
        if C.LOOK_MODE == 3:
            steer = track(ego, plan, self.planner.kgrid_ff, steer_now)
        else:
            steer, _, _ = pursuit(road, plan, v, steer_now, self.planner.kgrid_ff if C.RATE_KGRID else self.planner.kgrid)
        steer, speed, why = safety_check(ego, road, tracks, t, steer_now, steer, plan.speed)
        speed_kmh = speed * 3.6 if v * 3.6 < ACC_LIMIT_MIN_KMH else limit_accel(speed * 3.6, v * 3.6, max(abs(steer), abs(steer_now)))
        self.reason = plan.reason + ('+' + why if why else '')
        return tuple(float(x) for x in safe_command(steer, speed_kmh))
