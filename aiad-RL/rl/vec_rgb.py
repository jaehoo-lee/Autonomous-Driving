"""Vectorised real-RGB simulator for training (simulator truth: teacher labels, reward and critic input only).

One decision = REPEAT physics steps with the same command. Workers render the camera, the GPU side (main process)
runs SegNet and the policy in one batch. Arrays live in shared memory.
"""
import math, os, sys, time, multiprocessing as mp
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
A3 = os.path.join(HERE, '..', 'assignment3')
for p in (HERE, A3):
    if p not in sys.path: sys.path.insert(0, p)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

REPEAT = 2
NPRIV = 8 + 42 + 72 + 3 + 6
FIELDS = dict(rgb=('B', (180, 320, 3)), seg=('B', (180, 320)), scal=('f', (4,)), act=('f', (2,)), label=('f', (2,)),
              priv=('f', (NPRIV,)), dyn=('f', (4,)), rew=('f', ()), done=('B', ()), first=('B', ()))
_r = lambda k, d: float(os.environ.get('R_' + k, d))
R = dict(coll=_r('COLL', 8), red=_r('RED', 15), off=_r('OFF', 4), ent=_r('ENT', .5), abort=_r('ABORT', 20), near=_r('NEAR', 0), gap=_r('GAP', .4), edge=_r('EDGE', .3), smooth=_r('SMOOTH', 0))


def views(raw, n):
    return {k: np.frombuffer(raw[k], dtype={'B': np.uint8, 'f': np.float32}[t]).reshape((n,) + s) for k, (t, s) in FIELDS.items()}


def clearance(e):
    """gap (m) between our body rectangle and the nearest vehicle rectangle (separating axes), for reward shaping"""
    h = e.car.hull; a = h.angle; c, s = math.cos(a), math.sin(a); x, y = h.position; x -= .1 * s; y += .1 * c
    P = e._traffic_timeline.poses[min(e.step_count, e._traffic_timeline.steps)]
    dx, dy = P[:, 0] - x, P[:, 1] - y; near = np.flatnonzero(dx * dx + dy * dy < 144.)
    if not len(near): return 9.
    dx, dy, b = dx[near], dy[near], P[near, 2]; O = e.scenario['obstacles']
    w = np.array([O[i]['width'] for i in near]) / 2; l = np.array([O[i]['length'] for i in near]) / 2
    cb, sb = np.cos(b), np.sin(b); k = np.abs(c * cb + s * sb); q = np.abs(s * cb - c * sb); W, L = 1.24, 2.5
    g = np.maximum.reduce((np.abs(dx * c + dy * s) - W - w * k - l * q, np.abs(-dx * s + dy * c) - L - w * q - l * k,
                           np.abs(dx * cb + dy * sb) - w - W * k - L * q, np.abs(-dx * sb + dy * cb) - l - W * q - L * k))
    return float(g.min())


class Env:
    """One simulator with reward, privileged features and optional teacher."""
    def __init__(self, seed0, guard, teacher, max_time, label=False, blind=False):
        from teacher_env import TeacherEnv
        self.te = TeacherEnv(repeat=1, render_camera=not (label or blind), max_time=max_time)
        self.lab = None; self.blind = blind
        if label and not blind:
            from label_cam import LabelCamera
            self.lab = LabelCamera()
        self.rng = np.random.default_rng(seed0)
        if blind: self.te.env._apply_traffic_frame = lambda frame: None  # poses come from the timeline; dicts only feed the renderers
        self.guard_mode, self.use_teacher = guard, teacher
        if guard in (1, 2):
            from rlpkg.guard2 import GuardStack
            self.g = GuardStack(mode=guard)
        self.reset()

    def reset(self):
        while True:
            s = int(self.rng.integers(100_000_000, 2_000_000_000))
            try:
                self.te.env.reset(seed=s); break
            except ValueError:
                pass
        te = self.te; e = te.env
        from assignment3_scene import RoadGeometry
        from teacher_env import Centerline
        te.cl = Centerline(RoadGeometry(e.track, e.half_width)); te.hint = 0; te.prev_a = np.zeros(2)
        te._ego_update()
        self.seed = s
        if self.lab: self.lab.build(e.track, e.road_poly, e.scenario)
        if self.use_teacher:
            from gtteacher import GTTeacher
            self.t = GTTeacher(e, cv=True)
        if self.guard_mode in (1, 2): self.g.reset()
        self.prev = (0., 0.); self.ret = 0.; self.v0 = 0.

    def observe(self, v, i):
        e = self.te.env
        vs = e.vehicle_state()
        if self.lab: v['seg'][i] = self.lab.render(e.car, e.step_count)
        elif not self.blind: v['rgb'][i] = e._observation
        v['scal'][i] = (vs['speed_kmh'] / 100., vs['steering_deg'] / 30., self.prev[0] / 30., self.prev[1] / 100.)
        ob = self.te.obs()
        sig = e.scenario['signals'][0]
        tg = 1.0 if sig['green_step'] is None else min(max((sig['green_step'] - e.step_count) / 150., 0.), 1.)
        m = e.metrics
        ex = [tg, float(m.off_road), m.stopped_frames / 250., m.off_road_frames / 250., m.progress / 100., e.step_count / 5000.]
        v['priv'][i] = np.concatenate([ob, ex])
        hull = e.car.hull; lv = hull.linearVelocity; rt = hull.GetWorldVector((1., 0.))
        v['dyn'][i] = ((lv[0] * rt[0] + lv[1] * rt[1]) / 3., hull.angularVelocity / 1.5, e._steering / .4, (vs['speed_kmh'] - self.v0) / 20.); self.v0 = vs['speed_kmh']
        if self.use_teacher:
            v['label'][i] = self.t.command()

    def step(self, v, i):
        e = self.te.env; m = e.metrics
        a, sp = float(v['act'][i, 0]), float(v['act'][i, 1]); rs = R['smooth'] * ((a - self.prev[0]) / 30.) ** 2
        self.prev = (a, sp)
        if self.guard_mode in (1, 2):
            vs = e.vehicle_state()
            a, sp, _ = self.g.command(v['seg'][i], vs['speed_kmh'], vs['steering_deg'], a, sp, REPEAT)
        elif self.guard_mode == 3:   # red-line cap from simulator state (training of the state policy only)
            from assignment3_sim import signal_is_red
            from teacher_env import wrap
            sig = e.scenario['signals'][0]
            if sig['id'] not in e._crossed_signals and signal_is_red(sig, e.step_count):
                d = wrap(sig['stop_s'] - self.te.s, self.te.cl.L) - 2.6
                if -2. < d < 60.: sp = min(sp, 3.6 * math.sqrt(2 * 40. * max(d - 1.2, 0.)))
        self.te.prev_a = np.array([a / 30., sp / 50. - 1.])
        a = min(max(a, -30.), 30.); sp = min(max(sp, 0.), 100.)
        f0, c0, r0, off0 = m.furthest, m.collision_count, m.traffic_violations, m.off_road
        cam = e._camera; done = False; n = 0
        for k in range(REPEAT):
            e._camera = cam if k == REPEAT - 1 else None
            _, _, t1, t2, _ = e.step([a, sp]); n += 1
            if t1 or t2:
                done = True; break
        e._camera = cam
        r = (m.furthest - f0) / 27.78 - .02 * n
        r -= R['coll'] * (m.collision_count - c0) + R['red'] * (m.traffic_violations - r0)
        if m.off_road: r -= R['off'] * .02 * n + (R['ent'] if not off0 else 0.)
        r -= rs
        if R['near'] and not done:
            _, _, _, d, psi = self.te._ego()
            g = clearance(e) / R['gap']; ed = (e.half_width - abs(d) - 1.1 - 1.7 * abs(math.sin(psi))) / R['edge']
            r -= R['near'] * .02 * n * (max(0., 1. - max(g, 0.)) + max(0., 1. - max(ed, 0.)))
        if done and not m.finished: r -= R['abort']
        v['rew'][i] = r; v['done'][i] = done; self.ret += r
        if done:
            q = m.result()
            self.ep = (self.seed, q['lap_time'], q['collision_count'], q['traffic_violations'], q['lane_reward'], q['termination_reason'], q['progress'], self.ret)
        return done


def worker(idx, k, raw, n, go, ready, stat, kw):
    if os.name == 'nt':
        import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
    v = views(raw, n); lo = idx * k
    envs = [Env(kw['seed0'] + lo + j, kw['guard'], kw['teacher'], kw['max_time'], idx >= kw['rgb_procs'], kw['blind']) for j in range(k)]
    for j, e in enumerate(envs):
        e.observe(v, lo + j); v['first'][lo + j] = 1
    ready.release()
    while True:
        while not go.acquire(timeout=20):
            if not mp.parent_process().is_alive(): return
        for j, e in enumerate(envs):
            i = lo + j
            d = e.step(v, i)
            if d:
                stat.put(e.ep); e.reset()
            v['first'][i] = d
            e.observe(v, i)
        ready.release()


class VecRGB:
    def __init__(self, procs=14, k=8, guard=0, teacher=False, max_time=100., seed0=0, rgb_procs=99, blind=False):
        ctx = mp.get_context('spawn'); self.n = n = procs * k; self.procs = procs
        raw = {name: ctx.RawArray(t, int(n * np.prod(s, dtype=int))) for name, (t, s) in FIELDS.items()}
        self.v = views(raw, n); self.ready = ctx.Semaphore(0); self.stat = ctx.Queue()
        self.go = [ctx.Semaphore(0) for _ in range(procs)]
        kw = dict(guard=guard, teacher=teacher, max_time=max_time, seed0=seed0, rgb_procs=rgb_procs, blind=blind)
        self.nrgb = min(rgb_procs, procs) * k  # envs [0, nrgb) need SegNet, the rest write class maps
        self.ps = [ctx.Process(target=worker, args=(i, k, raw, n, self.go[i], self.ready, self.stat, kw), daemon=True) for i in range(procs)]
        main = sys.modules['__main__']; f = main.__dict__.pop('__file__', None)  # workers must not re-import the trainer (CUDA torch, ~2 GB commit each)
        sp, main.__spec__ = getattr(main, '__spec__', None), None
        [p.start() for p in self.ps]
        if f: main.__file__ = f
        main.__spec__ = sp
        self._wait()

    def _wait(self):
        for _ in range(self.procs):
            while not self.ready.acquire(timeout=30):
                if not all(p.is_alive() for p in self.ps): raise RuntimeError('worker died')

    def send(self): [g.release() for g in self.go]
    def recv(self): self._wait()

    def episodes(self):
        out = []
        while not self.stat.empty(): out.append(self.stat.get())
        return out

    def close(self): [p.terminate() for p in self.ps]


def ep_summary(E):
    if not E: return 'no episodes'
    fin = [x for x in E if x[1]]
    cl = [x for x in fin if x[2] == 0 and x[3] == 0 and x[4] > 99.99]
    return (f'ep {len(E)} fin {100 * len(fin) / len(E):.1f}% clean {100 * len(cl) / len(E):.0f}% lap {np.mean([x[1] for x in fin]) if fin else 0:.2f} '
            f'coll/map {np.mean([x[2] for x in E]):.3f} red {np.mean([x[3] for x in E]):.3f} lane {np.mean([x[4] for x in E]):.2f} ret {np.mean([x[7] for x in E]):.1f}')
