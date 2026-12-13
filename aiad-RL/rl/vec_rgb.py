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
              priv=('f', (NPRIV,)), rew=('f', ()), done=('B', ()), first=('B', ()))
R = dict(coll=6.0, red=15.0, off=4.0, abort=20.0, smooth=0.0)


def views(raw, n):
    return {k: np.frombuffer(raw[k], dtype={'B': np.uint8, 'f': np.float32}[t]).reshape((n,) + s) for k, (t, s) in FIELDS.items()}


class Env:
    """One simulator with reward, privileged features and optional teacher."""
    def __init__(self, seed0, guard, teacher, max_time, label=False):
        from teacher_env import TeacherEnv
        self.te = TeacherEnv(repeat=1, render_camera=not label, max_time=max_time)
        self.lab = None
        if label:
            from label_cam import LabelCamera
            self.lab = LabelCamera()
        self.rng = np.random.default_rng(seed0)
        self.guard_mode, self.use_teacher = guard, teacher
        if guard:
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
        if self.guard_mode: self.g.reset()
        self.prev = (0., 0.); self.ret = 0.

    def observe(self, v, i):
        e = self.te.env
        vs = e.vehicle_state()
        if self.lab: v['seg'][i] = self.lab.render(e.car, e.step_count)
        else: v['rgb'][i] = e._observation
        v['scal'][i] = (vs['speed_kmh'] / 100., vs['steering_deg'] / 30., self.prev[0] / 30., self.prev[1] / 100.)
        ob = self.te.obs()
        sig = e.scenario['signals'][0]
        tg = 1.0 if sig['green_step'] is None else min(max((sig['green_step'] - e.step_count) / 150., 0.), 1.)
        m = e.metrics
        ex = [tg, float(m.off_road), m.stopped_frames / 250., m.off_road_frames / 250., m.progress / 100., e.step_count / 5000.]
        v['priv'][i] = np.concatenate([ob, ex])
        if self.use_teacher:
            v['label'][i] = self.t.command()

    def step(self, v, i):
        e = self.te.env; m = e.metrics
        a, sp = float(v['act'][i, 0]), float(v['act'][i, 1])
        self.prev = (a, sp)
        if self.guard_mode:
            vs = e.vehicle_state()
            a, sp, _ = self.g.command(v['seg'][i], vs['speed_kmh'], vs['steering_deg'], a, sp, REPEAT)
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
        if m.off_road: r -= R['off'] * .02 * n + (.5 if not off0 else 0.)
        if done and not m.finished: r -= R['abort']
        v['rew'][i] = r; v['done'][i] = done; self.ret += r
        if done:
            q = m.result()
            self.ep = (self.seed, q['lap_time'], q['collision_count'], q['traffic_violations'], q['lane_reward'], q['termination_reason'], q['progress'], self.ret)
        return done


def worker(idx, k, raw, n, go, ready, stat, kw):
    import torch; torch.set_num_threads(1)
    if os.name == 'nt':
        import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
    v = views(raw, n); lo = idx * k
    envs = [Env(kw['seed0'] + lo + j, kw['guard'], kw['teacher'], kw['max_time'], idx >= kw['rgb_procs']) for j in range(k)]
    for j, e in enumerate(envs):
        e.observe(v, lo + j); v['first'][lo + j] = 1
    ready.release()
    while True:
        go.acquire()
        for j, e in enumerate(envs):
            i = lo + j
            d = e.step(v, i)
            if d:
                stat.put(e.ep); e.reset()
            v['first'][i] = d
            e.observe(v, i)
        ready.release()


class VecRGB:
    def __init__(self, procs=14, k=8, guard=0, teacher=False, max_time=100., seed0=0, rgb_procs=99):
        ctx = mp.get_context('spawn'); self.n = n = procs * k; self.procs = procs
        raw = {name: ctx.RawArray(t, int(n * np.prod(s, dtype=int))) for name, (t, s) in FIELDS.items()}
        self.v = views(raw, n); self.ready = ctx.Semaphore(0); self.stat = ctx.Queue()
        self.go = [ctx.Semaphore(0) for _ in range(procs)]
        kw = dict(guard=guard, teacher=teacher, max_time=max_time, seed0=seed0, rgb_procs=rgb_procs)
        self.nrgb = min(rgb_procs, procs) * k  # envs [0, nrgb) need SegNet, the rest write class maps
        self.ps = [ctx.Process(target=worker, args=(i, k, raw, n, self.go[i], self.ready, self.stat, kw), daemon=True) for i in range(procs)]
        [p.start() for p in self.ps]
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
