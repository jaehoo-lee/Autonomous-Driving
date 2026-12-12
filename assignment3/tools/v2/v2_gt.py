"""v2 정답 실험대(설계 6.1 단계 1, 개발 도구, 제출 ZIP 제외).

v2 계획·제어(autodrive/v2/plan.py, control.py)에 상태 추정 대신 정답 EgoState, 도로(RoadModel), 차량 트랙을 넣고
한 바퀴를 돈다. 계획·제어의 결함을 인식과 떼어서 잡는 데 쓴다. 정답은 이 도구 안에서만 읽는다.

- 도로: env 중심선을 내 차 좌표로 바꾼 RoadModel(인식이 주는 것과 같은 형식)
- 내 차: 중심선 투영 s(누적), d, ψ, v, κ, 차로 폭
- 차량: 시간표(env._traffic_timeline)의 미래 위치를 그대로 쓰는 predict(t)(--predict oracle, 기본)
- 신호: 정지선 위치와 빨강 여부는 정답, 15m 진입 시각(초록 예상)은 내 s로 직접 잰다

예 (assignment1 venv python, assignment3/에서)
    python tools/v2/v2_gt.py --name base                       128맵(6M·7M·8M·9M × 날씨마다 8)
    python tools/v2/v2_gt.py --name look --set LOOK_MODE=1     설정 바꿔서
    python tools/v2/v2_gt.py --seeds 6000003 --verbose         한 맵 자세히
결과: data/v2_runs/<시각>_gt_<이름>.json
"""
import argparse
import collections
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
A3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A3))
sys.path.insert(0, str(A3 / "env"))

import numpy as np  # noqa: E402

RUNS = A3 / "data" / "v2_runs"
SETS = (6000000, 7000000, 8000000, 9000000)
WEATHERS = ("clear", "cloudy", "sunset", "night")
DT = 0.02


def pick_seeds(per_weather, base):
    from assignment3_sim import map_layout
    chosen = {w: [] for w in WEATHERS}
    seed = base
    while any(len(v) < per_weather for v in chosen.values()):
        weather = map_layout(seed)["weather"]
        if len(chosen[weather]) < per_weather:
            chosen[weather].append(seed)
        seed += 1
    return [s for w in WEATHERS for s in chosen[w]]


def apply_overrides(pairs):
    from autodrive.v2 import config
    for pair in pairs:
        key, value = pair.split("=", 1)
        key = key.removeprefix("v2.")
        if not hasattr(config, key):
            raise SystemExit(f"v2 config에 없는 이름: {key}")
        old = getattr(config, key)
        setattr(config, key, type(old)(float(value)) if isinstance(old, (int, float)) and not isinstance(old, bool) else
                (tuple(float(x) for x in value.split(",")) if isinstance(old, tuple) else value))


def wrap(x, length):
    return (x + length / 2) % length - length / 2


class Centerline:
    """env 중심선을 ds 간격으로 다시 뽑은 표(오른쪽 법선)."""

    def __init__(self, geo, ds=0.25):
        self.L = geo.length
        self.n = int(self.L / ds)
        self.ds = self.L / self.n
        pts = np.array([geo.pose(i * self.ds)[0] for i in range(self.n)])
        t = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
        self.T = t / np.linalg.norm(t, axis=1)[:, None]
        self.N = np.stack([self.T[:, 1], -self.T[:, 0]], 1)     # 오른쪽 법선(y 위 좌표)
        self.P = pts
        theta = np.unwrap(np.arctan2(self.T[:, 1], self.T[:, 0]))
        k_left = np.gradient(theta) / self.ds
        k = -k_left
        w = int(round(2.0 / self.ds))
        self.kappa = np.convolve(np.r_[k[-w:], k, k[:w]], np.ones(2 * w + 1) / (2 * w + 1), mode="same")[w:-w]
        # 매끈한 접선(±2m 평균): env 중심선은 4m마다 0.3rad 꺾이는 꺾은선이라 마디 접선으로 잰 ψ는 프레임마다 ±8° 튄다
        tsm = np.stack([np.convolve(np.r_[self.T[-w:, i], self.T[:, i], self.T[:w, i]], np.ones(2 * w + 1), mode="same")[w:-w]
                        for i in range(2)], 1)
        self.Ts = tsm / np.linalg.norm(tsm, axis=1)[:, None]
        self.Ns = np.stack([self.Ts[:, 1], -self.Ts[:, 0]], 1)

    def project(self, pos, hint):
        idx = (hint + np.arange(-60, 61)) % self.n
        j = int(idx[np.argmin(np.sum((self.P[idx] - pos) ** 2, axis=1))])
        rel = pos - self.P[j]
        return (j * self.ds + float(rel @ self.T[j])) % self.L, float(rel @ self.N[j]), j

    def at(self, s):
        i = np.round(np.asarray(s) / self.ds).astype(int) % self.n
        return self.P[i], self.T[i], self.N[i], self.kappa[i]


class Context:
    """프레임마다 바뀌는 내 차 기준(GTTrack.predict가 같이 쓴다)."""
    ego_s = 0.0
    ego_mod = 0.0
    L = 1.0


class GTTrack:
    """시간표 차량 한 대. predict(t)는 그 시각의 정답 위치(oracle)."""

    def __init__(self, index, obstacle, tl, ext, sign, ctx):
        self.id = index
        vt = obstacle["vehicle_type"]
        self.kind = "moto" if "motorcycle" in vt else ("big" if obstacle["length"] > 6.0 else "car")
        self.vehicle_type = vt
        self.length = float(obstacle["length"])
        self.width = float(obstacle["width"])
        self.tl, self.ext, self.sign, self.ctx = tl, ext, sign, ctx
        self.last_seen, self.seen = 0.0, 1

    def _rows(self, times):
        return np.clip(np.round(np.asarray(times) / DT).astype(int), 0, self.tl.steps)

    def predict(self, times):
        rows = self._rows(times)
        ctx = self.ctx
        center = ctx.ego_s + wrap(self.tl.travel[rows, self.id] % ctx.L - ctx.ego_mod, ctx.L)
        half_long, half_lat = self.ext[0][rows, self.id], self.ext[1][rows, self.id]
        lat = self.sign * self.tl.lateral[rows, self.id].astype(float)
        # 곡선에서 곧은 차체의 앞뒤 끝은 바깥쪽으로 나간다(현과 호의 차 κ·a²/2). 오른쪽 굽음(κ>0)이면 왼쪽으로.
        k = ctx.kappa[np.round((self.tl.travel[rows, self.id] % ctx.L) / ctx.ds).astype(int) % len(ctx.kappa)]
        k = k / np.maximum(1.0 - k * lat, 0.3)
        bulge = k * half_long ** 2 / 2
        return center - half_long, center + half_long, lat - half_lat - np.maximum(bulge, 0.0), lat + half_lat + np.maximum(-bulge, 0.0)

    # eval_drive trace와 같은 이름(진단용)
    def now(self, t):
        sr, sf, lo, hi = self.predict(np.array([t]))
        return float(sr[0]), float(sf[0]), float(lo[0]), float(hi[0])


def extents(tl, geo, obstacles):
    """시간표 모든 칸의 차체 앞뒤·좌우 반길이(몸 튼 각 반영)."""
    travel = tl.travel % geo.length
    normal_angle = geo.headings(travel)
    phi = (np.asarray(tl.poses[:, :, 2], float) - normal_angle + math.pi) % (2 * math.pi) - math.pi
    length = np.array([o["length"] for o in obstacles])[None, :]
    width = np.array([o["width"] for o in obstacles])[None, :]
    c, s = np.abs(np.cos(phi)), np.abs(np.sin(phi))
    return length / 2 * c + width / 2 * s, width / 2 * c + length / 2 * s


def road_model(cl, pos, forward, right, s_mod, width):
    from autodrive.perception.scene import RoadModel
    ks = np.arange(-15.0, 75.0, 1.0)
    P, _, _, _ = cl.at(s_mod + ks)
    rel = P - pos
    pts = np.stack([rel @ forward, rel @ right], 1)
    return RoadModel(True, width, pts, s_visible=200.0)


def run_lap(job):
    seed, overrides, verbose, empty, trace = job
    apply_overrides(overrides)
    from assignment3_scene import RoadGeometry
    from assignment3_sim import FinalDrivingEnv, signal_is_red, map_layout
    from autodrive.v2 import config as C
    from autodrive.v2.control import limit_accel, pursuit, safe_command, safety_check, track
    from autodrive.v2.plan import Planner
    from autodrive.v2.state import EgoState, SignalState

    started = time.time()
    env = FinalDrivingEnv(render_camera=False)
    env.reset(seed=seed)
    geo = RoadGeometry(env.track, env.half_width)
    cl = Centerline(geo)
    hw = float(env.half_width)
    if empty:                                       # 이 프로세스의 시간표 사본만 바꿔 차량을 멀리 보낸다(env/ 파일은 그대로)
        timeline = env._traffic_timeline
        poses = np.array(timeline.poses, copy=True)
        poses[:, :, 0] += 1e5
        object.__setattr__(timeline, "poses", poses)
    tl = env._traffic_timeline
    obs = [] if empty else env.scenario["obstacles"]
    sig = env.scenario["signals"][0]
    # 시간표 횡위치 부호: env 법선이 오른쪽 법선과 같은 방향이면 +1
    beta0 = np.asarray(env.track, float)[0, 1]
    _, _, n0, _ = cl.at(geo.starts[0])
    sign = 1.0 if n0 @ np.array([math.cos(beta0), math.sin(beta0)]) > 0 else -1.0
    ext = extents(tl, geo, obs) if obs else None
    ctx = Context()
    ctx.L = cl.L
    ctx.kappa, ctx.ds = cl.kappa, cl.ds
    tracks_all = [GTTrack(i, o, tl, ext, sign, ctx) for i, o in enumerate(obs)]
    planner = Planner()
    signal = SignalState()
    hint, s_prev_mod, s_unwrapped = 0, None, 0.0
    reasons = collections.Counter()
    whys = collections.Counter()
    lost = collections.Counter()      # 계획 이유별 잃은 시간(초): 0.02·(1 − v/100km/h)
    plan_hist, track_err = collections.deque(maxlen=11), []
    events, info, ms = [], {}, []
    first_off, steer_now = None, 0.0
    min_gap = []
    for step in range(15000):
        t = step * DT
        hull = env.car.hull
        pos = np.asarray(hull.position, float)
        a = float(hull.angle)
        forward = np.array((-math.sin(a), math.cos(a)))
        right = np.array((math.cos(a), math.sin(a)))
        s_mod, d, hint = cl.project(pos, hint)
        if s_prev_mod is None:
            s_unwrapped = 0.0
        else:
            s_unwrapped += wrap(s_mod - s_prev_mod, cl.L)
        s_prev_mod = s_mod
        ctx.ego_s, ctx.ego_mod = s_unwrapped, s_mod
        _, T, N, kap = cl.at(s_mod)
        i_s = int(round(s_mod / cl.ds)) % cl.n
        psi = math.atan2(float(forward @ cl.Ns[i_s]), float(forward @ cl.Ts[i_s]))
        state = env.vehicle_state()
        v = state["speed_kmh"] / 3.6
        steer_now = state["steering_deg"]
        ego = EgoState(s_unwrapped, d, psi, v, float(kap), hw, t, steer_now)
        road = road_model(cl, pos, forward, right, s_mod, hw)
        tracks = []
        for tr in tracks_all:
            rel = wrap(tl.travel[min(step, tl.steps), tr.id] % cl.L - s_mod, cl.L)
            if -30.0 < rel < 90.0:
                tracks.append(tr)
        stop_rel = wrap(sig["stop_s"] - s_mod, cl.L)
        crossed = sig["id"] in env._crossed_signals
        if not crossed and -1.0 < stop_rel < C.SIGNAL_RANGE:
            signal.red = signal_is_red(sig, step)
            signal.stop_s = s_unwrapped + stop_rel
            if signal.t_trigger is None and signal.red and stop_rel - C.FRONT_X <= C.SIGNAL_ZONE:
                signal.t_trigger = t
        else:
            signal.red, signal.stop_s = False, None
        if len(plan_hist) == plan_hist.maxlen and v > 15:   # 0.2초 전 계획과 지금 자리의 차(추종 오차)
            s_old, path_old = plan_hist[0]
            e_now = d - float(np.interp(s_unwrapped - s_old, np.arange(len(path_old)), path_old))
            track_err.append((abs(e_now), abs(kap), e_now * (1 if kap > 0 else -1), v))
        t0 = time.perf_counter()
        plan = planner.plan(ego, road, tracks, signal, t)
        plan_hist.append((s_unwrapped, plan.path_d.copy()))
        if C.LOOK_MODE == 3:
            steer = track(ego, plan, planner.kgrid_ff, steer_now)
        else:
            steer, _, _ = pursuit(road, plan, v, steer_now, planner.kgrid_ff if C.RATE_KGRID else planner.kgrid)
        steer, speed, why = safety_check(ego, road, tracks, t, steer_now, steer, plan.speed)
        speed_kmh = limit_accel(speed * 3.6, v * 3.6, max(abs(steer), abs(steer_now)))
        command = safe_command(steer, speed_kmh)
        ms.append((time.perf_counter() - t0) * 1000)
        reasons[plan.reason + ("+" + why if why else "")] += 1
        lost[plan.reason.split("_")[0] if plan.reason.startswith("signal") else plan.reason] += 0.02 * max(0.0, 1.0 - v / (100 / 3.6))
        if plan.reason == "follow" or plan.reason.startswith("corridor10") or plan.reason == "signal_blocked":
            w = planner.__dict__.get("why")
            whys[f"{plan.reason.split('_')[0]}:{w[0] if w else None}"] += 1
        if trace:
            if step == 0:
                kc_hist = collections.deque(maxlen=6)
            kc_hist.append((a, pos.copy(), float(np.arctan2(cl.Ts[i_s][1], cl.Ts[i_s][0])), s_unwrapped))
            a0, p0, th0, s0_ = kc_hist[0]
            dist_ = float(np.linalg.norm(pos - p0))
            kc_now = -((a - a0 + math.pi) % (2 * math.pi) - math.pi) / max(dist_, 1e-6)
            kr_now = -(((kc_hist[-1][2] - th0) + math.pi) % (2 * math.pi) - math.pi) / max(s_unwrapped - s0_, 1e-6)
        if trace and trace[0] <= t <= trace[1] and step % trace[2] == 0:
            near = sorted(tracks, key=lambda tr: abs(tr.now(t)[0] - s_unwrapped))[:3]
            print(f"t={t:.2f} s={s_unwrapped:.1f} d={d:+.2f} psi={math.degrees(psi):+.1f} v={v * 3.6:.0f} st={steer_now:+.1f} "
                  f"cmd=({command[0]:+.1f},{command[1]:.0f}) {plan.reason}{'+' + why if why else ''} "
                  f"p6={plan.offset(6):+.2f} p15={plan.offset(15):+.2f} on={int(env._on_road())} k={kap:+.3f} kc={kc_now:+.3f} kroad={kr_now:+.3f} tr={getattr(track, 'terms', None)} env={getattr(pursuit, 'env', None)} "
                  f"sig=({int(signal.red)},{'' if signal.stop_s is None else round(signal.stop_s - s_unwrapped, 1)}) why={planner.__dict__.get('why')} "
                  f"boxes={[(b.tid, round(b.s_a, 1), round(b.s_b, 1), round(b.lo, 2), round(b.hi, 2)) for b in plan.boxes[:3]]} "
                  f"near={[(tr.id, tr.vehicle_type[:4], [round(x - (s_unwrapped if i < 2 else 0), 1) for i, x in enumerate(tr.now(t))]) for tr in near]}",
                  file=sys.stderr)
        before_c, before_v = info.get("collision_count", 0), info.get("traffic_violations", 0)
        _, _, term, trunc, info = env.step(list(command))
        if first_off is None and not env._on_road():
            first_off = dict(t=round(t, 2), s=round(s_unwrapped, 1), v=round(v * 3.6), d=round(d, 2), psi=round(math.degrees(psi), 1),
                             kappa=round(float(kap), 3), reason=plan.reason)
        if info.get("collision_count", 0) > before_c or info.get("traffic_violations", 0) > before_v:
            kind = "collision" if info.get("collision_count", 0) > before_c else "red_light"
            detail = dict(kind=kind, t=round(t, 2), s=round(s_unwrapped, 1), v=round(v * 3.6), d=round(d, 2),
                          psi=round(math.degrees(psi), 1), reason=plan.reason, why=why, cmd=[round(x, 1) for x in command])
            if kind == "collision":
                near = []
                for tr in tracks:
                    sr, sf, lo, hi = tr.now(t)
                    gap_s = max(sr - (s_unwrapped + C.FRONT_X), (s_unwrapped + C.REAR_X) - sf, 0.0)
                    gap_d = max(lo - (d + C.HALF_WIDTH), (d - C.HALF_WIDTH) - hi, 0.0)
                    row = min(step, tl.steps)
                    dlat = float(tl.lateral[min(row + 5, tl.steps), tr.id] - tl.lateral[max(row - 5, 0), tr.id]) / 0.2 * sign
                    near.append((gap_s + gap_d, dict(kind=tr.vehicle_type, rel=[round(sr - s_unwrapped, 1), round(sf - s_unwrapped, 1)],
                                                     lat=[round(lo, 2), round(hi, 2)], dlat=round(dlat, 2),
                                                     side=plan.sides.get(tr.id), prev_side=planner.sides.get(tr.id))))
                near.sort(key=lambda x: x[0])
                detail["vehicle"] = near[0][1] if near else None
                hit = [e.get("object_id") for e in env.metrics.events if e.get("kind") == "collision"][-1:]
                if hit:
                    detail["hit_id"] = hit[0]
                    for tr in tracks_all:
                        if tr.id == hit[0] or obs[tr.id].get("id") == hit[0]:
                            sr, sf, lo, hi = tr.now(t)
                            detail["hit"] = dict(kind=tr.vehicle_type, rel=[round(sr - s_unwrapped, 1), round(sf - s_unwrapped, 1)],
                                                 lat=[round(lo, 2), round(hi, 2)], in_tracks=tr in tracks)
                detail["boxes"] = [dict(tid=b.tid, s=[round(b.s_a, 1), round(b.s_b, 1)], block=[round(b.lo, 2), round(b.hi, 2)])
                                   for b in plan.boxes[:3]]
            else:
                detail["signal"] = dict(t_trigger=signal.t_trigger, green_step=sig.get("green_step"), trigger_step=sig.get("trigger_step"))
            events.append(detail)
            if verbose:
                print(json.dumps(detail, ensure_ascii=False), file=sys.stderr)
        if term or trunc:
            break
    total = sum(reasons.values())
    ms_sorted = sorted(ms)
    return dict(seed=seed, half_width=round(hw, 2), weather=map_layout(seed)["weather"],
                end=info.get("termination_reason"), lap=info.get("lap_time"), lane=round(info.get("lane_reward", 0.0), 2),
                progress=round(info.get("progress", 0.0), 2),
                collisions=info.get("collision_count"), violations=info.get("traffic_violations"), first_off=first_off,
                events=events[:10], speed_by={k: round(v / total, 3) for k, v in reasons.most_common(8)}, lost_by={k: round(v, 2) for k, v in lost.items()},
                why_by={k: round(v / total, 3) for k, v in whys.most_common(6)},
                track_p95=round(float(np.percentile([e[0] for e in track_err], 95)), 3) if track_err else None,
                track_p95_curve=round(float(np.percentile([e[0] for e in track_err if e[1] > 0.05] or [0.0], 95)), 3),
                track_in_curve=round(float(np.median([e[2] for e in track_err if e[1] > 0.05] or [0.0])), 3),
                track_max=round(max([e[0] for e in track_err], default=0.0), 2),
                ms_mean=round(sum(ms) / len(ms), 3), ms_p99=round(ms_sorted[int(0.99 * (len(ms) - 1))], 3),
                ms_max=round(ms_sorted[-1], 2), wall=round(time.time() - started, 1))


def summarize(rows, label=""):
    done = [r for r in rows if r["end"] == "finished"]
    clean = [r for r in done if r["collisions"] == 0 and r["violations"] == 0 and r["lane"] >= 99.99]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    fails = collections.Counter(r["end"] for r in rows if r["end"] != "finished")
    return (f"{label} 맵 {len(rows)} 완주 {len(done)} 깨끗 {len(clean)} 평균 랩 {mean([r['lap'] for r in done]):.2f}초 "
            f"충돌 {sum(r['collisions'] for r in rows)} 위반 {sum(r['violations'] for r in rows)} "
            f"유지율 {mean([r['lane'] for r in rows]):.2f}% 실패 {dict(fails)} "
            f"추종오차 p95 {mean([r['track_p95'] or 0 for r in rows]):.2f}(곡선 {mean([r['track_p95_curve'] for r in rows]):.2f}, 안쪽 중앙값 {mean([r['track_in_curve'] for r in rows]):+.2f}) 최대 {max(r['track_max'] for r in rows):.2f}m "
            f"계획+제어 {mean([r['ms_mean'] for r in rows]):.2f}ms(p99 {max(r['ms_p99'] for r in rows):.2f}, 최대 {max(r['ms_max'] for r in rows):.1f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="gt")
    parser.add_argument("--sets", type=int, nargs="*", default=list(SETS))
    parser.add_argument("--per-weather", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--empty", action="store_true", help="방해 차량을 치운 트랙(곡선·신호·제어만)")
    parser.add_argument("--trace", type=float, nargs=3, metavar=("T0", "T1", "EVERY"), help="맵 하나의 프레임 기록(stderr)")
    args = parser.parse_args()
    seeds = args.seeds or [s for base in args.sets for s in pick_seeds(args.per_weather, base)]
    trace = None if args.trace is None else (args.trace[0], args.trace[1], max(int(args.trace[2]), 1))
    jobs = [(s, args.set, args.verbose, args.empty, trace) for s in seeds]
    started = time.time()
    if len(jobs) == 1:
        rows = [run_lap(jobs[0])]
    else:
        with Pool(min(args.workers, len(jobs))) as pool:
            rows = pool.map(run_lap, jobs, chunksize=1)
    for r in rows:
        bad = r["end"] != "finished" or r["collisions"] or r["violations"] or r["lane"] < 99.99
        if bad or args.verbose:
            print(f"  {'FAIL' if bad else 'OK  '} {r['seed']} hw {r['half_width']} {r['weather']}: {r['end']} lap {r['lap']} "
                  f"lane {r['lane']} 충돌 {r['collisions']} 위반 {r['violations']} by {r['speed_by']}")
            print(f"        why {r['why_by']}")
            if r["first_off"] and r["lane"] < 99.99:
                print(f"        첫 이탈 {r['first_off']}")
            for e in r["events"]:
                print(f"        {json.dumps(e, ensure_ascii=False)}")
    print(summarize(rows, f"[{args.name}] set={args.set}") + f"  ({time.time() - started:.0f}초)")
    lost_all = collections.Counter()
    for r in rows:
        if r.get("lap"):
            lost_all.update(r.get("lost_by", {}))
    n_fin = max(sum(1 for r in rows if r.get("lap")), 1)
    print("  완주 맵 평균 잃은 시간(초): " + ", ".join(f"{k} {v / n_fin:.2f}" for k, v in lost_all.most_common(10)))
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}_gt_{args.name}.json"
    out.write_text(json.dumps(dict(overrides=args.set, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"결과: {out}")


if __name__ == "__main__":
    main()
