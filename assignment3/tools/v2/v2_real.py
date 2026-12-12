"""v2 실제 인식 실험대(설계 6.1 단계 2·3, 개발 도구, 제출 ZIP 제외).

v2 Driver(SegNet → 장면 해석 → 상태 추정 v2 → 계획 → 제어)로 한 바퀴를 돌고, 주행 결과와 함께
상태 추정을 정답과 비교한다. 정답은 이 도구 안에서 비교에만 쓴다(주행 판단에는 안 들어간다).

비교 항목(내 차 기준 상대값으로 잰다: 인식 도로 좌표와 정답 도로 좌표의 원점 차이를 빼기 위해)
- 내 차: d, ψ 오차, 2초 동안 s 증가량 오차
- 차량: 정답 차량마다 맞는 트랙을 찾아 뒷면 s 오차, 횡중심 오차, 못 찾은 비율. 옆(앞뒤로 내 차체와 겹침)과 앞을 나눈다
- 오토바이 예측: τ초 뒤 정답 횡범위가 예측 횡범위를 벗어난 거리(0이면 안에 있음)
- 신호: 정지선 위치 오차, 15m 진입 시각 오차
- 충돌: 상대 차량의 정답 위치와 그 차량 트랙의 추정 위치

예 (assignment1 venv python, assignment3/에서)
    python tools/v2/v2_real.py --name base --workers 6          128맵
    python tools/v2/v2_real.py --seeds 6000001 --verbose
결과: data/v2_runs/<시각>_real_<이름>.json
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import v2_gt  # noqa: E402
from v2_gt import Centerline, Context, GTTrack, extents, wrap, pick_seeds, SETS, RUNS, DT  # noqa: E402

_WORKER = {}
TAUS = (0.5, 1.0)


def apply_overrides(pairs):
    from autodrive import config as c07
    v2_pairs = []
    for pair in pairs:
        key, value = pair.split("=", 1)
        if key.startswith("v07."):
            key = key[4:]
            old = getattr(c07, key)
            setattr(c07, key, type(old)(float(value)) if not isinstance(old, str) else value)
        else:
            v2_pairs.append(pair)
    v2_gt.apply_overrides(v2_pairs)


def _init(overrides):
    from assignment3_sim import FinalDrivingEnv
    import autodrive.driver
    from autodrive.perception.segnet import SegModel
    apply_overrides(overrides)
    _WORKER["env"] = FinalDrivingEnv(render_camera=True)
    _WORKER["model"] = SegModel(A3 / "models" / "segnet.pt", benchmark=False)


class OracleTrack:
    """정답 차량을 추정기 좌표(내 s 추정, 인식 도로 d)로 옮긴 트랙(진단: 차량 추정 오차를 뺀 실험)."""

    def __init__(self, gt, frame):
        self.gt, self.frame = gt, frame
        self.id, self.kind, self.vehicle_type = gt.id, gt.kind, gt.vehicle_type

    def predict(self, times):
        sr, sf, lo, hi = self.gt.predict(times)
        ds, dd = self.frame["ds"], self.frame["dd"]
        return sr + ds, sf + ds, lo + dd, hi + dd

    def now(self, t):
        sr, sf, lo, hi = self.predict(np.array([t]))
        return float(sr[0]), float(sf[0]), float(lo[0]), float(hi[0])


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 3) if len(xs) else None


def run(job):
    seed, verbose, trace, oracle, truth_motion = job
    from assignment3_scene import RoadGeometry
    from assignment3_sim import map_layout
    from autodrive.v2 import config as C
    from autodrive.v2.driver import Driver

    env, model = _WORKER["env"], _WORKER["model"]
    started = time.time()
    rgb, info = env.reset(seed=seed)
    geo = RoadGeometry(env.track, env.half_width)
    cl = Centerline(geo)
    tl = env._traffic_timeline
    obs = env.scenario["obstacles"]
    sig = env.scenario["signals"][0]
    beta0 = np.asarray(env.track, float)[0, 1]
    _, _, n0, _ = cl.at(geo.starts[0])
    sign = 1.0 if n0 @ np.array([math.cos(beta0), math.sin(beta0)]) > 0 else -1.0
    ext = extents(tl, geo, obs)
    ctx = Context()
    ctx.L, ctx.kappa, ctx.ds = cl.L, cl.kappa, cl.ds
    truth = [GTTrack(i, o, tl, ext, sign, ctx) for i, o in enumerate(obs)]
    driver = Driver(model)
    frame = dict(ds=0.0, dd=0.0)
    if oracle:
        oracle_tracks = [OracleTrack(g, frame) for g in truth]
        real_update = driver.world.update

        def update(t_, speed_, steer_, scene_):
            ego_, tracks_, signal_ = real_update(t_, speed_, steer_, scene_)
            frame["ds"] = driver.world.s - ctx.ego_s
            frame["dd"] = float(scene_.road.offset) - frame["d_true"]
            near_ = [o for o in oracle_tracks if -30.0 < o.gt.now(t_)[0] - ctx.ego_s < 90.0]
            return ego_, near_, signal_
        driver.world.update = update

    import autodrive.v2.driver as v2driver
    from autodrive.driver import ego_motion as model_motion
    if truth_motion:
        # 장면 해석기에 정답 내 차 움직임을 준다(도로 모델 근처 오차가 오도메트리 탓인지 가르기)
        v2driver.ego_motion = lambda speed_, steer_, dt_: frame.get("motion", (0.0, 0.0, 0.0))
    else:
        v2driver.ego_motion = model_motion
    prev_pose = None
    hint, s_prev_mod, s_true = 0, None, 0.0
    reasons, lost, whys = collections.Counter(), collections.Counter(), collections.Counter()
    err = collections.defaultdict(list)        # 이름 → 값 목록
    hist_s = collections.deque(maxlen=101)     # (s_est, s_true) 2초
    pending = []                               # 오토바이 예측: (도착 step, 정답 id, 예측 lo, hi(정답 도로 좌표))
    events, ms = [], []
    heights, kinds = collections.defaultdict(list), collections.defaultdict(collections.Counter)
    collisions, violations = 0, 0
    trigger_true, trigger_done = None, False
    first_off = None
    step = 0
    while True:
        t = step * DT
        hull = env.car.hull
        pos = np.asarray(hull.position, float)
        a = float(hull.angle)
        forward = np.array((-math.sin(a), math.cos(a)))
        s_mod, d_true, hint = cl.project(pos, hint)
        s_true = 0.0 if s_prev_mod is None else s_true + wrap(s_mod - s_prev_mod, cl.L)
        s_prev_mod = s_mod
        ctx.ego_s, ctx.ego_mod = s_true, s_mod
        i_s = int(round(s_mod / cl.ds)) % cl.n
        psi_true = math.atan2(float(forward @ cl.Ns[i_s]), float(forward @ cl.Ts[i_s]))
        state = env.vehicle_state()
        frame["d_true"] = d_true
        if prev_pose is not None:
            p0, a0 = prev_pose
            f0 = np.array((-math.sin(a0), math.cos(a0)))
            r0 = np.array((math.cos(a0), math.sin(a0)))
            frame["motion"] = (float((pos - p0) @ f0), float((pos - p0) @ r0), -(a - a0))
        prev_pose = (pos.copy(), a)
        t0 = time.perf_counter()
        command = driver.step(rgb, state["speed_kmh"], state["steering_deg"], t)
        ms.append((time.perf_counter() - t0) * 1000)
        last = driver.last
        reason = last.get("reason", "error")
        reasons[reason] += 1
        if reason.startswith(("follow", "corridor10", "signal_blocked")):
            w = driver.planner.__dict__.get("why")
            whys[f"{reason.split('_')[0].split('+')[0]}:{w[0] if w else None}"] += 1
        v = state["speed_kmh"] / 3.6
        lost[reason.split("+")[0].split("_")[0] if reason.startswith("signal") else reason.split("+")[0]] += DT * max(0.0, 1 - v / (100 / 3.6))
        world = driver.world
        if "error" not in last:
            d_est, psi_est = float(last["d"]), float(last["psi"])
            off = d_est - d_true                         # 인식 도로 좌표 − 정답 도로 좌표 (내 자리에서)
            err["ego_d"].append(abs(off))
            err["ego_psi"].append(abs(math.degrees(psi_est - psi_true)))
            if "d_raw" in last:
                err["ego_d_raw"].append(abs(float(last["d_raw"]) - d_true))
                err["ego_psi_raw"].append(abs(math.degrees(float(last["psi_raw"]) - psi_true)))
                if v < 20 / 3.6:
                    err["ego_d_slow"].append(abs(off))
                    err["ego_d_raw_slow"].append(abs(float(last["d_raw"]) - d_true))
                    err["ego_psi_slow"].append(abs(math.degrees(psi_est - psi_true)))
                    err["ego_psi_raw_slow"].append(abs(math.degrees(float(last["psi_raw"]) - psi_true)))
            hist_s.append((world.s, s_true))
            if len(hist_s) == hist_s.maxlen and v > 3:
                err["ego_s2"].append(abs((hist_s[-1][0] - hist_s[0][0]) - (hist_s[-1][1] - hist_s[0][1])))
            # 내 차 d 오차를 옆 차량 쪽 부호로(+ = 차량에서 먼 쪽으로 잘못 봄). 옆에 큰 차가 가리면 중심선이 그쪽으로 끌리는지
            side_c = [((g_lo + g_hi) / 2 - d_true) for g_sr, g_sf, g_lo, g_hi in (g.now(t) for g in truth)
                      if g_sr - s_true < 6.0 and g_sf - s_true > -6.0 and abs((g_lo + g_hi) / 2 - d_true) < 5.0]
            if v > 15 / 3.6:
                if side_c:
                    c0 = min(side_c, key=abs)
                    err["ego_d_away_side"].append((d_est - d_true) * (-1.0 if c0 > 0 else 1.0))
                else:
                    err["ego_d_signed_clear"].append(d_est - d_true)
            # 차량: 정답마다 트랙 찾기
            tracks = list(world.tracks)
            for gt in truth:
                sr, sf, lo, hi = gt.now(t)
                rel_r, rel_f = sr - s_true, sf - s_true
                if not (-12.0 < rel_r < 45.0) or rel_f < -5.0:
                    continue
                side = rel_r < C.FRONT_X and rel_f > C.REAR_X
                cat = ("moto" if gt.kind == "moto" else "car") + ("_side" if side else "_ahead")
                c_true = (lo + hi) / 2 - d_true
                best, best_cost = None, 1e9
                for tr in tracks:
                    e_s = (tr.s_back - world.s) - rel_r
                    tlo, thi = tr.box()
                    e_d = ((tlo + thi) / 2 - d_est) - c_true
                    if abs(e_s) < 8.0 and abs(e_d) < 2.5 and abs(e_s) + abs(e_d) < best_cost:
                        best, best_cost = (tr, e_s, e_d), abs(e_s) + abs(e_d)
                if best is None:
                    err["miss_" + cat].append(1.0)
                    continue
                err["miss_" + cat].append(0.0)
                tr, e_s, e_d = best
                err["s_" + cat].append(abs(e_s))
                err["d_" + cat].append(abs(e_d))
                err["pos_" + cat].append(math.hypot(e_s, e_d))
                e_front = (tr.s_front - world.s) - rel_f
                err["back_" + cat].append(e_s)
                err["lat_" + cat].append(e_d)
                err["front_" + cat].append(e_front)
                if tr.height is not None and step % 10 == 0:
                    heights[gt.vehicle_type].append(tr.height)
                    kinds[gt.vehicle_type][tr.kind] += 1
                if gt.kind == "moto" and step % 5 == 0:
                    for tau in TAUS:
                        _, _, plo, phi = tr.predict(np.array([t + tau]))
                        pending.append((step + int(round(tau / DT)), tau, gt.id, float(plo[0]) - off, float(phi[0]) - off))
            due = [p for p in pending if p[0] == step]
            pending = [p for p in pending if p[0] > step]
            for _, tau, gid, plo, phi in due:
                _, _, lo, hi = truth[gid].now(t)
                err[f"moto_pred{tau}"].append(max(0.0, plo - lo, hi - phi))
                err[f"moto_width{tau}"].append(phi - plo)
            # 신호
            sig_state = world.signal
            stop_true = wrap(sig["stop_s"] - s_mod, cl.L)
            if sig_state.stop_s is not None and world.line_s is not None and -1.0 < stop_true < 40.0:
                err["stop_line"].append(abs((sig_state.stop_s - world.s) - stop_true))
            if trigger_true is None and sig.get("trigger_step") is not None:
                trigger_true = sig["trigger_step"] * DT
            if trigger_true is not None and not trigger_done and (sig_state.t_trigger is not None or t > trigger_true + 1.0):
                trigger_done = True
                if sig_state.t_trigger is not None:
                    err["trigger"].append(sig_state.t_trigger - trigger_true)
                else:
                    err["trigger_missing"].append(1.0)
        if trace and trace[0] <= t <= trace[1] and step % int(trace[2]) == 0:
            near = []
            for gt in truth:
                sr, sf, lo, hi = gt.now(t)
                if -10 < sr - s_true < 40:
                    near.append((gt.id, gt.kind, round(sr - s_true, 1), round(sf - s_true, 1), round(lo - d_true, 2), round(hi - d_true, 2)))
            est = [(tr.id, tr.kind, round(tr.s_back - world.s, 1), round(tr.s_front - world.s, 1),
                    *[round(x - last.get('d', 0), 2) for x in tr.box()], round(tr.vd, 2)) for tr in world.tracks]
            # 인식 중심선 − 정답 중심선의 옆 위치(내 차 좌표, 앞 x에서)
            right = np.array((math.cos(a), math.sin(a)))
            idx = (int(round(s_mod / cl.ds)) + np.arange(int(-5 / cl.ds), int(35 / cl.ds))) % cl.n
            rel_p = cl.P[idx] - pos
            tx, ty = rel_p @ forward, rel_p @ right
            road_m = driver.parser.previous
            xq = np.array([0.0, 3.0, 5.0, 8.0, 12.0, 20.0])
            win = (tx > -6) & (tx < 25)
            def road_error(model):
                if model is None or getattr(model, "pts", None) is None or len(model.pts) < 3 or win.sum() < 3:
                    return None
                mx, my = model.pts[:, 0], model.pts[:, 1]
                o1, o2 = np.argsort(tx[win]), np.argsort(mx)
                return np.round(np.interp(xq, mx[o2], my[o2]) - np.interp(xq, tx[win][o1], ty[win][o1]), 2).tolist()
            road_err = (road_error(road_m), road_error(getattr(world, "road", None)))
            sel = win & (tx > 0)
            if sel.sum() > 3:
                o = np.argsort(tx[sel])
                xs_, ys_ = tx[sel][o], ty[sel][o]
                th_true = [round(math.degrees(math.atan2(np.interp(q + 0.5, xs_, ys_) - np.interp(q - 0.5, xs_, ys_), 1.0)), 1) for q in (0.5, 3.0, 5.0, 8.0)]
                road_err = road_err + (th_true, getattr(world, "fix_info", None))
            print(f"t={t:.2f} v={v * 3.6:.0f} d={d_true:+.2f}/{last.get('d', 0):+.2f} psi={math.degrees(psi_true):+.1f}/{math.degrees(last.get('psi', 0)):+.1f} "
                  f"k={float(cl.kappa[i_s]):+.3f} roaderr={road_err} vis={getattr(road_m, 's_visible', None) and round(road_m.s_visible, 1)} "
                  f"cmd=({command[0]:+.1f},{command[1]:.0f}) {reason} red={last.get('red')} stop={last.get('stop')} "
                  f"lim={last.get('limits')} knots={last.get('knots')} why={driver.planner.__dict__.get('why')}\n   truth(rel)={near}\n   est(rel)={est}", file=sys.stderr)
        rgb, _, term, trunc, info = env.step(list(command))
        if first_off is None and not env._on_road():
            first_off = dict(t=round(t, 2), v=round(v * 3.6), d=round(d_true, 2), d_est=round(last.get("d", 0.0), 2),
                             psi=round(math.degrees(psi_true), 1), psi_est=round(math.degrees(last.get("psi", 0.0)), 1),
                             hw=round(float(env.half_width), 2), w_est=round(last.get("width", 0.0), 2), reason=reason,
                             cmd=[round(x, 1) for x in command], road=last.get("road"))
        if info["collision_count"] > collisions or info["traffic_violations"] > violations:
            kind = "collision" if info["collision_count"] > collisions else "red_light"
            detail = dict(kind=kind, t=round(t, 2), v=round(v * 3.6), d=round(d_true, 2), d_est=round(last.get("d", 0.0), 2),
                          psi=round(math.degrees(psi_true), 1), reason=reason, cmd=[round(x, 1) for x in command])
            if kind == "collision":
                hit = [e.get("object_id") for e in env.metrics.events if e.get("kind") == "collision"][-1:]
                if hit:
                    gid = int(str(hit[0]).split("_")[1].split(":")[0])
                    sr, sf, lo, hi = truth[gid].now(t)
                    detail["hit"] = dict(kind=truth[gid].vehicle_type, rel=[round(sr - s_true, 1), round(sf - s_true, 1)],
                                         lat=[round(lo - d_true, 2), round(hi - d_true, 2)])
                    off = last.get("d", 0.0) - d_true
                    cands = []
                    for tr in world.tracks:
                        tlo, thi = tr.box()
                        cands.append((abs((tr.s_back - world.s) - (sr - s_true)) + abs((tlo + thi) / 2 - off - (lo + hi) / 2),
                                      dict(kind=tr.kind, rel=[round(tr.s_back - world.s, 1), round(tr.s_front - world.s, 1)],
                                           lat=[round(tlo - last.get("d", 0.0), 2), round(thi - last.get("d", 0.0), 2)],
                                           seen_ago=round(t - tr.last_seen, 2), vd=round(tr.vd, 2))))
                    cands.sort(key=lambda x: x[0])
                    detail["track"] = cands[0][1] if cands and cands[0][0] < 6.0 else None
            else:
                detail["signal"] = dict(t_trigger=world.signal.t_trigger, trigger_true=trigger_true, stop=last.get("stop"))
            events.append(detail)
            if verbose:
                print(json.dumps(detail, ensure_ascii=False), file=sys.stderr)
            collisions, violations = info["collision_count"], info["traffic_violations"]
        step += 1
        if term or trunc:
            break
    total = sum(reasons.values())
    ms_sorted = sorted(ms)
    stats = {}
    for k, xs in err.items():
        if k.startswith("miss_") or k == "trigger_missing":
            stats[k] = round(float(np.mean(xs)), 3)
        else:
            stats[k] = dict(n=len(xs), p50=pct(xs, 50), p90=pct(xs, 90))
    return dict(seed=seed, half_width=round(float(env.half_width), 2), weather=map_layout(seed)["weather"],
                end=info.get("termination_reason"), lap=info.get("lap_time"), lane=round(info.get("lane_reward", 0.0), 2),
                progress=round(info.get("progress", 0.0), 2), collisions=info.get("collision_count"),
                violations=info.get("traffic_violations"), events=events[:10], first_off=first_off,
                speed_by={k: round(x / total, 3) for k, x in reasons.most_common(8)}, why_by={k: round(x / total, 3) for k, x in whys.most_common(8)},
                lost_by={k: round(x, 2) for k, x in lost.items()}, stats=stats,
                heights={k: [round(x, 2) for x in v] for k, v in heights.items()}, kinds={k: dict(v) for k, v in kinds.items()}, raw={k: [round(x, 3) for x in xs[::3]] for k, xs in err.items()},
                ms_mean=round(sum(ms) / len(ms), 2), ms_p99=round(ms_sorted[int(0.99 * (len(ms) - 1))], 2),
                wall=round(time.time() - started, 1))


def summarize(rows, label=""):
    done = [r for r in rows if r["end"] == "finished"]
    clean = [r for r in done if r["collisions"] == 0 and r["violations"] == 0 and r["lane"] >= 99.99]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    fails = collections.Counter(r["end"] for r in rows if r["end"] != "finished")
    return (f"{label} 맵 {len(rows)} 완주 {len(done)} 깨끗 {len(clean)} 평균 랩 {mean([r['lap'] for r in done]):.2f}초 "
            f"충돌 {sum(r['collisions'] for r in rows)} 위반 {sum(r['violations'] for r in rows)} "
            f"유지율 {mean([r['lane'] for r in rows]):.2f}% 실패 {dict(fails)} 한 프레임 {mean([r['ms_mean'] for r in rows]):.1f}ms(p99 최대 {max(r['ms_p99'] for r in rows):.1f})")


def pooled(rows):
    """모든 맵의 표본을 합친 오차 분포."""
    allv = collections.defaultdict(list)
    for r in rows:
        for k, xs in r["raw"].items():
            allv[k] += xs
    lines = []
    for k in sorted(allv):
        xs = allv[k]
        if k.startswith(("front_", "back_", "lat_", "ego_d_away", "ego_d_signed")) or k == "trigger":
            lines.append(f"  {k:22s} p10 {np.percentile(xs, 10):+.2f} p50 {np.percentile(xs, 50):+.2f} p90 {np.percentile(xs, 90):+.2f} (n={len(xs)})")
        elif k.startswith("miss_") or k == "trigger_missing":
            lines.append(f"  {k:22s} 비율 {np.mean(xs):.3f} (n={len(xs)})")
        else:
            lines.append(f"  {k:22s} p50 {np.percentile(xs, 50):.2f} p90 {np.percentile(xs, 90):.2f} (n={len(xs)})")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="real")
    parser.add_argument("--sets", type=int, nargs="*", default=list(SETS))
    parser.add_argument("--per-weather", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="v2 설정(v07 설정은 v07.KEY)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--trace", type=float, nargs=3, metavar=("T0", "T1", "EVERY"))
    parser.add_argument("--truth-motion", action="store_true", help="장면 해석기에 정답 내 차 움직임을 준다")
    parser.add_argument("--oracle-tracks", action="store_true", help="계획기에 정답 차량(추정기 좌표로 옮김)을 준다")
    args = parser.parse_args()
    seeds = args.seeds or [s for base in args.sets for s in pick_seeds(args.per_weather, base)]
    started = time.time()
    jobs = [(s, args.verbose, args.trace, args.oracle_tracks, args.truth_motion) for s in seeds]
    if len(seeds) == 1:
        _init(args.set)
        rows = [run(jobs[0])]
    else:
        with Pool(min(args.workers, len(seeds)), initializer=_init, initargs=(args.set,)) as pool:
            rows = pool.map(run, jobs, chunksize=1)
    for r in rows:
        if r["collisions"] or r["violations"] or r["end"] != "finished":
            lap = f"{r['lap']:.1f}" if r["lap"] else "-"
            print(f"  FAIL {r['seed']} {r['weather']}: {r['end']} lap {lap} prog {r['progress']} 충돌 {r['collisions']} 위반 {r['violations']} by {r['speed_by']}")
            if r.get("first_off"):
                print(f"        첫 이탈 {r['first_off']}")
            for e in r["events"]:
                print(f"        {json.dumps(e, ensure_ascii=False)}")
    print(summarize(rows, f"[{args.name}] set={args.set}") + f"  ({time.time() - started:.0f}초)")
    lost_all = collections.Counter()
    done = [r for r in rows if r.get("lap")]
    for r in done:
        lost_all.update(r["lost_by"])
    print("  완주 맵 평균 잃은 시간(초): " + ", ".join(f"{k} {x / max(len(done), 1):.2f}" for k, x in lost_all.most_common(10)))
    why_all = collections.Counter()
    for r in rows:
        why_all.update(r.get("why_by", {}))
    print("  막힌 이유(프레임 비율 평균): " + ", ".join(f"{k} {x / len(rows):.3f}" for k, x in why_all.most_common(10)))
    print(pooled(rows))
    hs = collections.defaultdict(list)
    kc = collections.defaultdict(collections.Counter)
    for r in rows:
        for k, v in r.get("heights", {}).items():
            hs[k] += v
        for k, v in r.get("kinds", {}).items():
            kc[k].update(v)
    for k in sorted(hs):
        print(f"  높이 {k:22s} p10 {np.percentile(hs[k], 10):.2f} p50 {np.percentile(hs[k], 50):.2f} p90 {np.percentile(hs[k], 90):.2f} (n={len(hs[k])}) 분류 {dict(kc[k])}")
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}_real_{args.name}.json"
    out.write_text(json.dumps(dict(overrides=args.set, rows=rows), ensure_ascii=False), encoding="utf-8")
    print(f"결과: {out}")


if __name__ == "__main__":
    main()
