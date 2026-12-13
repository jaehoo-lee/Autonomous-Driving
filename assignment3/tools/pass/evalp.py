"""멈칫 비교 평가: eval_drive와 같은 방식으로 여러 맵을 돌리고 멈칫 지표를 더한다.

멈칫 지표
- slow: 출발 2초 뒤, 신호 때문이 아닌데 40km/h 아래로 달린 시간(초)
- dip: 신호 때문이 아닌데 명령 속도가 60 아래로 떨어진 횟수(60 위에서 내려올 때 1회)

예: python tools/pass/evalp.py base --n 32 --workers 6 --set PIPELINE=v2
결과: data/pass/runs/<이름>.json
"""
import argparse
import math
import collections
import json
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
sys.path.insert(0, str(A3 / "tools" / "drive"))

import eval_drive  # noqa: E402
import numpy as np  # noqa: E402

OUT = A3 / "data" / "pass" / "runs"


TRUTH_MOTION = os.environ.get("PASS_TRUTH_MOTION") == "1"
TRUTH_ROAD = os.environ.get("PASS_TRUTH_ROAD", "")   # 진단 전용(차량 검출은 카메라 그대로)
# "1": 도로 모양·내 위치 모두 정답 / "pose": 카메라 도로 모양 + 정답 내 위치(d, 방향) / "shape": 정답 모양 + 카메라 내 위치


def _center_err(parser, tru):
    """중심점 종류별 [개수, 정답 중심선 대비 평균 횡오차, 가까운(10m 안) 것의 평균 횡오차]."""
    cs, ks = getattr(parser, "last_centers", None), getattr(parser, "last_kinds", None)
    out = {}
    if cs is None or len(cs) == 0 or ks is None or len(ks) != len(cs):
        return out
    ss, dd = tru.project(cs[:, 0], cs[:, 1])
    for k in range(4):
        m = ks == k
        if m.any():
            near = m & (ss < 10.0)
            out[str(k)] = [int(m.sum()), round(float(dd[m].mean()), 2), round(float(dd[near].mean()), 2) if near.any() else None]
    return out


def _repose(road, d_target, h_target):
    """도로 꺾은선을 내 차 원점으로 돌리고 옆으로 밀어 offset·heading을 맞춘다(모양은 그대로)."""
    from autodrive.perception.scene import RoadModel
    pts = road.pts
    for _ in range(3):
        cur = RoadModel(road.valid, road.width, pts, s_visible=road.s_visible, samples=road.samples)
        dth = cur.heading - h_target
        c, s_ = math.cos(dth), math.sin(dth)
        pts = pts @ np.array([[c, s_], [-s_, c]])
        cur = RoadModel(road.valid, road.width, pts, s_visible=road.s_visible, samples=road.samples)
        probe = RoadModel(road.valid, road.width, pts + np.array([0.0, 0.1]), s_visible=road.s_visible)
        gain = (probe.offset - cur.offset) / 0.1
        if abs(gain) > 1e-3:
            pts = pts + np.array([0.0, (d_target - cur.offset) / gain])
    return RoadModel(road.valid, road.width, pts, s_visible=road.s_visible, samples=road.samples)


def run(seed):
    import math
    import numpy as np
    import autodrive.driver as drv
    import autodrive.v2.driver as drv2
    from autodrive.driver import make_driver
    frame = {}
    if TRUTH_MOTION:     # 진단 전용: 장면 해석기에 정답 내 차 움직임
        drv.ego_motion = lambda *a, **k: frame.get("motion", (0.0, 0.0, 0.0))
        drv2.ego_motion = drv.ego_motion
    prev = None
    env, model = eval_drive._WORKER["env"], eval_drive._WORKER["model"]
    rgb, info = env.reset(seed=seed)
    driver = make_driver(model)
    if TRUTH_ROAD:
        sys.path.insert(0, str(A3 / "tools" / "v2"))
        import v2_gt
        from assignment3_scene import RoadGeometry
        cl = v2_gt.Centerline(RoadGeometry(env.track, env.half_width))
        hw = float(env.half_width)
        gt = {"hint": 0}
        errlog = []

        def truth_road(labels, motion, dt):
            hull = env.car.hull
            pos = np.asarray(hull.position, float)
            a = float(hull.angle)
            fwd, right = np.array((-math.sin(a), math.cos(a))), np.array((math.cos(a), math.sin(a)))
            s_mod, _, gt["hint"] = cl.project(pos, gt["hint"])
            return v2_gt.road_model(cl, pos, fwd, right, s_mod, hw)
        if TRUTH_ROAD == "1":
            driver.parser._road = truth_road
        else:
            cam_road = driver.parser._road

            def mixed(labels, motion, dt):
                cam = cam_road(labels, motion, dt)
                tru = truth_road(labels, motion, dt)
                if TRUTH_ROAD == "cam":
                    # 측정 전용: 카메라 도로 그대로 쓰고 정답과의 차이를 남긴다
                    def ylat(r, x):
                        return float(np.interp(x, r.pts[:, 0], r.pts[:, 1])) if len(r.pts) > 1 else 0.0
                    errlog.append(dict(t=round(len(errlog) * 0.02, 2), valid=bool(cam.valid), vis=round(float(cam.s_visible), 1),
                                       d=[round(cam.offset, 2), round(tru.offset, 2)], h=round(math.degrees(cam.heading - tru.heading), 1),
                                       y=[round(ylat(cam, x) - ylat(tru, x), 2) for x in (3, 6, 10, 15)],
                                       k=[round(float(np.interp(x, cam.kappa_s, cam.kappa_sgn)), 3) for x in (3, 8, 15)]
                                         + [round(float(np.interp(x, tru.kappa_s, tru.kappa_sgn)), 3) for x in (3, 8, 15)],
                                       on=bool(env._on_road()), v=round(env.vehicle_state()["speed_kmh"]),
                                       c=_center_err(driver.parser, tru)))
                    return cam
                if TRUTH_ROAD == "near":
                    # 정답 모양·위치지만 카메라가 본 거리까지만(그 너머는 직선으로 이어짐, 유효 여부도 카메라 그대로)
                    from autodrive.perception.scene import RoadModel
                    vis = max(cam.s_visible, 4.0)
                    keep = tru.pts[:, 0] <= vis + 1.0
                    if keep.sum() < 3:
                        keep[:3] = True
                    return RoadModel(cam.valid, tru.width, tru.pts[keep], s_visible=cam.s_visible)
                if TRUTH_ROAD == "pose":
                    if not cam.valid:
                        return cam
                    return _repose(cam, tru.offset, tru.heading)
                out = _repose(tru, cam.offset, cam.heading)
                out.valid = cam.valid or True
                return out
            driver.parser._road = mixed
    reasons = collections.Counter()
    slow, dips, high = 0, 0, False
    slow_by = collections.Counter()
    collisions, events, step = 0, [], 0
    sig_est = sig_true = None
    while True:
        st = env.vehicle_state()
        if TRUTH_MOTION:
            pos, a = np.asarray(env.car.hull.position, float), float(env.car.hull.angle)
            if prev is not None:
                p0, a0 = prev
                f0, r0 = np.array((-math.sin(a0), math.cos(a0))), np.array((math.cos(a0), math.sin(a0)))
                frame["motion"] = (float((pos - p0) @ f0), float((pos - p0) @ r0), -(a - a0))
            prev = (pos, a)
        cmd = driver.step(rgb, st["speed_kmh"], st["steering_deg"], step * 0.02)
        reason = driver.last.get("reason", "error")
        reasons[reason] += 1
        sig = reason.startswith("signal")
        if step * 0.02 > 2.0 and not sig and st["speed_kmh"] < 40:
            slow += 1
            slow_by[reason.split("+")[0].rstrip("0123456789")] += 1
        if cmd[1] >= 60:
            high = True
        elif high and not sig and cmd[1] < 60:
            dips += 1
            high = False
        rgb, _, term, trunc, info = env.step(cmd)
        step += 1
        wt = getattr(driver.world, "trigger_t", None)
        if wt is not None and sig_est is None:
            sig_est = (round(wt, 2), round(driver.world.stop_s - driver.world.s - 2.6, 2) if driver.world.stop_s is not None else None)
        sg = env.scenario["signals"][0]
        if sg.get("trigger_step") is not None and sig_true is None:
            sig_true = round(sg["trigger_step"] * 0.02, 2)
        if info["collision_count"] > collisions:
            collisions = info["collision_count"]
            events.append(dict(t=round(step * 0.02, 2), progress=round(info["progress"], 1), reason=reason))
        if term or trunc:
            break
    total = sum(reasons.values())
    with open(A3 / "data" / "pass" / "siglog.txt", "a", encoding="utf-8") as fh:
        fh.write(f"{seed} est {sig_est} true {sig_true}\n")
    if TRUTH_ROAD == "cam":
        (A3 / "data" / "pass" / "roaderr").mkdir(exist_ok=True)
        (A3 / "data" / "pass" / "roaderr" / f"{seed}.jsonl").write_text("\n".join(json.dumps(e) for e in errlog), encoding="utf-8")
    return dict(seed=seed, weather=env.scenario["weather"], width=round(2 * env.half_width, 2), end=info["termination_reason"],
                lap=info["lap_time"], progress=round(info["progress"], 1), lane=round(info["lane_reward"], 2),
                col=info["collision_count"], red=info["traffic_violations"], slow=round(slow * 0.02, 1), dips=dips, slow_by={k: round(v * 0.02, 1) for k, v in slow_by.most_common()},
                by={k: round(v / total, 3) for k, v in reasons.most_common(5)}, col_events=events)


def summarize(name, res):
    fin = [r for r in res if r["end"] == "finished"]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    clean = [r for r in fin if r["col"] == 0 and r["red"] == 0]
    fails = collections.Counter(r["end"] for r in res if r["end"] != "finished")
    return (f"{name:18s} 완주 {len(fin):3d}/{len(res)} 무충돌완주 {len(clean):3d} 충돌 {sum(r['col'] for r in res):3d} "
            f"위반 {sum(r['red'] for r in res)} 랩(완주) {mean([r['lap'] for r in fin]):5.1f} "
            f"slow/맵 {mean([r['slow'] for r in res]):5.1f}s dips/맵 {mean([r['dips'] for r in res]):4.1f} 실패 {dict(fails)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--base", type=int, default=6000000)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    seeds = args.seeds or list(range(args.base, args.base + args.n))
    t0 = time.time()
    with Pool(min(args.workers, len(seeds)), initializer=eval_drive._init, initargs=(args.set,)) as pool:
        res = pool.map(run, seeds, chunksize=1)
    for r in res:
        print(f"{r['seed']} {r['weather']:>7} w{r['width']:5.2f} {r['end']:>13} lap {r['lap'] or 0:6.1f} col {r['col']} red {r['red']} slow {r['slow']:5.1f} dips {r['dips']:2d} {r['by']}")
    agg = collections.Counter()
    for r in res:
        for k, v in r["slow_by"].items():
            agg[k] += v / len(res)
    print("slow_by/맵", {k: round(v, 1) for k, v in agg.most_common(8)})
    print(summarize(args.name, res), f"({time.time() - t0:.0f}s)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.name}.json").write_text(json.dumps(dict(set=args.set, results=res), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
