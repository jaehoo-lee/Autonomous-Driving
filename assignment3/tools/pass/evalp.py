"""멈칫 비교 평가: eval_drive와 같은 방식으로 여러 맵을 돌리고 멈칫 지표를 더한다.

멈칫 지표
- slow: 출발 2초 뒤, 신호 때문이 아닌데 40km/h 아래로 달린 시간(초)
- dip: 신호 때문이 아닌데 명령 속도가 60 아래로 떨어진 횟수(60 위에서 내려올 때 1회)

예: python tools/pass/evalp.py base --n 32 --workers 6 --set PIPELINE=v2
결과: data/pass/runs/<이름>.json
"""
import argparse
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

OUT = A3 / "data" / "pass" / "runs"


TRUTH_MOTION = os.environ.get("PASS_TRUTH_MOTION") == "1"
TRUTH_ROAD = os.environ.get("PASS_TRUTH_ROAD") == "1"     # 진단 전용: 도로·내 위치를 정답으로(차량 검출은 카메라 그대로)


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

        def truth_road(labels, motion, dt):
            hull = env.car.hull
            pos = np.asarray(hull.position, float)
            a = float(hull.angle)
            fwd, right = np.array((-math.sin(a), math.cos(a))), np.array((math.cos(a), math.sin(a)))
            s_mod, _, gt["hint"] = cl.project(pos, gt["hint"])
            return v2_gt.road_model(cl, pos, fwd, right, s_mod, hw)
        driver.parser._road = truth_road
    reasons = collections.Counter()
    slow, dips, high = 0, 0, False
    slow_by = collections.Counter()
    collisions, events, step = 0, [], 0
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
        if info["collision_count"] > collisions:
            collisions = info["collision_count"]
            events.append(dict(t=round(step * 0.02, 2), progress=round(info["progress"], 1), reason=reason))
        if term or trunc:
            break
    total = sum(reasons.values())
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
        print(f"{r['seed']} {r['weather']:>7} w{r['width']:5.2f} {r['end']:>13} lap {r['lap'] or 0:6.1f} col {r['col']} slow {r['slow']:5.1f} dips {r['dips']:2d} {r['by']}")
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
