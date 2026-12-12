"""차량 검출 기하 점검(개발 도구): 한 프레임 검출(바닥점 xs, ys)을 정답 차량 직사각형과 차체 좌표에서 비교한다.

도로 모델 오차가 섞이지 않는다. 차종·거리별로
  뒷면 거리 오차 = 검출 min(x) - 정답 뒷면 x
  가까운 옆면 오차 = 내 차 중심선(x축)에서 검출한 가까운 옆면까지 - 정답 (+면 실제보다 멀게 봄 = 위험)
을 모은다. 주행은 평소처럼 Driver가 한다.

예 (assignment3/에서): python tools/drive/vehicle_check.py --seeds 6000000 6000005 --steps 3000
"""
import argparse
import collections
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
A3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A3))
sys.path.insert(0, str(A3 / "env"))

import numpy as np


def truth_boxes(env):
    hull = env.car.hull
    origin = np.array(hull.position, float)
    forward = np.array(hull.GetWorldVector((0.0, 1.0)), float)
    right = np.array([forward[1], -forward[0]])
    out = []
    for spec in env.scenario["obstacles"]:
        c = np.array((spec["x"], spec["y"]), float)
        a = spec["angle"]
        fwd = np.array([-math.sin(a), math.cos(a)])
        rgt = np.array([fwd[1], -fwd[0]])
        corners = np.array([c + p * spec["length"] / 2 * fwd + q * spec["width"] / 2 * rgt
                            for p, q in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
        rel = corners - origin
        xs, ys = rel @ forward, rel @ right
        if -2 < xs.max() and xs.min() < 40 and np.abs(ys).min() < 12:
            out.append((xs, ys, spec["vehicle_type"].split("_")[0]))
    return out


def run(job):
    seed, steps, every = job
    from assignment3_sim import FinalDrivingEnv
    from autodrive.driver import Driver, load_model
    env = FinalDrivingEnv(render_camera=True)
    rgb, _ = env.reset(seed=seed)
    driver = Driver(load_model())
    rows = []
    for step in range(steps):
        state = env.vehicle_state()
        command = driver.step(rgb, state["speed_kmh"], state["steering_deg"], step * 0.02)
        if step % every == 0 and driver.parser.last_vehicles:
            boxes = truth_boxes(env)
            for v in driver.parser.last_vehicles:
                if v.touches_side or v.touches_bottom or not boxes:
                    continue
                px, py = np.asarray(v.xs[:-2]), np.asarray(v.ys[:-2])
                # 검출 점들과 가장 가까운 정답 차량(차체 좌표)
                def dist(box):
                    bx, by = box[0], box[1]
                    cx, cy = bx.mean(), by.mean()
                    return np.hypot(px.mean() - cx, py.mean() - cy) - max(np.ptp(bx), np.ptp(by)) / 2
                box = min(boxes, key=dist)
                if dist(box) > 3.0:
                    continue
                bx, by, kind = box
                right_side = by.mean() > 0
                near_true = by.min() if right_side else -by.max()
                near_est = py.min() if right_side else -py.max()
                rows.append((kind, float(bx.min()), float(px.min() - bx.min()), float(near_est - near_true),
                             float(np.ptp(py) - np.ptp(by)), seed, round(step * 0.02, 2)))
        rgb, _, terminated, truncated, _ = env.step(command)
        if terminated or truncated:
            break
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[6000000, 6000005, 6000011, 6000002])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with Pool(min(args.workers, len(args.seeds))) as pool:
        rows = [r for part in pool.map(run, [(s, args.steps, args.every) for s in args.seeds]) for r in part]
    q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))] if xs else float("nan")
    print(f"검출 {len(rows)}건 (화면 끝에 걸린 것 제외)")
    groups = collections.defaultdict(list)
    for kind, x, ex, en, ew, *_ in rows:
        groups[(kind, "4-10" if x < 10 else "10-20" if x < 20 else "20-40")].append((ex, en, ew))
    print(f"{'차종':>10} {'거리':>6} {'n':>5} | 뒷면 x 오차 중앙 [10%,90%] | 가까운 옆면 오차 중앙 [10%,90%] | 폭 오차 중앙")
    for key in sorted(groups):
        ex, en, ew = zip(*groups[key])
        print(f"{key[0]:>10} {key[1]:>6} {len(ex):>5} | {q(ex, .5):+.2f} [{q(ex, .1):+.2f},{q(ex, .9):+.2f}] | "
              f"{q(en, .5):+.2f} [{q(en, .1):+.2f},{q(en, .9):+.2f}] | {q(ew, .5):+.2f}")


if __name__ == "__main__":
    main()
