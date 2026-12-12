"""오도메트리 자료 모으기: v07로 달리며 (속도, 측정 조향, 명령 속도, 정답 dx, dy, dpsi) 를 저장."""
import math, os, sys, json
from pathlib import Path
import numpy as np
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
A3 = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(A3), str(A3 / "env"), str(A3 / "tools" / "drive")]
import eval_drive
from multiprocessing import Pool

def run(seed):
    from autodrive.driver import make_driver
    env, model = eval_drive._WORKER["env"], eval_drive._WORKER["model"]
    rgb, info = env.reset(seed=seed)
    drv = make_driver(model)
    rows, prev, last_cmd, step = [], None, (0.0, 0.0), 0
    while True:
        st = env.vehicle_state()
        pos, a = np.asarray(env.car.hull.position, float), float(env.car.hull.angle)
        if prev is not None:
            p0, a0, st0, c0 = prev
            f0, r0 = np.array((-math.sin(a0), math.cos(a0))), np.array((math.cos(a0), math.sin(a0)))
            rows.append((st0["speed_kmh"], st0["steering_deg"], c0[1], float((pos - p0) @ f0), float((pos - p0) @ r0), -(a - a0)))
        cmd = drv.step(rgb, st["speed_kmh"], st["steering_deg"], step * 0.02)
        prev = (pos, a, st, cmd)
        rgb, _, term, trunc, info = env.step(cmd)
        step += 1
        if term or trunc: break
    return rows

if __name__ == "__main__":
    seeds = list(range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2])))
    with Pool(6, initializer=eval_drive._init, initargs=([],)) as pool:
        out = pool.map(run, seeds)
    rows = [r for o in out for r in o]
    np.save(A3 / "data" / "pass" / "odo.npy", np.array(rows))
    print(len(rows))
