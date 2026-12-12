"""계획 실패 이유 보기: 주어진 시각들에서 속도 후보마다 상자와 조합별 실패 이유(planner.why)를 출력한다.

예: python tools/pass/why.py 6000001 10.5 12.0 --set PIPELINE=v2
"""
import argparse
import itertools
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
A3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A3))
sys.path.insert(0, str(A3 / "env"))
sys.path.insert(0, str(A3 / "tools" / "drive"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("times", type=float, nargs="+")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    from eval_drive import apply_overrides, truth
    from assignment3_sim import FinalDrivingEnv
    import autodrive.driver
    from autodrive.perception.segnet import SegModel
    from autodrive.v2 import config as C
    apply_overrides(args.set)
    env = FinalDrivingEnv(render_camera=True)
    model = SegModel(autodrive.driver.WEIGHTS, benchmark=False)
    driver = autodrive.driver.make_driver(model)
    rgb, info = env.reset(seed=args.seed)
    todo = sorted(args.times)
    step = 0
    while todo:
        st = env.vehicle_state()
        t = step * 0.02
        cmd = driver.step(rgb, st["speed_kmh"], st["steering_deg"], t)
        if t >= todo[0] - 1e-9:
            todo.pop(0)
            pl, w = driver.planner, driver.world
            ego = w.ego if hasattr(w, "ego") else None
            last = driver.last
            print(f"\n==== t={t:.2f} v={st['speed_kmh']:.1f} cmd={cmd} reason={last.get('reason')} d={last.get('d'):+.2f} W={last.get('width'):.2f}")
            print("truth", truth(env))
            for vh in driver.parser.last_vehicles:
                print(f"  det s[{vh.s_near:.1f},{vh.s_far:.1f}] d[{vh.d_min:+.2f},{vh.d_max:+.2f}] h={vh.height} side={vh.touches_side} bottom={vh.touches_bottom} cols x{vh.xs.min():.1f}-{vh.xs.max():.1f} y{vh.ys.min():+.2f},{vh.ys.max():+.2f}")
            import cv2, numpy as np
            lab = driver.model.predict(rgb)
            pal = np.array([(135,206,235),(60,160,60),(90,90,90),(255,255,255),(255,255,0),(255,128,0),(200,0,200),(255,0,0),(0,255,0),(120,70,20)],np.uint8)
            img = np.concatenate([rgb, pal[np.clip(lab,0,9)]], 1)
            (A3/"data"/"pass"/f"why_{args.seed}_{t:.2f}.png").write_bytes(cv2.imencode(".png", cv2.cvtColor(cv2.resize(img,(1280,360),interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))[1].tobytes())
            for tr in sorted(w.tracks, key=lambda x: x.s_rear):
                print(f"  track {tr.id} {tr.kind} s[{tr.s_back - w.s:.1f},{tr.s_front - w.s:.1f}] box{tuple(round(x, 2) for x in tr.box())} "
                      f"seen={tr.seen} age={tr.age:.2f} vd={tr.vd:+.2f} h={tr.height}")
            # 같은 입력으로 계획 다시: 속도 100에서 상자·조합
            from autodrive.v2.plan import T_GRID
            ego_state = pl._dbg_ego if hasattr(pl, "_dbg_ego") else None
            if ego_state is None:
                print("  (ego state unavailable)")
                continue
            lim = ego_state.width - C.WHEEL_HALF - C.EDGE_MARGIN
            preds = pl.predictions(w.tracks, ego_state, t)
            for v_kmh in (100, 70, 40, 10):
                v = v_kmh / 3.6
                boxes = pl.boxes_const(preds, v, ego_state, t, C.MARGIN_CAR, C.MARGIN_MOTO)
                print(f"  v={v_kmh} lim={lim:.2f} boxes:", [(b.tid, round(b.s_a, 1), round(b.s_b, 1), round(b.lo, 2), round(b.hi, 2)) for b in boxes])
                ch = [pl.options(b, ego_state.d, lim) for b in boxes[:C.MAX_BOXES]]
                for combo in itertools.product(*ch):
                    pl.why = None
                    res = pl.solve(boxes[:C.MAX_BOXES], combo, ego_state.d, lim, v, 0.0)
                    print(f"     combo {combo}: {'OK cost %.2f' % res[0] if res else pl.why}")
        rgb, _, term, trunc, info = env.step(cmd)
        step += 1
        if term or trunc:
            break


if __name__ == "__main__":
    main()
