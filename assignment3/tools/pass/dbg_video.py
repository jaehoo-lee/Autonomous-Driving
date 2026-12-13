"""멈칫 디버깅 영상(개발 도구): 카메라 화면 | 항공뷰(정답) 를 같은 프레임으로 나란히 놓고,
항공뷰 위에 월드 모델(추정 트랙, 파랑 사각형)과 계획 경로(초록 점선), 정답 차량 위치(빨강 테두리)를 겹친다.
아래 띠에 시각, 속도, 명령, 계획 이유, 내 차 d(추정/정답)를 쓴다.

예 (assignment1 venv python, assignment3/에서)
    python tools/pass/dbg_video.py 6000001 --t0 10 --t1 40 --set PIPELINE=v2
결과: data/pass/vid_<seed>_<t0>-<t1>.mp4 와 같은 이름의 .jsonl(프레임 로그)
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
A3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A3))
sys.path.insert(0, str(A3 / "env"))
sys.path.insert(0, str(A3 / "tools" / "drive"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

OUT = A3 / "data" / "pass"
VIDEO_W, VIDEO_H, WINDOW_H, SCALE, ZOOM = 600, 400, 800, 6.0, 2.7


def aerial_xf(env):
    """월드 좌표 → 항공뷰 픽셀(세로 뒤집힘 반영)."""
    angle = -float(env.car.hull.angle)
    zoom = ZOOM * SCALE * VIDEO_H / WINDOW_H
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array(((c, s), (-s, c)))
    center = np.asarray(env.car.hull.position, float)
    trans = np.array((VIDEO_W / 2, VIDEO_H / 4))

    def f(pts):
        p = (np.asarray(pts, float).reshape(-1, 2) - center) @ rot * zoom + trans
        p[:, 1] = VIDEO_H - p[:, 1]
        return p
    return f


class RoadFrame:
    """정답 중심선 위에서 (내 차 기준 Δs, d) → 월드 좌표."""

    def __init__(self, env):
        tr = np.asarray(env.track, float)[:, 2:4]
        seg = np.roll(tr, -1, 0) - tr
        ln = np.maximum(np.linalg.norm(seg, axis=1), 1e-6)
        self.p, self.t = tr, seg / ln[:, None]
        self.n = np.stack([self.t[:, 1], -self.t[:, 0]], 1)
        self.cum = np.concatenate([[0], np.cumsum(ln)])
        self.L = self.cum[-1]

    def ego(self, pos):
        i = int(np.argmin(np.hypot(*(self.p - pos).T)))
        along = float((pos - self.p[i]) @ self.t[i])
        return self.cum[i] + along, float((pos - self.p[i]) @ self.n[i])

    def world(self, s, d):
        s = np.asarray(s, float) % self.L
        i = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.p) - 1)
        rem = s - self.cum[i]
        return self.p[i] + self.t[i] * rem[:, None] + self.n[i] * np.asarray(d, float)[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=60.0)
    ap.add_argument("--every", type=int, default=2, help="N 스텝마다 한 프레임")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--name", default="")
    ap.add_argument("--snap", type=float, nargs="*", default=[], help="이 시각들의 카메라·분할 그림을 data/pass/snap에")
    args = ap.parse_args()
    from eval_drive import apply_overrides, truth
    from assignment3_sim import FinalDrivingEnv
    import autodrive.driver
    from autodrive.perception.segnet import SegModel
    apply_overrides(args.set)
    env = FinalDrivingEnv(render_camera=True)
    model = SegModel(autodrive.driver.WEIGHTS, benchmark=False)
    driver = autodrive.driver.make_driver(model)
    rgb, info = env.reset(seed=args.seed)
    rf = RoadFrame(env)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"vid_{args.seed}_{int(args.t0)}-{int(args.t1)}{'_' + args.name if args.name else ''}"
    vw = cv2.VideoWriter(str(OUT / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50 / args.every, (1240, 470))
    log = open(OUT / f"{stem}.jsonl", "w", encoding="utf-8")
    step = 0
    while True:
        st = env.vehicle_state()
        t = step * 0.02
        if any(abs(t - x) < 0.011 for x in args.snap):
            lab = model.predict(rgb)
            pal = np.random.default_rng(0).integers(40, 255, (16, 3)).astype(np.uint8)
            img = np.concatenate([cv2.resize(rgb, (lab.shape[1], lab.shape[0]))[..., ::-1], pal[lab]], 1)
            (A3 / "data" / "pass" / "snap").mkdir(exist_ok=True)
            cv2.imencode(".png", cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))[1].tofile(
                str(A3 / "data" / "pass" / "snap" / f"{args.seed}_{t:.2f}.png"))
        cmd = driver.step(rgb, st["speed_kmh"], st["steering_deg"], t)
        plan_obj = getattr(driver, 'last_plan', None)
        if args.t0 <= t <= args.t1 and step % args.every == 0:
            last = driver.last
            cam = cv2.resize(rgb, (640, 360))
            top = env.render().copy()
            f = aerial_xf(env)
            pos = np.asarray(env.car.hull.position, float)
            s_true, d_true = rf.ego(pos)
            d_est = last.get("d", 0.0)
            from assignment3_sim import rectangle
            for ob in env.scenario["obstacles"]:     # 정답 차량(빨강 굵은 테두리)
                if np.hypot(ob["x"] - pos[0], ob["y"] - pos[1]) > 70:
                    continue
                pts = f(rectangle(ob["x"], ob["y"], ob["angle"], ob["width"], ob["length"])).astype(np.int32)
                cv2.polylines(top, [pts], True, (230, 0, 0), 2)
            # 추정 트랙(파랑): 내 차 추정 d와 정답 d의 차이는 그대로 보인다(모델의 상대 위치를 그린다)
            world = driver.world
            for tr in world.tracks:
                try:
                    if hasattr(tr, "now"):
                        sr, sf, lo, hi = tr.now(t)
                    else:
                        sr, sf = tr.s_back, tr.s_front
                        lo, hi = tr.box(d_est)
                except Exception:
                    continue
                ds0, ds1 = sr - world.s, sf - world.s
                rel = d_true - d_est      # 추정 d를 정답 프레임으로 옮기는 몫
                corners = rf.world([s_true + ds0, s_true + ds1, s_true + ds1, s_true + ds0],
                                   [lo + rel, lo + rel, hi + rel, hi + rel])
                pts = f(corners).astype(np.int32)
                cv2.polylines(top, [pts], True, (40, 120, 255), 2)
                cv2.putText(top, f"{getattr(tr, 'id', '')}{tr.kind[0]}", tuple(pts[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (40, 120, 255), 1)
            plan = getattr(getattr(driver, "planner", None), "last", None)
            if plan is None and last.get("knots"):
                from autodrive.planning import Plan as P07
                p7 = P07([tuple(k) for k in last["knots"]], 0, "")
                ss = np.arange(0, 60, 1.0)
                dd = np.array([p7.offset(x) for x in ss]) + (d_true - d_est)
                for p in f(rf.world(s_true + ss, dd)).astype(np.int32)[::2]:
                    cv2.circle(top, tuple(p), 2, (0, 230, 0), -1)
            if plan is not None:
                ss = np.arange(0, 60, 1.0)
                dd = plan.offsets(ss) + (d_true - d_est)
                pts = f(rf.world(s_true + ss, dd)).astype(np.int32)
                for p in pts[::2]:
                    cv2.circle(top, tuple(p), 2, (0, 230, 0), -1)
                for b in plan.boxes:     # 계획이 본 막는 범위(옆 구간 s_a~s_b, lo~hi): 노랑
                    s_b = min(b.s_b, 60)
                    c = rf.world([s_true + b.s_a, s_true + s_b, s_true + s_b, s_true + b.s_a],
                                 [b.d_lo + d_true - d_est] * 2 + [b.d_hi + d_true - d_est] * 2)
                    side = plan.sides.get(b.tid, 0)
                    cv2.polylines(top, [f(c).astype(np.int32)], True, (255, 230, 0) if side else (255, 0, 0), 1)
            d_tr, veh = truth(env)
            bx = lambda tr: tr.box() if hasattr(tr, "now") else tr.box(d_est)
            band = np.full((110, 1240, 3), 20, np.uint8)
            lines = [f"t={t:5.2f}  v={st['speed_kmh']:5.1f}  cmd=({cmd[0]:+5.1f},{cmd[1]:5.1f})  reason={last.get('reason')}",
                     f"d est={d_est:+.2f} true={d_tr:+.2f}  W={last.get('width', 0):.2f}  tracks={last.get('tracks')} "
                     f"lim={last.get('limits')}",
                     "truth: " + " ".join(f"[{a:.0f},{b:.0f}|{c:+.1f},{d:+.1f}]" for a, b, c, d, _ in veh[:5]),
                     "model: " + " ".join(f"[{tr.s_rear - world.s:.0f},{tr.s_front - world.s:.0f}|{bx(tr)[0]:+.1f},{bx(tr)[1]:+.1f}]{tr.kind[0]}"
                                          for tr in sorted(world.tracks, key=lambda x: x.s_rear)[:5])]
            for i, txt in enumerate(lines):
                cv2.putText(band, txt, (8, 22 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1)
            frame = np.zeros((470, 1240, 3), np.uint8)
            frame[:360, :640] = cam
            frame[:360, 640:1240] = top[:360]
            frame[360:] = band
            vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            log.write(json.dumps(dict(t=round(t, 2), v=round(st["speed_kmh"], 1), cmd=[round(x, 1) for x in cmd],
                                      reason=last.get("reason"), d=d_est, d_true=d_tr, truth=veh,
                                      model=[(round(tr.s_rear - world.s, 1), round(tr.s_front - world.s, 1),
                                              *[round(x, 2) for x in bx(tr)], tr.kind) for tr in world.tracks],
                                      det=[(round(v.s_near, 1), round(v.s_far, 1), round(v.d_min, 2), round(v.d_max, 2), int(v.touches_side), int(v.touches_bottom)) for v in (getattr(driver.last_scene, 'vehicles', None) or [])], sig=[env.scenario['signals'][0].get('trigger_step'), env.scenario['signals'][0].get('green_step'), info.get('traffic_violations', 0), getattr(driver.world, 'trigger_t', None), (None if driver.world.stop_s is None else round(driver.world.stop_s - driver.world.s - 2.6, 2))], limits=last.get("limits"), col=info.get("collision_count", 0),
                                      lohi=[getattr(plan_obj, 'lo', None) is not None and [round(float(x), 2) for x in plan_obj.lo[:80:4]], getattr(plan_obj, 'hi', None) is not None and [round(float(x), 2) for x in plan_obj.hi[:80:4]]], dpath=getattr(plan_obj, 'kap', None) is not None and [round(float(x), 3) for x in plan_obj.offsets(np.arange(0, 40, 1.0))] , kap=getattr(plan_obj, 'kap', None) is not None and [round(float(x), 4) for x in plan_obj.kap[:80:2]]), ensure_ascii=False) + "\n")
        rgb, _, term, trunc, info = env.step(cmd)
        step += 1
        if term or trunc or t > args.t1:
            break
    vw.release()
    log.close()
    print(f"{info.get('termination_reason')} collisions={info['collision_count']} -> {OUT / stem}.mp4")


if __name__ == "__main__":
    main()
