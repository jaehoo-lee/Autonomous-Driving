"""정해진 시각의 카메라·분할 결과·검출 차량·도로 중심점을 그림으로: python tools/pass/seg_snap.py seed t1 t2 ... --set ..."""
import argparse, sys
from pathlib import Path
A3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A3)); sys.path.insert(0, str(A3 / "env")); sys.path.insert(0, str(A3 / "tools" / "drive"))
import cv2, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("seed", type=int); ap.add_argument("times", type=float, nargs="+")
ap.add_argument("--set", action="append", default=[]); ap.add_argument("--name", default="snap")
a = ap.parse_args()
from eval_drive import apply_overrides
from assignment3_sim import FinalDrivingEnv
import autodrive.driver
from autodrive.perception.segnet import SegModel
apply_overrides(a.set)
env = FinalDrivingEnv(render_camera=True)
model = SegModel(autodrive.driver.WEIGHTS, benchmark=False)
driver = autodrive.driver.make_driver(model)
rgb, info = env.reset(seed=a.seed)
want = sorted(int(round(t / 0.02)) for t in a.times)
rng = np.random.default_rng(0); pal = (rng.integers(40, 255, (16, 3))).astype(np.uint8)
out = A3 / "data" / "pass" / "snap"; out.mkdir(exist_ok=True)
step = 0
while want:
    st = env.vehicle_state()
    if step == want[0]:
        labels = model.predict(rgb)
        col = pal[labels]
        cls, cnt = np.unique(labels, return_counts=True)
        sc = driver.parser.last_scene
        print(f"t={step*0.02:.2f} classes", dict(zip(cls.tolist(), cnt.tolist())), "vehicles", [(round(v.s_near,1), round(v.s_far,1)) for v in sc.vehicles] if sc else None,
              "road valid", sc.road.valid if sc else None, "vis", round(sc.road.s_visible, 1) if sc else None)
        cam = cv2.resize(rgb, (labels.shape[1], labels.shape[0]))
        img = np.concatenate([cam[..., ::-1], col], 1)
        cv2.imencode(".png", cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))[1].tofile(str(out / f"{a.name}_{a.seed}_{step*0.02:.2f}.png"))
        want.pop(0)
    cmd = driver.step(rgb, st["speed_kmh"], st["steering_deg"], step * 0.02)
    rgb, _, term, trunc, info = env.step(cmd)
    step += 1
    if term or trunc:
        break
