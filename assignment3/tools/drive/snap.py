"""주행 장면 스냅샷(개발 도구): 지정한 시각들의 카메라 영상 위에 인식·계획 결과를 그려 PNG로 저장한다.

그리는 것: 도로 중심선 맞춤(노랑), 도로 끝 표본(하늘색), 목표 경로(초록), 주시점(빨강 점),
차량 바닥선(자홍), SegNet 클래스(오른쪽 칸). 정답 정보는 제목 줄의 참고값(실제 정지선 거리, 신호)에만 쓴다.

예: python tools/drive/snap.py 6000002 29.0 29.2 29.4 29.6
결과: assignment3/data/drive_runs/snap_<seed>.png
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy 작은 행렬 계산이 다중 스레드로 수백 배 느려진다

import cv2
import numpy as np

sys.dont_write_bytecode = True
A3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A3))
sys.path.insert(0, str(A3 / "env"))

PALETTE = np.array([(135, 206, 235), (60, 160, 60), (90, 90, 90), (255, 255, 255), (255, 255, 0), (255, 128, 0),
                    (200, 0, 200), (255, 0, 0), (0, 255, 0), (120, 70, 20)], np.uint8)


def draw(rgb, labels, driver, plan_result, scale=3):
    import math
    from autodrive import config as C
    from autodrive import geometry as G
    from autodrive.control import pursuit
    img = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST).copy()
    seg = cv2.resize(PALETTE[labels], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST).copy()
    road = driver.parser.last_road

    def dot(x, y, size, color):
        if x - C.CAM_X < 2.0:
            return
        u, v = G.ground_to_pixel(np.array([x]), np.array([y]))
        if 0 <= u[0] < 320 and 0 <= v[0] < 180:
            cv2.circle(img, (int(u[0] * scale), int(v[0] * scale)), size, color, -1)

    for s in np.arange(0.0, 40.0, 0.7):
        dot(*road.point(s, 0.0), 2, (255, 255, 0))
        dot(*road.point(s, plan_result.offset(s)), 2, (0, 255, 0))
    for x, y in road.samples:
        dot(x, y, 3, (255, 160, 0))
    for radius, phi in driver.parser.last_edges:
        dot(C.CAM_X + radius * math.cos(phi), radius * math.sin(phi), 1, (0, 200, 255))
    for vehicle in driver.parser.last_vehicles:
        for x, y in zip(vehicle.xs, vehicle.ys):
            dot(x, y, 2, (255, 0, 255))
    _, (ax, ay) = pursuit(road, plan_result, driver.last.get("v", 0) / 3.6)
    dot(ax, ay, 5, (255, 0, 0))
    return np.hstack([img, seg])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("times", type=float, nargs="+")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config 값 바꾸기(eval_drive와 같음)")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_drive import apply_overrides
    apply_overrides(args.set)
    from assignment3_sim import FinalDrivingEnv, signal_is_red
    from autodrive.driver import Driver, load_model
    from autodrive.planning import plan
    env = FinalDrivingEnv(render_camera=True)
    rgb, _ = env.reset(seed=args.seed)
    from autodrive.perception.segnet import SegModel
    import autodrive.driver as driver_module
    driver = Driver(SegModel(driver_module.WEIGHTS, benchmark=False))   # 같은 입력에 같은 결과(eval_drive와 같은 프레임)
    signal = env.scenario["signals"][0]
    length = env._geometry.length
    panels, step, wanted = [], 0, sorted(args.times)
    while wanted and step < 15000:
        state = env.vehicle_state()
        command = driver.step(rgb, state["speed_kmh"], state["steering_deg"], step * 0.02)
        if step * 0.02 >= wanted[0] - 1e-6:
            wanted.pop(0)
            labels = driver.model.predict(rgb)
            result = plan(driver.parser.last_scene, driver.world, state["speed_kmh"] / 3.6)
            panel = draw(rgb, labels, driver, result)
            front_s, _, _ = env.metrics.project(env._front_position())
            truth = (signal["stop_s"] - front_s + length / 2) % length - length / 2
            info = driver.last
            title = (f"t={step * 0.02:.2f} v={state['speed_kmh']:.0f} cmd=({command[0]:.1f},{command[1]:.0f}) by={info.get('reason')} "
                     f"d={info.get('d', 0):+.2f} W={info.get('width', 0):.2f} stop_est={info.get('stop')} "
                     f"| truth stop={truth:.1f} red={signal_is_red(signal, step)}")
            bar = np.zeros((26, panel.shape[1], 3), np.uint8)
            cv2.putText(bar, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(np.vstack([bar, panel]))
        rgb, _, terminated, truncated, _ = env.step(command)
        step += 1
        if terminated or truncated:
            break
    out = A3 / "data" / "drive_runs" / f"snap_{args.seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, png = cv2.imencode(".png", cv2.cvtColor(np.vstack(panels), cv2.COLOR_RGB2BGR))
    out.write_bytes(png.tobytes())  # cv2.imwrite는 한글 경로에 조용히 실패한다
    print(out)


if __name__ == "__main__":
    main()
