"""위에서 본 진단 그림(개발 도구): 인식·계획 결과를 정답 도로·차량과 겹쳐 그린다.

차체 좌표(앞 x, 오른쪽 y) 기준, 위가 앞. 1칸 = 0.1m.
  회색: 정답 도로 중심선, 흰색: 정답 도로 끝(±half_width), 빨강 사각형: 정답 차량
  주황: 원형 주사 중심점, 하늘색: 도로 끝 표본, 노랑: 맞춘 중심선, 초록: 목표 경로,
  자홍: 차량 바닥점, 파랑 막대: 기억한 차량(track) 구간
정답 정보는 그림과 제목 줄 비교값에만 쓴다(주행 코드는 쓰지 않는다).

예: python tools/drive/bev.py 6000009 0.4 0.6 0.8 5.0
결과: assignment3/data/drive_runs/bev_<seed>.png
"""
import argparse
import os
import math
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy 작은 행렬 계산이 다중 스레드로 수백 배 느려진다

import cv2
import numpy as np

sys.dont_write_bytecode = True
A3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A3))
sys.path.insert(0, str(A3 / "env"))

SCALE = 10                      # px / m
X_RANGE = (-8.0, 42.0)          # 앞뒤
Y_RANGE = (-20.0, 20.0)         # 좌우


def ego_frame(env):
    """월드 좌표 → 차체 좌표(앞 x, 오른쪽 y) 변환 함수."""
    hull = env.car.hull
    origin = np.array(hull.position, float)
    forward = np.array(hull.GetWorldVector((0.0, 1.0)), float)
    right = np.array([forward[1], -forward[0]])

    def to_ego(points):
        rel = np.asarray(points, float) - origin
        return np.stack([rel @ forward, rel @ right], -1)
    return to_ego, origin, forward, right


def truth_offset(env, to_ego):
    """정답: 차체 중심의 도로 중심선 기준 횡위치(오른쪽 +)와 도로 방향 대비 차체 방향."""
    pts = to_ego(env.track[:, 2:4] if isinstance(env.track, np.ndarray) else np.array(env.track)[:, 2:4])
    dist = np.hypot(pts[:, 0], pts[:, 1])
    i = int(np.argmin(dist))
    a, b = pts[i], pts[(i + 1) % len(pts)]
    t = (b - a) / max(np.linalg.norm(b - a), 1e-6)
    d = -(a[0] * -t[1] + a[1] * t[0])            # 원점에서 본 오른쪽 법선 성분
    heading = -math.atan2(t[1], t[0])
    return d, heading, pts


def draw(env, driver, plan_result, scale=SCALE):
    from autodrive import config as C
    to_ego, *_ = ego_frame(env)
    h = int((X_RANGE[1] - X_RANGE[0]) * scale)
    w = int((Y_RANGE[1] - Y_RANGE[0]) * scale)
    img = np.full((h, w, 3), 25, np.uint8)

    def px(x, y):
        return int((y - Y_RANGE[0]) * scale), int((X_RANGE[1] - x) * scale)

    def poly(points, color, thick=1):
        pts = np.array([px(x, y) for x, y in points], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, color, thick, cv2.LINE_AA)

    for x in range(int(X_RANGE[0]), int(X_RANGE[1]) + 1, 10):
        cv2.line(img, px(x, Y_RANGE[0]), px(x, Y_RANGE[1]), (50, 50, 50), 1)
    d_true, heading_true, center = truth_offset(env, to_ego)
    near = np.hypot(center[:, 0] - 15, center[:, 1]) < 45
    track = np.array(env.track)[:, 2:4]
    seg = np.roll(track, -1, 0) - track
    normal = np.stack([seg[:, 1], -seg[:, 0]], 1) / np.maximum(np.linalg.norm(seg, axis=1), 1e-6)[:, None]
    for side in (-1, 1):
        edge = to_ego(track + side * env.half_width * normal)
        for run in np.split(np.arange(len(edge)), np.flatnonzero(~near[:-1] ^ ~near[1:]) + 1):
            if near[run[0]]:
                poly(edge[run], (230, 230, 230), 1)
    for run in np.split(np.arange(len(center)), np.flatnonzero(~near[:-1] ^ ~near[1:]) + 1):
        if near[run[0]]:
            poly(center[run], (120, 120, 120), 1)
    for body, info in zip(env._obstacles, env.scenario["obstacles"]):
        angle = body.angle
        fwd = np.array([-math.sin(angle), math.cos(angle)])
        rgt = np.array([fwd[1], -fwd[0]])
        c = np.array(body.position, float)
        corners = [c + a * info["length"] / 2 * fwd + b * info["width"] / 2 * rgt for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        pts = to_ego(np.array(corners))
        cv2.polylines(img, [np.array([px(x, y) for x, y in pts], np.int32)], True, (60, 60, 255), 2)
    # 내 차
    car = [(C.FRONT_X, C.CAR_HALF_WIDTH), (C.FRONT_X, -C.CAR_HALF_WIDTH), (C.REAR_X, -C.CAR_HALF_WIDTH), (C.REAR_X, C.CAR_HALF_WIDTH)]
    cv2.polylines(img, [np.array([px(x, y) for x, y in car], np.int32)], True, (255, 255, 255), 1)

    road = driver.parser.last_road
    poly(road.pts, (0, 230, 230), 1)
    s_path = np.arange(-5.0, 40.0, 0.5)
    poly([road.point(s, plan_result.offset(s)) for s in s_path], (0, 220, 0), 2)
    for x, y in road.samples:
        cv2.circle(img, px(x, y), 3, (0, 150, 255), -1)
    for radius, phi in driver.parser.last_edges:
        cv2.circle(img, px(C.CAM_X + radius * math.cos(phi), radius * math.sin(phi)), 2, (255, 200, 0), -1)
    for vehicle in driver.parser.last_vehicles:
        for x, y in zip(vehicle.xs, vehicle.ys):
            cv2.circle(img, px(x, y), 2, (255, 0, 255), -1)
    for track_ in driver.world.tracks:
        s0, s1 = track_.s_rear - driver.world.s, track_.s_front - driver.world.s
        quad = [road.point(s0, track_.d_min), road.point(s0, track_.d_max), road.point(s1, track_.d_max), road.point(s1, track_.d_min)]
        cv2.polylines(img, [np.array([px(x, y) for x, y in quad], np.int32)], True, (255, 120, 0), 1)
    return img, d_true, heading_true


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("times", type=float, nargs="+")
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--set", action="append", default=[], help="config 값 바꾸기 KEY=VALUE")
    args = parser.parse_args()
    from autodrive import config as C
    for item in args.set:
        key, value = item.split("=", 1)
        setattr(C, key, type(getattr(C, key))(float(value)) if not isinstance(getattr(C, key), np.ndarray) else eval(value))
    from assignment3_sim import FinalDrivingEnv
    from autodrive.driver import Driver, load_model
    from autodrive.planning import plan
    env = FinalDrivingEnv(render_camera=True)
    rgb, _ = env.reset(seed=args.seed)
    from autodrive.perception.segnet import SegModel
    import autodrive.driver as driver_module
    driver = Driver(SegModel(driver_module.WEIGHTS, benchmark=False))   # 같은 입력에 같은 결과(eval_drive와 같은 프레임)
    panels, step, wanted = [], 0, sorted(args.times)
    while wanted and step < 15000:
        state = env.vehicle_state()
        command = driver.step(rgb, state["speed_kmh"], state["steering_deg"], step * 0.02)
        if step * 0.02 >= wanted[0] - 1e-6:
            wanted.pop(0)
            result = plan(driver.parser.last_scene, driver.world, state["speed_kmh"] / 3.6)
            img, d_true, heading_true = draw(env, driver, result)
            road = driver.parser.last_road
            lines = [f"t={step * 0.02:.2f} v={state['speed_kmh']:.0f} cmd=({command[0]:.1f},{command[1]:.0f}) {driver.last.get('reason')}",
                     f"d est={road.offset:+.2f} true={d_true:+.2f}  hdg est={math.degrees(road.heading):+.1f} true={math.degrees(heading_true):+.1f}",
                     f"W est={road.width:.2f} true={env.half_width:.2f} valid={int(road.valid)} s_vis={road.s_visible:.0f}"]
            bar = np.zeros((62, img.shape[1], 3), np.uint8)
            for k, text in enumerate(lines):
                cv2.putText(bar, text, (6, 18 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cam = cv2.resize(rgb, (img.shape[1], int(img.shape[1] * 180 / 320)), interpolation=cv2.INTER_NEAREST)
            panels.append(np.vstack([bar, img[:, :, ::-1], cam]))
        rgb, _, terminated, truncated, _ = env.step(command)
        step += 1
        if terminated or truncated:
            break
    rows = []
    for i in range(0, len(panels), args.cols):
        row = panels[i:i + args.cols]
        row += [np.zeros_like(panels[0])] * (args.cols - len(row))
        rows.append(np.hstack([np.pad(p, ((0, 4), (0, 4), (0, 0))) for p in row]))
    out = A3 / "data" / "drive_runs" / f"bev_{args.seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, png = cv2.imencode(".png", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    out.write_bytes(png.tobytes())  # cv2.imwrite는 한글 경로에 조용히 실패한다
    print(out)


if __name__ == "__main__":
    main()
