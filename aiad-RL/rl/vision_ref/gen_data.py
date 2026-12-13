"""비전 학습 데이터 생성기(개발 도구, 제출 ZIP 제외).

같은 장면을 두 번 그린다.
- RGB: env의 CameraRenderer 그대로. 주행 중 받는 영상과 같은 픽셀이다.
- 라벨: LabelRenderer. 같은 도형을 클래스 번호로 칠한다.

차를 실제로 몰지 않고 도로 위 자세(위치·횡위치·방향)를 표본으로 뽑아 카메라만 옮긴다.
카메라는 차체 위치와 방향만 읽으므로 같은 자세면 주행 중 영상과 같다.
env/ 파일은 읽기만 한다. env 내부 값(정답)은 이 도구 안에서 라벨과 메타데이터로만 쓴다.

예: python gen_data.py --name v1 --train 40 --val 6 --test 10 --frames 150 --eval-frames 60 --workers 8
"""
import argparse
import json
import math
import os
import time
from multiprocessing import Pool
from types import SimpleNamespace

from common import DATA_DIR, SPLIT_BASE, WEATHERS, use_env

import numpy as np

use_env()
from assignment3_sim import FinalDrivingEnv, map_layout, rectangle, signal_is_red  # noqa: E402,F401
from assignment3_scene import RoadGeometry, VEHICLE_DIMENSIONS  # noqa: E402

KINDS = tuple(sorted(VEHICLE_DIMENSIONS))
FRONT_BUMPER = 2.6
_WORKER = {}


# ---------------- seed 고르기 ----------------
def pick_seeds(split, per_weather, offset=0):
    """분할의 seed 범위에서 날씨마다 per_weather개씩 고른다. offset은 분할 범위(1천만) 안에서만 쓴다."""
    assert 0 <= offset < 9_000_000
    chosen = {weather: [] for weather in WEATHERS}
    seed = SPLIT_BASE[split] + offset
    while any(len(v) < per_weather for v in chosen.values()):
        weather = map_layout(seed)["weather"]
        if len(chosen[weather]) < per_weather:
            chosen[weather].append(seed)
        seed += 1
    return [(seed, weather) for weather in WEATHERS for seed in chosen[weather]]


# ---------------- 기하 ----------------
def _overlap(poly_a, poly_b):
    """볼록 다각형 두 개가 겹치는지(분리축 정리)."""
    for poly in (poly_a, poly_b):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            axis = np.array((-edge[1], edge[0]))
            pa, pb = poly_a @ axis, poly_b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def _heading(geo, s):
    _, n = geo.pose(s)
    return math.atan2(n[1], n[0])


def _curvature(geo, s, half=2.0):
    a, b = _heading(geo, s - half), _heading(geo, s + half)
    return ((b - a + math.pi) % (2 * math.pi) - math.pi) / (2 * half)


def _wrap(value, length):
    return (value + length / 2) % length - length / 2


# ---------------- 자세 표본 ----------------
def sample_pose(rng, geo, scenario, half_width):
    """도로 위 차 자세 하나. 반환: s(차체 중심), d(횡위치, 오른쪽 +), psi(방향 오차, rad)."""
    length = geo.length
    signal = scenario["signals"][0]
    mode = rng.random()
    if mode < 0.40:                      # 트랙 아무 곳
        s = rng.uniform(0, length)
    elif mode < 0.65:                    # 신호 접근·대기·통과
        dist_front = rng.uniform(-10., 50.)
        s = signal["stop_s"] - dist_front - FRONT_BUMPER
    elif mode < 0.75:                    # 출발선 근처
        s = rng.uniform(-40., 10.)
    else:                                # 차량 가까이(옆·바로 앞)
        obstacle = scenario["obstacles"][int(rng.integers(len(scenario["obstacles"])))]
        s = obstacle["s"] - rng.uniform(-6., 22.)
    s %= length

    lateral = rng.random()
    if lateral < 0.55:
        d = rng.choice((-1., 1.)) * half_width / 2 + rng.normal(0, 0.3)
    elif lateral < 0.80:
        d = rng.uniform(-half_width + 1.2, half_width - 1.2)
    elif lateral < 0.92:
        d = rng.uniform(-half_width - 2., half_width + 2.)
    else:
        d = rng.normal(0, 0.2)

    heading = rng.random()
    if heading < 0.65:
        psi = math.radians(rng.normal(0, 3.))
    elif heading < 0.92:
        psi = math.radians(rng.normal(0, 10.))
    else:
        psi = math.radians(rng.uniform(-35., 35.))
    return float(s), float(d), float(psi)


def _project(geo, position, s_hint):
    """위치 → (s, d). s_hint 근처에서 찾는다."""
    best = None
    for s in np.arange(s_hint - 15.0, s_hint + 15.0, 0.5):
        point, normal = geo.pose(s)
        normal = normal / np.linalg.norm(normal)
        forward = np.array((-normal[1], normal[0]))
        along = float((position - point) @ forward)
        if best is None or abs(along) < abs(best[2]):
            best = (s % geo.length, float((position - point) @ normal), along)
    return best[0], best[1]


def sample_hard(rng, geo, scenario, half_width):
    """비정상 상태 위주 자세(v2): 차량과 맞닿음, 크게 돈 방향, 먼 도로 밖, 기둥 옆, 정지선 바로 앞.
    반환: position, angle, s, d, psi, check_overlap"""
    mode = rng.random()
    if mode < 0.35:                                  # 차량과 맞닿음(충돌 직후 같은 장면)
        o = scenario["obstacles"][int(rng.integers(len(scenario["obstacles"])))]
        forward = np.array((-math.sin(o["angle"]), math.cos(o["angle"])))
        right = np.array((math.cos(o["angle"]), math.sin(o["angle"])))
        center = np.array((o["x"], o["y"]))
        psi_rel = math.radians(rng.normal(0, 15.))
        if rng.random() < 0.6:                       # 뒤에 바짝
            gap = rng.uniform(-0.15, 1.5)
            position = center - forward * (o["length"] / 2 + gap + 2.6) + right * rng.uniform(-1.0, 1.0)
        else:                                        # 옆에 바짝
            side = rng.choice((-1., 1.))
            position = (center + right * side * (o["width"] / 2 + 1.25 + rng.uniform(0., 0.6))
                        + forward * rng.uniform(-o["length"] / 2 - 2., o["length"] / 2))
        angle = o["angle"] + psi_rel
        s, d = _project(geo, position, o["s"])
        return position, angle, s, d, _wrap(angle - _heading(geo, s), 2 * math.pi), False
    if mode < 0.55:                                  # 크게 돈 방향
        s = rng.uniform(0, geo.length)
        d = rng.uniform(-half_width - 3., half_width + 3.)
        psi = rng.uniform(-math.pi, math.pi)
    elif mode < 0.70:                                # 먼 도로 밖
        s = rng.uniform(0, geo.length)
        d = rng.choice((-1., 1.)) * (half_width + rng.uniform(2., 9.))
        psi = math.radians(rng.uniform(-90., 90.))
    elif mode < 0.80:                                # 기둥(신호등·가로등) 옆
        poles = [(sg["x"], sg["y"]) for sg in scenario["signals"]]
        poles += [(lp["x"], lp["y"]) for lp in scenario.get("streetlights", [])]
        px, py = poles[int(rng.integers(len(poles)))]
        bearing = rng.uniform(-math.pi, math.pi)
        distance = rng.uniform(1.0, 6.0)
        angle = rng.uniform(-math.pi, math.pi)
        forward = np.array((-math.sin(angle), math.cos(angle)))
        position = np.array((px, py)) + distance * np.array((math.cos(bearing), math.sin(bearing))) - forward * 1.2
        s, d = _project_global(geo, position)
        return position, angle, s, d, _wrap(angle - _heading(geo, s), 2 * math.pi), True
    elif mode < 0.90:                                # 정지선 바로 앞(0~4m)
        dist_front = rng.uniform(-1., 4.)
        s = scenario["signals"][0]["stop_s"] - dist_front - FRONT_BUMPER
        d = rng.choice((-1., 1.)) * half_width / 2 + rng.normal(0, 0.5)
        psi = math.radians(rng.normal(0, 5.))
    else:                                            # 일반 표본
        s, d, psi = sample_pose(rng, geo, scenario, half_width)
    position, angle = car_transform(geo, s % geo.length, d, psi)
    return position, angle, s % geo.length, d, psi, True


def sample_stop_area(rng, geo, scenario, half_width, start_line=False):
    """정지선(v3) 또는 출발선(v4) 앞뒤의 자세. 정상 방향 50%, 크게 돈 방향 25%, 도로 밖 25%."""
    if start_line:
        s = rng.uniform(-40., 15.) % geo.length
    else:
        signal = scenario["signals"][0]
        s = (signal["stop_s"] - rng.uniform(-35., 35.) - FRONT_BUMPER) % geo.length
    mode = rng.random()
    if mode < 0.5:
        d = rng.uniform(-half_width + 0.8, half_width - 0.8)
        psi = math.radians(rng.normal(0, 8.))
    elif mode < 0.75:
        d = rng.uniform(-half_width - 3., half_width + 3.)
        psi = rng.uniform(-math.pi, math.pi)
    else:
        d = rng.choice((-1., 1.)) * (half_width + rng.uniform(1., 12.))
        psi = math.radians(rng.uniform(-120., 120.))
    position, angle = car_transform(geo, s, d, psi)
    return position, angle, s, d, psi, True


def _project_global(geo, position):
    """전체 트랙에서 가장 가까운 중심선 위치(거친 탐색 후 정밀 탐색)."""
    coarse = np.arange(0, geo.length, 2.0)
    points = np.array([geo.pose(s)[0] for s in coarse])
    s0 = coarse[int(np.argmin(np.linalg.norm(points - position, axis=1)))]
    return _project(geo, position, s0)


def car_transform(geo, s, d, psi):
    point, normal = geo.pose(s)
    normal = normal / np.linalg.norm(normal)
    beta = math.atan2(normal[1], normal[0])
    position = point + normal * d
    angle = beta + psi
    return position, angle


def car_footprint(position, angle, margin=0.25):
    forward = np.array((-math.sin(angle), math.cos(angle)))
    center = position + forward * 0.1  # 앞 2.6m, 뒤 2.4m
    return np.array(rectangle(center[0], center[1], angle, 2.5 + 2 * margin, 5.0 + 2 * margin))


def blockers(scenario):
    polys = [np.array(rectangle(o["x"], o["y"], o["angle"], o["width"], o["length"])) for o in scenario["obstacles"]]
    for signal in scenario["signals"]:
        polys.append(np.array(rectangle(signal["x"], signal["y"], signal["angle"], .6, .6)))
    for lamp in scenario.get("streetlights", []):
        polys.append(np.array(rectangle(lamp["x"], lamp["y"], 0., .6, .6)))
    return polys


def to_ego(position, angle, x, y):
    forward = np.array((-math.sin(angle), math.cos(angle)))
    right = np.array((math.cos(angle), math.sin(angle)))
    rel = np.array((x, y)) - position
    return float(rel @ forward), float(rel @ right)


# ---------------- 작업자 ----------------
def _init_worker():
    from assignment3_camera import CameraRenderer
    from label_renderer import LabelRenderer
    _WORKER["env"] = FinalDrivingEnv(render_camera=False)
    _WORKER["rgb"] = CameraRenderer()
    _WORKER["label"] = LabelRenderer()


def generate_seed(job):
    from label_renderer import downsample_labels
    split, seed, weather, frames, out_path, profile = job
    started = time.time()
    env, rgb_cam, label_cam = _WORKER["env"], _WORKER["rgb"], _WORKER["label"]
    env.reset(seed=seed)
    scenario = env.scenario
    assert scenario["weather"] == weather
    half_width = float(env.half_width)
    geo = RoadGeometry(env.track, half_width)
    rgb_cam.build(env.track, env.road_poly, scenario)
    label_cam.build(env.track, env.road_poly, scenario)
    timeline_steps = env._traffic_timeline.steps
    signal = scenario["signals"][0]
    rng = np.random.default_rng([seed, 20261211])

    rgbs = np.empty((frames, 180, 320, 3), np.uint8)
    labels = np.empty((frames, 180, 320), np.uint8)
    pose = np.empty((frames, 3), np.float32)          # s, d, psi
    curvature = np.empty(frames, np.float32)
    frame_index = np.empty(frames, np.int32)
    signal_red = np.empty(frames, bool)
    stop_dist = np.empty(frames, np.float32)          # 앞 범퍼 → 정지선, 도로 방향(m)
    panel_ego = np.empty((frames, 2), np.float32)     # 신호등 위치(차체 중심 기준 x 전방, y 오른쪽)
    vehicles = np.empty((frames, len(scenario["obstacles"]), 6), np.float32)  # x, y, yaw, 폭, 길이, 높이
    decode_error = 0
    rejected = 0
    for i in range(frames):
        step = int(rng.integers(0, timeline_steps))
        env._apply_traffic_frame(step)
        polys = blockers(scenario)
        for _attempt in range(30):
            if profile in ("hard", "stoparea", "startarea"):
                if profile == "hard":
                    position, angle, s, d, psi, check = sample_hard(rng, geo, scenario, half_width)
                else:
                    position, angle, s, d, psi, check = sample_stop_area(rng, geo, scenario, half_width,
                                                                         start_line=profile == "startarea")
                footprint = car_footprint(position, angle, margin=0.0)
            else:
                s, d, psi = sample_pose(rng, geo, scenario, half_width)
                position, angle = car_transform(geo, s, d, psi)
                footprint, check = car_footprint(position, angle), True
            if not check or not any(_overlap(footprint, poly) for poly in polys):
                break
            rejected += 1
        red = bool(rng.random() < 0.5)
        signal["green_step"] = None if red else 0
        car = SimpleNamespace(hull=SimpleNamespace(position=(float(position[0]), float(position[1])),
                                                   angle=float(angle)))
        rgbs[i] = rgb_cam.render(car, step)
        labels[i] = downsample_labels(label_cam.render(car, step))
        decode_error = max(decode_error, label_cam.decode_error)
        pose[i] = (s, d, psi)
        curvature[i] = _curvature(geo, s)
        frame_index[i] = step
        signal_red[i] = red
        stop_dist[i] = _wrap(signal["stop_s"] - (s + FRONT_BUMPER), geo.length)
        panel_ego[i] = to_ego(position, angle, signal["x"], signal["y"])
        for j, o in enumerate(scenario["obstacles"]):
            ex, ey = to_ego(position, angle, o["x"], o["y"])
            vehicles[i, j] = (ex, ey, _wrap(o["angle"] - angle, 2 * math.pi), o["width"], o["length"], o["height"])
    kinds = np.array([KINDS.index(o["vehicle_type"]) for o in scenario["obstacles"]], np.int16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, rgb=rgbs, label=labels, pose=pose, curvature=curvature, frame=frame_index,
                        signal_red=signal_red, stop_dist=stop_dist, panel_ego=panel_ego, vehicles=vehicles,
                        vehicle_kind=kinds, weather=np.array(weather), seed=np.array(seed),
                        half_width=np.array(half_width))
    return dict(split=split, seed=seed, weather=weather, frames=frames, seconds=round(time.time() - started, 1),
                decode_error=decode_error, rejected=rejected, half_width=round(half_width, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--train", type=int, default=40, help="날씨당 train seed 수")
    parser.add_argument("--val", type=int, default=6)
    parser.add_argument("--test", type=int, default=10)
    parser.add_argument("--frames", type=int, default=150, help="train seed당 프레임")
    parser.add_argument("--eval-frames", type=int, default=60, help="val/test seed당 프레임")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--profile", choices=("normal", "hard", "stoparea", "startarea"), default="normal",
                        help="hard: 차량 맞닿음·크게 돈 방향·도로 밖·기둥 옆·정지선 바로 앞 위주, "
                             "stoparea: 정지선 앞뒤 35m, startarea: 출발선 앞 40m~뒤 15m(정상·크게 돈 방향·도로 밖)")
    parser.add_argument("--seed-offset", type=int, default=0,
                        help="분할 seed 범위 안에서 시작점을 옮긴다(다른 데이터셋과 seed가 겹치지 않게)")
    args = parser.parse_args()

    root = DATA_DIR / args.name
    jobs = []
    for split, per_weather, frames in (("train", args.train, args.frames), ("val", args.val, args.eval_frames),
                                       ("test", args.test, args.eval_frames)):
        if per_weather <= 0:
            continue
        for seed, weather in pick_seeds(split, per_weather, args.seed_offset):
            path = root / split / f"seed_{seed}.npz"
            if not path.exists():
                jobs.append((split, seed, weather, frames, path, args.profile))
    print(f"{len(jobs)} seeds to generate → {root}", flush=True)
    started = time.time()
    results = []
    with Pool(args.workers, initializer=_init_worker) as pool:
        for k, result in enumerate(pool.imap_unordered(generate_seed, jobs), 1):
            results.append(result)
            if result["decode_error"] > 3:
                print(f"  WARNING label decode error {result['decode_error']} seed {result['seed']}", flush=True)
            if k % 10 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} done, {time.time() - started:.0f}s", flush=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"seeds": []}
    manifest["seeds"] = sorted(manifest["seeds"] + results, key=lambda r: (r["split"], r["seed"]))
    manifest["classes"] = list(__import__("common").CLASSES)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"finished in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
