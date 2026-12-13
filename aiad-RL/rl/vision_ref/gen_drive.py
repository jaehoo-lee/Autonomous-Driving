"""실주행 프레임 평가 세트(개발 도구, 제출 ZIP 제외).

gen_data.py는 카메라 자세를 표본으로 뽑는다. 이 도구는 env를 물리 그대로 step하며
정답을 아는 자동 운전(슬라럼 + 신호 정지)으로 달리고, 주행 중 실제 RGB와 같은 순간의 라벨을 저장한다.
학습 데이터 분포가 실제 주행 분포와 맞는지 확인하는 용도다. 정답(env 내부 값)은 운전과 라벨에만 쓴다.

예: python gen_drive.py --name v1 --per-weather 6 --steps 6000 --every 25
"""
import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

from common import DATA_DIR, WEATHERS
import gen_data as G

DRIVE_BASE = 40_000_000
_WORKER = {}


def _init_worker():
    from label_renderer import LabelRenderer
    _WORKER["env"] = G.FinalDrivingEnv(render_camera=True)
    _WORKER["label"] = LabelRenderer()


def pick_seeds(per_weather):
    chosen = {w: [] for w in WEATHERS}
    seed = DRIVE_BASE
    while any(len(v) < per_weather for v in chosen.values()):
        weather = G.map_layout(seed)["weather"]
        if len(chosen[weather]) < per_weather:
            chosen[weather].append(seed)
        seed += 1
    return [(s, w) for w in WEATHERS for s in chosen[w]]


def project(geo, position, hint):
    """차 위치 → (s, 횡위치 d). hint 근처만 찾는다."""
    best = None
    for s in np.arange(hint - 8.0, hint + 8.0, 0.25):
        point, normal = geo.pose(s)
        normal = normal / np.linalg.norm(normal)
        forward = np.array((-normal[1], normal[0]))
        along = float((position - point) @ forward)
        if best is None or abs(along) < abs(best[2]):
            best = (s % geo.length, float((position - point) @ normal), along)
    return best[0], best[1]


def autopilot(env, geo, s_car, d_car, rng, state):
    """정답 기반 운전: 가장 가까운 앞차의 반대 차로로 Pure Pursuit, 빨간불이면 정지선 앞에 선다."""
    hw = float(env.half_width)
    step = env.step_count
    timeline = env._traffic_timeline
    travel = timeline.travel[min(step, timeline.steps)] % geo.length
    lateral = timeline.lateral[min(step, timeline.steps)]
    target = state.get("target", hw / 2)
    nearest = None
    for i, o in enumerate(env.scenario["obstacles"]):
        rel = G._wrap(travel[i] - s_car, geo.length)
        if -o["length"] / 2 - 3.0 < rel < 55.0 and rel - o["length"] / 2 > 1.0:
            if nearest is None or rel < nearest[0]:
                nearest = (rel, lateral[i])
    if nearest is not None and nearest[0] < 35.0:
        target = -math.copysign(hw / 2, nearest[1]) if abs(nearest[1]) > 0.3 else hw / 2
    state["target"] = target
    speed_kmh = env.vehicle_state()["speed_kmh"]
    lookahead = float(np.clip(0.9 * speed_kmh / 3.6 + 5.0, 7.0, 14.0))
    point, normal = geo.pose(s_car + lookahead)
    normal = normal / np.linalg.norm(normal)
    goal = point + normal * target
    angle = float(env.car.hull.angle)
    forward = np.array((-math.sin(angle), math.cos(angle)))
    right = np.array((math.cos(angle), math.sin(angle)))
    rear = np.asarray(env.car.hull.position) - forward * 1.64
    rel = goal - rear
    alpha = math.atan2(float(rel @ right), float(rel @ forward))
    delta = math.atan(2 * 3.24 * math.sin(alpha) / max(np.linalg.norm(rel), 1.0))
    steer = float(np.clip(delta / 0.4 * 30.0, -30, 30))
    # 가끔 조향을 흔들어 차로 가운데가 아닌 장면도 담는다.
    if state.get("kick", 0) > 0:
        steer = float(np.clip(steer + state["kick_value"], -30, 30))
        state["kick"] -= 1
    elif rng.random() < 0.004:
        state["kick"], state["kick_value"] = int(rng.integers(10, 25)), float(rng.uniform(-12, 12))
    speed = state.setdefault("cruise", float(rng.uniform(18, 32)))
    signal = env.scenario["signals"][0]
    stop = G._wrap(signal["stop_s"] - (s_car + G.FRONT_BUMPER), geo.length)
    if G.signal_is_red(signal, step) and 0 <= stop < 40:
        speed = float(np.clip(1.6 * (stop - 1.0), 0.0, speed))
        if stop < 12 and speed_kmh < 2.0:
            speed = 2.0  # 구역 안에서 천천히 다가가 5초 정지 종료를 피한다
    return [steer, speed]


def drive_seed(job):
    from label_renderer import downsample_labels
    seed, weather, steps, every, out_path = job
    started = time.time()
    env, label_cam = _WORKER["env"], _WORKER["label"]
    env.reset(seed=seed)
    scenario = env.scenario
    geo = G.RoadGeometry(env.track, env.half_width)
    label_cam.build(env.track, env.road_poly, scenario)
    signal = scenario["signals"][0]
    rng = np.random.default_rng([seed, 7])
    keys = ("rgb", "label", "pose", "curvature", "frame", "signal_red", "stop_dist", "panel_ego", "vehicles")
    out = {k: [] for k in keys}
    state, s_car, termination = {}, 0.0, None
    for _ in range(steps):
        position = np.asarray(env.car.hull.position, float)
        s_car, d_car = project(geo, position, s_car)
        command = autopilot(env, geo, s_car, d_car, rng, state)
        rgb, _, terminated, truncated, info = env.step(command)
        if terminated or truncated:
            termination = info["termination_reason"]
            break
        if env.step_count % every:
            continue
        position = np.asarray(env.car.hull.position, float)
        angle = float(env.car.hull.angle)
        s_now, d_now = project(geo, position, s_car)
        psi = G._wrap(angle - G._heading(geo, s_now), 2 * math.pi)
        out["rgb"].append(rgb)
        out["label"].append(downsample_labels(label_cam.render(env.car, env.step_count)))
        out["pose"].append((s_now, d_now, psi))
        out["curvature"].append(G._curvature(geo, s_now))
        out["frame"].append(env.step_count)
        out["signal_red"].append(G.signal_is_red(signal, env.step_count))
        out["stop_dist"].append(G._wrap(signal["stop_s"] - (s_now + G.FRONT_BUMPER), geo.length))
        out["panel_ego"].append(G.to_ego(position, angle, signal["x"], signal["y"]))
        out["vehicles"].append([(*G.to_ego(position, angle, o["x"], o["y"]), G._wrap(o["angle"] - angle, 2 * math.pi),
                                 o["width"], o["length"], o["height"]) for o in scenario["obstacles"]])
    arrays = dict(rgb=np.array(out["rgb"], np.uint8), label=np.array(out["label"], np.uint8),
                  pose=np.array(out["pose"], np.float32), curvature=np.array(out["curvature"], np.float32),
                  frame=np.array(out["frame"], np.int32), signal_red=np.array(out["signal_red"], bool),
                  stop_dist=np.array(out["stop_dist"], np.float32), panel_ego=np.array(out["panel_ego"], np.float32),
                  vehicles=np.array(out["vehicles"], np.float32))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays, weather=np.array(weather), seed=np.array(seed),
                        half_width=np.array(float(env.half_width)),
                        vehicle_kind=np.array([G.KINDS.index(o["vehicle_type"]) for o in scenario["obstacles"]], np.int16))
    result = env.metrics.result()
    return dict(split="drive", seed=seed, weather=weather, frames=int(len(arrays["label"])),
                steps=int(env.step_count), progress=round(result["progress"], 1),
                collisions=result["collision_count"], violations=result["traffic_violations"],
                termination=termination, seconds=round(time.time() - started, 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--per-weather", type=int, default=6)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--every", type=int, default=25)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = DATA_DIR / args.name
    jobs = [(seed, weather, args.steps, args.every, root / "drive" / f"seed_{seed}.npz")
            for seed, weather in pick_seeds(args.per_weather)]
    started = time.time()
    results = []
    with Pool(args.workers, initializer=_init_worker) as pool:
        for result in pool.imap_unordered(drive_seed, jobs):
            results.append(result)
            print(f"  {result}", flush=True)
    manifest_path = root / "drive_manifest.json"
    manifest_path.write_text(json.dumps(sorted(results, key=lambda r: r["seed"]), indent=1))
    print(f"finished {len(results)} seeds, {sum(r['frames'] for r in results)} frames in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
