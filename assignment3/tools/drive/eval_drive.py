"""주행 코드 로컬 평가(개발 도구, 제출 ZIP 제외): 여러 맵을 실시간보다 빠르게 돌려 지표를 모은다.

controller.py와 같은 autodrive.Driver를 쓴다. 시뮬레이터를 같은 프로세스에서 직접 step하므로
실시간 지연(추론 중 이전 명령 유지)은 없다. 최종 확인은 launch.py로 실시간 주행을 한다.
정답 정보는 지표를 모으는 데만 쓴다(주행 판단에는 쓰지 않는다).

예 (assignment1 venv의 python으로, assignment3/에서)
    python tools/drive/eval_drive.py                       날씨마다 2개, 8개 맵
    python tools/drive/eval_drive.py --per-weather 4 --workers 6
    python tools/drive/eval_drive.py --seeds 6000003 6000010 --set A_LAT_CURVE=20
결과 요약은 assignment3/data/drive_runs/ 에 JSON으로 남는다(git 제외).
"""
import argparse
import os
import collections
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy 작은 행렬 계산이 다중 스레드로 수백 배 느려진다

sys.dont_write_bytecode = True
A3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A3))
sys.path.insert(0, str(A3 / "env"))

RUNS = A3 / "data" / "drive_runs"
SEED_BASE = 6_000_000
WEATHERS = ("clear", "cloudy", "sunset", "night")
_WORKER = {}


def apply_overrides(pairs):
    from autodrive import config as config07
    for pair in pairs:
        key, value = pair.split("=", 1)
        config = config07
        if key.startswith("v2."):              # v2 설정: --set v2.MARGIN_CAR=0.4
            from autodrive.v2 import config
            key = key[3:]
        if not hasattr(config, key):
            raise SystemExit(f"config에 없는 이름: {key}")
        setattr(config, key, type(getattr(config, key))(float(value)) if not isinstance(getattr(config, key), str) else value)


def _init(overrides, code=None):
    if code:                                   # 저장된 버전의 주행 코드로 돌린다(version.py가 남긴 사본)
        sys.path.insert(0, code)
    from assignment3_sim import FinalDrivingEnv
    import autodrive.driver
    from autodrive.driver import load_model
    autodrive.driver.WEIGHTS = A3 / "models" / "segnet.pt"
    apply_overrides(overrides)
    _WORKER["env"] = FinalDrivingEnv(render_camera=True)
    from autodrive.perception.segnet import SegModel
    import inspect
    if "benchmark" in inspect.signature(SegModel.__init__).parameters:   # 같은 입력에 같은 결과(재현 가능한 평가)
        _WORKER["model"] = SegModel(autodrive.driver.WEIGHTS, benchmark=False)
    else:                                                                # 옛 버전 코드: cudnn 설정을 밖에서 고정한다
        import torch
        cls = type(torch.backends.cudnn)
        cls.benchmark = property(lambda self: torch._C._get_cudnn_benchmark(),
                                 lambda self, value: torch._C._set_cudnn_benchmark(False))
        torch.backends.cudnn.deterministic = True
        _WORKER["model"] = load_model()


def truth(env, near=(-12.0, 45.0)):
    """정답(진단용): 내 차 도로 횡위치 d, 가까운 차량마다 (차체 좌표 앞 x 뒷면, 앞면, 도로 기준 d_min, d_max, 종류)."""
    import numpy as np
    hull = env.car.hull
    origin = np.array(hull.position, float)
    forward = np.array(hull.GetWorldVector((0.0, 1.0)), float)
    track = np.asarray(env.track, float)[:, 2:4]
    seg = np.roll(track, -1, 0) - track
    normal = np.stack([seg[:, 1], -seg[:, 0]], 1) / np.maximum(np.linalg.norm(seg, axis=1), 1e-6)[:, None]

    def lateral(point):
        i = int(np.argmin(np.hypot(*(track - point).T)))
        return float((point - track[i]) @ normal[i])
    out = []
    right = np.array([forward[1], -forward[0]])
    for spec in env.scenario["obstacles"]:         # 물리 객체는 멀면 멈춰 있다(위치가 낡음). 시나리오 값은 매 프레임 갱신
        c = np.array((spec["x"], spec["y"]), float)
        x = float((c - origin) @ forward)
        if near[0] < x < near[1] and abs(float((c - origin) @ right)) < 12.0:   # 고리 트랙의 다른 구간 차량은 뺀다
            d = lateral(c)
            out.append((round(x - spec["length"] / 2, 1), round(x + spec["length"] / 2, 1),
                        round(d - spec["width"] / 2, 2), round(d + spec["width"] / 2, 2), spec["vehicle_type"]))
    return round(lateral(origin), 2), sorted(out)


def _trace_row(step, driver, info, env):
    last = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in driver.last.items() if k != "aim"}
    tracks = [(round(t.s_rear - driver.world.s, 1), round(t.s_front - driver.world.s, 1), round(t.d_min, 2), round(t.d_max, 2),
               t.kind) for t in driver.world.tracks]
    d_true, vehicles = truth(env)
    return dict(step=step, lane=round(info["lane_reward"], 2), progress=round(info["progress"], 2),
                track_list=tracks, d_true=d_true, truth=vehicles, **last)


def run(job):
    from autodrive.driver import make_driver
    seed, trace_every = job
    env, model = _WORKER["env"], _WORKER["model"]
    rgb, info = env.reset(seed=seed)
    driver = make_driver(model)
    reasons = collections.Counter()
    events, trace, recent = [], [], []
    collisions, violations, step = 0, 0, 0
    started = time.perf_counter()
    while True:
        state = env.vehicle_state()
        command = driver.step(rgb, state["speed_kmh"], state["steering_deg"], step * 0.02)
        reasons[driver.last.get("reason", "error")] += 1
        rgb, _, terminated, truncated, info = env.step(command)
        step += 1
        if trace_every and step % trace_every == 0:
            trace.append(_trace_row(step, driver, info, env))
        if step % 10 == 0:
            recent = (recent + [_trace_row(step, driver, info, env)])[-15:]   # 사고 직전 3초
        if info["collision_count"] > collisions or info["traffic_violations"] > violations:
            kind = "collision" if info["collision_count"] > collisions else "red_light"
            events.append(dict(kind=kind, time=round(step * 0.02, 2), progress=round(info["progress"], 1),
                               driver=_trace_row(step, driver, info, env), history=recent))
            collisions, violations = info["collision_count"], info["traffic_violations"]
        if terminated or truncated:
            break
    total = sum(reasons.values())
    return dict(seed=seed, weather=env.scenario["weather"], road_width=round(2 * env.half_width, 2),
                end=info["termination_reason"], lap=info["lap_time"], elapsed=round(info["elapsed"], 2),
                progress=round(info["progress"], 2), lane=round(info["lane_reward"], 2),
                collisions=info["collision_count"], violations=info["traffic_violations"],
                speed_by={k: round(v / total, 3) for k, v in reasons.most_common(6)},
                events=events[:12], wall=round(time.perf_counter() - started, 1), trace=trace)


def pick_seeds(per_weather, base):
    from assignment3_sim import map_layout
    chosen = {w: [] for w in WEATHERS}
    seed = base
    while any(len(v) < per_weather for v in chosen.values()):
        weather = map_layout(seed)["weather"]
        if len(chosen[weather]) < per_weather:
            chosen[weather].append(seed)
        seed += 1
    return [s for w in WEATHERS for s in chosen[w]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-weather", type=int, default=2)
    parser.add_argument("--seed-base", type=int, default=SEED_BASE)
    parser.add_argument("--seeds", type=int, nargs="*", help="이 seed만 돌린다")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config 값 바꾸기")
    parser.add_argument("--name", default="", help="결과 파일 이름에 붙일 말")
    parser.add_argument("--trace", type=int, default=0, metavar="N", help="N 스텝마다 내부 상태를 결과에 남긴다")
    parser.add_argument("--code", help="저장된 버전(예: v00)의 주행 코드로 돌린다")
    args = parser.parse_args()
    seeds = args.seeds or pick_seeds(args.per_weather, args.seed_base)
    code = None
    if args.code:
        found = [p for p in (A3 / "data" / "versions").glob(f"{args.code}*") if p.is_dir()]
        if len(found) != 1:
            raise SystemExit(f"버전을 하나로 정할 수 없다: {args.code} → {found}")
        code = str(found[0])
    started = time.time()
    with Pool(min(args.workers, len(seeds)), initializer=_init, initargs=(args.set, code)) as pool:
        results = pool.map(run, [(seed, args.trace) for seed in seeds], chunksize=1)
    print(f"{'seed':>9} {'weather':>7} {'width':>5} {'end':>14} {'lap':>6} {'prog':>6} {'lane':>6} {'col':>3} {'red':>3}  speed limited by")
    for r in results:
        lap = f"{r['lap']:.1f}" if r["lap"] else "-"
        by = ", ".join(f"{k} {v:.0%}" for k, v in list(r["speed_by"].items())[:3])
        print(f"{r['seed']:>9} {r['weather']:>7} {r['road_width']:>5} {r['end']:>14} {lap:>6} {r['progress']:>6.1f} "
              f"{r['lane']:>6.1f} {r['collisions']:>3} {r['violations']:>3}  {by}")
    finished = [r for r in results if r["end"] == "finished"]
    clean = [r for r in finished if r["collisions"] == 0 and r["violations"] == 0 and r["lane"] >= 99.99]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    print(f"완주 {len(finished)}/{len(results)}, 깨끗한 완주 {len(clean)}, 평균 랩타임(완주) {mean([r['lap'] for r in finished]):.1f}초, "
          f"평균 차선 유지율 {mean([r['lane'] for r in results]):.1f}%, 충돌 {sum(r['collisions'] for r in results)}, "
          f"위반 {sum(r['violations'] for r in results)}  ({time.time() - started:.0f}초)")
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}{'_' + args.name if args.name else ''}.json"
    out.write_text(json.dumps(dict(overrides=args.set, results=results), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"결과: {out}")


if __name__ == "__main__":
    main()
