"""계획·제어 실험대: 정답 정보로 주행 전략의 상한을 잰다(개발 도구, 제출 ZIP 제외).

질문: 인식이 완벽하다면 어떤 경로·속도·신호 전략으로 몇 초에 깨끗하게(도로 100%, 충돌 0, 위반 0) 도는가?
실제 주행 코드(controller.py)는 정답을 읽으면 안 된다(규칙 R3). 이 도구는 전략을 고르고 목표치를 정하는 데만 쓴다.

정답으로 쓰는 것: 트랙 기하, 다른 차량의 미래 위치(시간표), 신호가 초록으로 바뀌는 시각.

구성
- 경로: 앞 horizon m 구간을 도로 폭 안(차량이 있으면 피하는 쪽)으로 제한한 탄성 띠(elastic band).
  세계 좌표에서 펴서 곡선 안쪽을 자르고 차량 사이를 누빈다.
- 속도: 경로 곡률로 sqrt(a_lat/κ), 100km/h 상한. 옆으로 비켜야 할 양으로도 제한한다(a_tr).
  가속·제동은 거의 즉시라(0→100km/h 0.6초, 100→0 3.9m) 짧은 창만 본다.
- 신호: 정지선 hold m 앞에서 기다렸다가 초록 launch 초 전에 출발한다(초록은 15m 구간 진입 3초 뒤).
- 조향: Pure Pursuit(기본) 또는 Stanley(실험에서 더 나빴다).

모드
- physics: 빈 트랙에서 가속(목표 100)과 제동(목표 0) 측정
- empty: 방해 차량을 치운 트랙에서 한 바퀴
- traffic: 방해 차량 30대와 함께 한 바퀴

예 (assignment1 venv의 python으로, 이 폴더에서)
    python lap_lab.py physics
    python lap_lab.py empty --preset empty_best
    python lap_lab.py traffic --preset traffic_best --set a_lat=45 --set m_d=0.8 --verbose
결과 요약은 assignment3/data/planning_runs/ 에 JSON으로 남는다(git 제외).

2026-12-11 측정 기준값(seed 5,000,000~5,000,007)
- empty_best : 8/8 깨끗, 평균 40.19초
- empty_fast : 7/8 깨끗, 평균 38.52초
- traffic_best: 3/8 깨끗(62~67초). 나머지 5개는 충돌 1~2회나 도로 이탈.
  남은 충돌은 대부분 오토바이(흔들림·차로 변경)와 고속 지그재그 추종 오차
- 참고: 리더보드 1위 38.28초(도로 100%, 충돌 0, 위반 0)
"""
import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.dont_write_bytecode = True  # env/ 아래에 캐시 파일을 만들지 않는다(R1)
A3_DIR = Path(__file__).resolve().parents[2]
if str(A3_DIR / "env") not in sys.path:
    sys.path.insert(0, str(A3_DIR / "env"))

import numpy as np  # noqa: E402

from assignment3_scene import RoadGeometry  # noqa: E402
from assignment3_sim import FinalDrivingEnv, map_layout, signal_is_red  # noqa: E402

RUNS_DIR = A3_DIR / "data" / "planning_runs"
SEED_BASE = 5_000_000  # 주행 회귀용 범위(1천만 미만). 비전 학습·평가 seed와 겹치지 않는다
DT = 0.02
VMAX = 100 / 3.6
HALF_CAR = 1.24        # 바퀴 포함 반폭(m)
FRONT, REAR = 2.6, 2.4  # 차체 중심에서 앞·뒤 끝(m)

DEFAULTS = dict(
    a_lat=20.0,        # 곡선 횡가속 한계(m/s²). 클수록 빠르지만 도로 이탈 위험
    edge=0.3,          # 도로 가장자리 여유(m)
    ctrl="pursuit",    # "pursuit" | "stanley"
    k_look=0.3, L0=4.0, Lmin=6.0, Lmax=18.0,  # Pure Pursuit 주시 거리 = clip(k_look·v + L0, Lmin, Lmax)
    k_st=3.0, t_prev=0.08,                     # Stanley 이득, 조향 지연 보상 미리보기(초)
    horizon=80, iters=40, alpha=0.5,           # 탄성 띠: 앞 거리(m), 반복 수, 펴는 세기
    win0=4.0, win_k=0.3,                       # 속도 제한을 볼 앞 거리 = win0 + win_k·v
    a_brake=60.0, hold=9.5, launch=0.5,        # 신호: 감속 곡선, 대기 위치(정지선 앞 m), 초록 몇 초 전 출발
    m_d=0.35, m_s=1.0,                         # 차량 옆 여유(m), 앞뒤 여유(m)
    a_tr=0.0,                                  # 옆으로 비키는 데 쓸 횡가속(m/s²). 0이면 끈다
    commit=0.0,                                # 차량이 이 거리(m) 안에 들어오면 추월 방향을 고정한다
    env_before=0.0, env_after=0.0,             # 도착 예상 시각 앞뒤 몇 초 동안의 차량 움직임 범위를 피한다
)
PRESETS = {
    "empty_best": dict(a_lat=30.0),
    "empty_fast": dict(a_lat=45.0),
    "traffic_best": dict(a_lat=30.0, iters=200, m_s=2.0, win_k=0.6, commit=25.0, k_look=0.2, L0=3.0, Lmin=4.0,
                         Lmax=10.0, m_d=0.6, a_tr=10.0, env_before=0.5, env_after=1.0),
}


class Track:
    """중심선을 ds 간격으로 다시 뽑은 표. 투영과 조회를 빠르게 한다."""

    def __init__(self, geo, ds=0.25):
        self.L = geo.length
        self.n = int(self.L / ds)
        self.ds = self.L / self.n
        points, normals = [], []
        for i in range(self.n):
            p, q = geo.pose(i * self.ds)
            points.append(p)
            normals.append(q / np.linalg.norm(q))
        self.P, self.N = np.array(points), np.array(normals)
        t = np.roll(self.P, -1, 0) - np.roll(self.P, 1, 0)
        self.T = t / np.linalg.norm(t, axis=1)[:, None]

    def project(self, pos, hint):
        idx = (hint + np.arange(-80, 81)) % self.n
        j = idx[np.argmin(np.sum((self.P[idx] - pos) ** 2, axis=1))]
        rel = pos - self.P[j]
        return (j * self.ds + float(rel @ self.T[j])) % self.L, float(rel @ self.N[j]), int(j)

    def at(self, s):
        i = np.round(np.asarray(s) / self.ds).astype(int) % self.n
        return self.P[i], self.N[i]


def wrap(x, length):
    return (x + length / 2) % length - length / 2


def clear_traffic(env):
    """이 프로세스 안의 시간표 사본만 바꿔 방해 차량을 멀리 보낸다(env/ 파일은 그대로)."""
    timeline = env._traffic_timeline
    poses = np.array(timeline.poses, copy=True)
    poses[:, :, 0] += 1e5
    try:
        timeline.poses = poses
    except AttributeError:
        object.__setattr__(timeline, "poses", poses)


def plan(tr, s, d, v, step, hw, p, traffic, sides):
    """앞 구간 경로 X(세계 좌표)와 목표 속도를 만든다. 진단용으로 plan.last에 제한 범위를 남긴다."""
    K = int(p["horizon"]) + 1
    ks = np.arange(K, dtype=float)
    P, N = tr.at(s + ks)
    limit = hw - HALF_CAR - p["edge"]
    lo, hi = np.full(K, -limit), np.full(K, limit)
    if traffic is not None:
        tl, widths, lengths = traffic
        rel_now = wrap(tl.travel[min(step, tl.steps)] % tr.L - s, tr.L)
        for i in np.nonzero((rel_now > -12) & (rel_now < K + 12))[0]:
            t_arr = max(rel_now[i], 0.0) / max(v, 8.0)
            f = step + int(t_arr / DT)
            frames = np.clip(np.arange(f - int(p["env_before"] / DT), f + int(p["env_after"] / DT) + 1, 5), 0, tl.steps)
            rels = wrap(tl.travel[frames, i] % tr.L - s, tr.L)
            lats = np.asarray(tl.lateral[frames, i], float)
            w, length = widths[i], lengths[i]
            a = max(int(math.floor(rels.min() - length / 2 - FRONT - p["m_s"])), 0)
            b = min(int(math.ceil(rels.max() + length / 2 + REAR + p["m_s"])), K - 1)
            if a > b:
                continue
            need_left = float(lats.max()) + w / 2 + HALF_CAR + p["m_d"]
            need_right = float(lats.min()) - w / 2 - HALF_CAR - p["m_d"]
            stuck = (sides.get(i) == "left" and need_left > limit) or (sides.get(i) == "right" and need_right < -limit)
            if i not in sides or float(rels.min()) > p["commit"] or stuck:
                sides[i] = "left" if (limit - need_left) > (need_right + limit) else "right"
            if sides[i] == "left":
                lo[a:b + 1] = np.maximum(lo[a:b + 1], need_left)
            else:
                hi[a:b + 1] = np.minimum(hi[a:b + 1], need_right)
    bad = lo > hi
    lo[bad] = hi[bad] = (lo[bad] + hi[bad]) / 2
    v_tr = VMAX
    if p["a_tr"] > 0:
        k1 = np.arange(1, min(K, 45))
        need = np.maximum(np.maximum(lo[k1] - d, d - hi[k1]), 0.0)
        mask = need > 0.05
        if mask.any():
            v_tr = float(np.min(k1[mask] * np.sqrt(p["a_tr"] / (2 * need[mask]))))
    dk = np.clip(np.zeros(K), lo, hi)
    dk[0] = d
    for _ in range(int(p["iters"])):
        X = P + N * dk[:, None]
        X[1:-1] += p["alpha"] * ((X[:-2] + X[2:]) / 2 - X[1:-1])
        dk = np.clip(np.einsum("ij,ij->i", X - P, N), lo, hi)
        dk[0] = d
    X = P + N * dk[:, None]
    a, b, c = X[:-4], X[2:-2], X[4:]
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    kappa = 2 * cross / (np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1)
                         * np.linalg.norm(c - a, axis=1) + 1e-9)
    vlim = np.minimum(VMAX, np.sqrt(p["a_lat"] / np.maximum(kappa, 1e-6)))
    window = int(p["win0"] + p["win_k"] * v) + 1
    v_target = min(float(vlim[:max(window, 1)].min()), max(v_tr, 4.0))
    if bad.any():
        v_target = min(v_target, 8.0)
    plan.last = (lo, hi, dk, bad)
    return X, v_target


def pursuit(env, X, v, p):
    look = float(np.clip(p["k_look"] * v + p["L0"], p["Lmin"], p["Lmax"]))
    goal = X[min(int(round(look)), len(X) - 1)]
    angle = float(env.car.hull.angle)
    forward = np.array((-math.sin(angle), math.cos(angle)))
    right = np.array((math.cos(angle), math.sin(angle)))
    rear = np.asarray(env.car.hull.position) - forward * 1.64
    rel = goal - rear
    alpha = math.atan2(float(rel @ right), float(rel @ forward))
    delta = math.atan(2 * 3.24 * math.sin(alpha) / max(np.linalg.norm(rel), 1.0))
    return float(np.clip(delta / 0.4 * 30.0, -30, 30))  # 양수 = 오른쪽


def stanley(env, X, v, p):
    """앞바퀴 기준 Stanley + 경로 곡률 피드포워드. 2026-12-11 실험에서는 Pure Pursuit보다 나빴다."""
    angle = float(env.car.hull.angle)
    forward = np.array((-math.sin(angle), math.cos(angle)))
    right = np.array((math.cos(angle), math.sin(angle)))
    fp = np.asarray(env.car.hull.position) + forward * (1.6 + v * p["t_prev"])
    j = int(np.argmin(np.sum((X - fp) ** 2, axis=1)))
    j = min(max(j, 1), len(X) - 3)
    seg = X[j + 1] - X[j]
    tangent = seg / (np.linalg.norm(seg) + 1e-9)
    nearest = X[j] + tangent * float(np.clip((fp - X[j]) @ tangent, 0.0, np.linalg.norm(seg)))
    psi_e = math.atan2(float(tangent @ right), float(tangent @ forward))
    e = float((nearest - fp) @ right)
    a, b, c = X[j - 1], X[j + 1], X[j + 2]
    cross_z = (b - a)[0] * (c - b)[1] - (b - a)[1] * (c - b)[0]
    kappa_right = -2 * cross_z / (np.linalg.norm(b - a) * np.linalg.norm(c - b) * np.linalg.norm(c - a) + 1e-9)
    delta = psi_e + math.atan2(p["k_st"] * e, v + 1.0) + math.atan(3.24 * kappa_right)
    return float(np.clip(delta / 0.4 * 30.0, -30, 30))


def run_lap(job):
    seed, p, with_traffic, verbose = job
    started = time.time()
    env = FinalDrivingEnv(render_camera=False)
    env.reset(seed=seed)
    if not with_traffic:
        clear_traffic(env)
    tr = Track(RoadGeometry(env.track, env.half_width))
    hw = float(env.half_width)
    sig = env.scenario["signals"][0]
    tl = env._traffic_timeline
    obs = env.scenario["obstacles"]
    traffic = (tl, np.array([o["width"] for o in obs]), np.array([o["length"] for o in obs])) if with_traffic else None
    hint, sides, info, collisions, first_off = 0, {}, {}, [], None
    for step in range(15000):
        pos = np.asarray(env.car.hull.position, float)
        s, d, hint = tr.project(pos, hint)
        v = env.vehicle_state()["speed_kmh"] / 3.6
        X, vt = plan(tr, s, d, v, step, hw, p, traffic, sides)
        to_stop = wrap(sig["stop_s"] - (s + FRONT), tr.L)
        if 0 <= to_stop < 150 and signal_is_red(sig, step):
            green = sig.get("green_step")
            if not (green is not None and (green - step) * DT <= p["launch"]):
                vt = min(vt, math.sqrt(max(0.0, 2 * p["a_brake"] * (to_stop - p["hold"]))))
        if first_off is None and not env._on_road():
            first_off = dict(s=round(s, 1), v_kmh=round(v * 3.6), d=round(d, 2))
        steer = stanley(env, X, v, p) if p["ctrl"] == "stanley" else pursuit(env, X, v, p)
        before = info.get("collision_count", 0)
        _, _, term, trunc, info = env.step([steer, vt * 3.6])
        if verbose and traffic is not None and info.get("collision_count", 0) > before and len(collisions) < 3:
            lo, hi, dk, bad = plan.last
            i = int(np.argmin(np.sum((tl.poses[min(step, tl.steps), :, :2] - pos) ** 2, axis=1)))
            collisions.append(dict(step=step, s=round(s, 1), d=round(d, 2), v_kmh=round(v * 3.6),
                                   allowed_d=[round(float(lo[0]), 2), round(float(hi[0]), 2)], infeasible=bool(bad[:10].any()),
                                   vehicle=dict(kind=obs[i].get("vehicle_type"), rel=round(float(wrap(tl.travel[min(step, tl.steps), i] % tr.L - s, tr.L)), 1),
                                                lat=round(float(tl.lateral[min(step, tl.steps), i]), 2), side=sides.get(i))))
        if term or trunc:
            break
    return dict(seed=seed, half_width=round(hw, 2), weather=map_layout(seed)["weather"],
                end=info.get("termination_reason"), lap=info.get("lap_time"), lane=info.get("lane_reward"),
                collisions=info.get("collision_count"), violations=info.get("traffic_violations"),
                first_off=first_off, collision_detail=collisions, seconds=round(time.time() - started, 1))


def is_clean(r):
    return r["end"] == "finished" and r["lane"] >= 99.999 and r["collisions"] == 0 and r["violations"] == 0


def physics(seed):
    """빈 트랙에서 목표 100으로 가속한 뒤 목표 0으로 제동한다."""
    env = FinalDrivingEnv(render_camera=False)
    env.reset(seed=seed)
    clear_traffic(env)
    tr = Track(RoadGeometry(env.track, env.half_width))
    p = dict(DEFAULTS)
    hint, marks = 0, {}
    start = np.asarray(env.car.hull.position, float).copy()
    for step in range(150):
        pos = np.asarray(env.car.hull.position, float)
        s, d, hint = tr.project(pos, hint)
        v = env.vehicle_state()["speed_kmh"]
        for mark in (30, 50, 70, 90, 99):
            if v >= mark and mark not in marks:
                marks[mark] = (step * DT, float(np.linalg.norm(pos - start)))
        X, _ = plan(tr, s, d, v / 3.6, step, float(env.half_width), p, None, {})
        env.step([pursuit(env, X, v / 3.6, p), 100.0])
    print("가속(목표 100): " + ", ".join(f"{k}km/h {t:.2f}초/{m:.1f}m" for k, (t, m) in marks.items()))
    v0 = env.vehicle_state()["speed_kmh"]
    start, t0 = np.asarray(env.car.hull.position, float).copy(), env.step_count
    while env.vehicle_state()["speed_kmh"] > 0.5 and env.step_count - t0 < 500:
        pos = np.asarray(env.car.hull.position, float)
        s, d, hint = tr.project(pos, hint)
        X, _ = plan(tr, s, d, 0.0, env.step_count, float(env.half_width), p, None, {})
        env.step([pursuit(env, X, 0.0, p), 0.0])
    moved = float(np.linalg.norm(np.asarray(env.car.hull.position, float) - start))
    print(f"제동(목표 0): {v0:.0f}km/h → 정지 {(env.step_count - t0) * DT:.2f}초, {moved:.1f}m, 도로 위 {env._on_road()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("physics", "empty", "traffic"))
    parser.add_argument("--preset", choices=sorted(PRESETS), help="검증된 설정에서 시작한다")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="설정 하나를 바꾼다(여러 번 가능)")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed-base", type=int, default=SEED_BASE)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--verbose", action="store_true", help="충돌 순간의 상황을 출력한다")
    args = parser.parse_args()

    if args.mode == "physics":
        physics(args.seed_base)
        return
    params = dict(DEFAULTS, **PRESETS.get(args.preset, {}))
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in DEFAULTS:
            parser.error(f"모르는 설정: {key} (가능: {', '.join(DEFAULTS)})")
        params[key] = value if isinstance(DEFAULTS[key], str) else float(value)
    seeds = [args.seed_base + i for i in range(args.seeds)]
    jobs = [(s, params, args.mode == "traffic", args.verbose) for s in seeds]
    started = time.time()
    with Pool(min(args.workers, len(jobs))) as pool:
        rows = pool.map(run_lap, jobs)

    clean = [r for r in rows if is_clean(r)]
    finished = [r for r in rows if r["end"] == "finished"]
    laps = [r["lap"] for r in clean]
    print(f"[{args.mode}] preset={args.preset} set={args.set}")
    print(f"  깨끗한 완주 {len(clean)}/{len(rows)}, 완주 {len(finished)}/{len(rows)}, "
          + (f"깨끗한 랩 평균 {np.mean(laps):.2f}초 (최소 {min(laps):.2f}, 최대 {max(laps):.2f})" if laps else "깨끗한 랩 없음"))
    for r in rows:
        mark = "OK  " if is_clean(r) else "FAIL"
        print(f"  {mark} seed {r['seed']} hw {r['half_width']} {r['weather']}: {r['end']}, lap {r['lap']}, "
              f"lane {r['lane']:.1f}%, 충돌 {r['collisions']}, 위반 {r['violations']}"
              + (f", 첫 이탈 {r['first_off']}" if r["first_off"] and not is_clean(r) else ""))
        for c in r["collision_detail"]:
            print(f"        충돌: {json.dumps(c, ensure_ascii=False)}")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out = RUNS_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.mode}_{args.preset or 'custom'}.json"
    out.write_text(json.dumps(dict(mode=args.mode, preset=args.preset, params=params, rows=rows,
                                   seconds=round(time.time() - started, 1)), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  저장: {out}")


if __name__ == "__main__":
    main()
