"""v2 단계 0: v07 기록으로 '좌표 섞임' 가설을 확인한다(개발 도구, 제출 ZIP 제외. 정답 정보는 분석에만 쓴다).

가설: v07은 내 차 s를 달린 길이(v·dt)로 적분하는데, 차량 위치는 도로 중심선 기준 s로 저장한다.
곡선 안쪽에서는 내가 중심선보다 짧게 달리므로 s가 덜 늘어 옆 차를 '아직 앞에 있다'고 보고,
바깥쪽에서는 '이미 지났다'고 본다.

자료: eval_drive --trace 기록(0.2초마다 track_list, truth, progress, s). 같은 seed로 env를 다시 만들어
  - 정답 내 차 중심선 s = 출발 투영 + progress × 둘레
  - 정답 차량 뒷면 s = 시간표 travel[step] − 길이/2
  - 내 위치의 도로 곡률(오른쪽으로 굽으면 +)
를 구한다.

예 (assignment1 venv python, assignment3/에서)
    python tools/v2/coord_check.py <기록 json 여러 개>
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

sys.dont_write_bytecode = True
A3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A3 / "env"))

import numpy as np  # noqa: E402

FRONT, REAR = 2.6, -2.4


def road_tables(env):
    """중심선 점, 누적 s, 오른쪽 법선, 오른쪽으로 굽는 곡률(5m 평활)."""
    pts = np.asarray(env.track, float)[:, 2:4]
    seg = np.roll(pts, -1, 0) - pts
    lengths = np.linalg.norm(seg, axis=1)
    starts = np.r_[0.0, np.cumsum(lengths)[:-1]]
    total = float(lengths.sum())
    tangent = seg / lengths[:, None]
    theta = np.arctan2(tangent[:, 1], tangent[:, 0])
    # 구간 i → i+1 방향 변화 / 거리 = 왼쪽 회전 곡률(수학 좌표, y 위). 오른쪽 +로 바꾼다
    dtheta = (np.roll(theta, -1) - theta + math.pi) % (2 * math.pi) - math.pi
    kappa_left = dtheta / np.maximum((lengths + np.roll(lengths, -1)) / 2, 1e-6)
    return pts, starts, lengths, total, -kappa_left


def kappa_at(table, s, window=5.0):
    pts, starts, lengths, total, kappa = table
    grid = (s + np.linspace(-window / 2, window / 2, 6)) % total
    idx = np.clip(np.searchsorted(starts, grid, side="right") - 1, 0, len(starts) - 1)
    return float(np.mean(kappa[idx]))


def analyse(job):
    seed, trace = job
    from assignment3_sim import FinalDrivingEnv
    env = FinalDrivingEnv(render_camera=False)
    env.reset(seed=seed)
    table = road_tables(env)
    total = table[3]
    s0 = env.metrics.previous                      # 출발 위치의 중심선 투영
    tl = env._traffic_timeline
    obs = env.scenario["obstacles"]
    lengths = np.array([o["length"] for o in obs])
    widths = np.array([o["width"] for o in obs])
    kinds = [o["vehicle_type"] for o in obs]
    # 시간표 횡위치 부호 확인: env 법선과 오른쪽 법선(진행 방향 기준)의 내적
    pts = table[0]
    seg0 = pts[1] - pts[0]
    right0 = np.array([seg0[1], -seg0[0]]) / np.linalg.norm(seg0)
    beta0 = np.asarray(env.track, float)[0, 1]
    sign = 1.0 if right0 @ np.array([math.cos(beta0), math.sin(beta0)]) > 0 else -1.0

    rows = []
    for row in trace:
        if "s" not in row or row.get("progress") is None:
            continue
        step = row["step"]
        s_true = s0 + row["progress"] / 100 * total
        rows.append((step, row["s"], s_true, row["d_true"], row.get("v", 0.0), row.get("track_list", [])))
    odo, errors = [], []
    for k in range(1, len(rows)):
        step, s_w, s_t, d, v, _ = rows[k]
        _, s_w0, s_t0, d0, v0, _ = rows[k - 1]
        ds_t = s_t - s_t0
        if ds_t < 0.5 or ds_t > 8.0:
            continue
        kap = kappa_at(table, s_t)
        odo.append((ds_t, s_w - s_w0, kap, (d + d0) / 2, v))
    for k, (step, s_w, s_t, d, v, tracks) in enumerate(rows):
        if step > tl.steps:
            continue
        # 지난 2초 동안의 주행 거리 오차(+면 v·dt가 중심선보다 더 늘었다 → 옆 차를 '이미 지났다' 쪽으로)
        back = max(0, k - 10)
        drift2 = (s_w - rows[back][1]) - (s_t - rows[back][2])
        kap = kappa_at(table, s_t)
        travel = tl.travel[step]
        rel_center = (travel - s_t + total / 2) % total - total / 2
        rear = rel_center - lengths / 2
        lat = sign * np.asarray(tl.lateral[step], float)
        for i in np.nonzero((rear < FRONT) & (rear + lengths > REAR))[0]:
            lo, hi = lat[i] - widths[i] / 2, lat[i] + widths[i] / 2
            best = None
            for tr in tracks:
                if tr[2] < hi + 0.3 and tr[3] > lo - 0.3:
                    err = tr[0] - rear[i]
                    if abs(err) < 15 and (best is None or abs(err) < abs(best)):
                        best = err
            moto = "motorcycle" in kinds[i]
            cls = "moto" if moto else ("big" if lengths[i] > 6 else "car")
            errors.append((best, kap, d, v, drift2, cls))
    return seed, odo, errors


def main():
    files = sys.argv[1:]
    jobs = []
    for f in files:
        data = json.loads(Path(f).read_text(encoding="utf-8"))
        for r in data["results"]:
            if r.get("trace"):
                jobs.append((r["seed"], r["trace"]))
    print(f"maps {len(jobs)}", file=sys.stderr)
    with Pool(8) as pool:
        out = pool.map(analyse, jobs, chunksize=2)
    odo = np.array([o for _, os_, _ in out for o in os_])
    err = [e for _, _, es in out for e in es]

    def cls_of(kap, d):
        if abs(kap) < 1 / 150:
            return "straight"
        if abs(kap) < 1 / 40:
            return "gentle"
        side = kap * d
        if abs(d) < 0.7:
            return "curve_center"
        return "curve_inner" if side > 0 else "curve_outer"

    print("\n== 1. 주행 거리 적분: 0.2초 구간마다 v·dt 증가 / 정답 중심선 s 증가 ==")
    print(f"{'구간':14s} {'표본':>6s} {'비율 중앙값':>10s} {'p10':>6s} {'p90':>6s} {'예상 1−κd':>9s} {'|d| 중앙값':>9s}")
    groups = {}
    for ds_t, ds_w, kap, d, v in odo:
        groups.setdefault(cls_of(kap, d), []).append((ds_w / ds_t, 1 - kap * d, abs(d)))
    for name in ("straight", "gentle", "curve_center", "curve_inner", "curve_outer"):
        g = np.array(groups.get(name, []))
        if len(g) == 0:
            continue
        print(f"{name:14s} {len(g):6d} {np.median(g[:, 0]):10.3f} {np.percentile(g[:, 0], 10):6.3f} "
              f"{np.percentile(g[:, 0], 90):6.3f} {np.median(g[:, 1]):9.3f} {np.median(g[:, 2]):9.2f}")
    print("\n== 2. 옆에 있는 차량의 기억 위치 오차(기억 접점 s − 정답 뒷면 s, +는 '아직 앞'), 내 위치 기준 분류 ==")
    print(f"{'구간':14s} {'종류':5s} {'표본':>6s} {'기억 없음':>8s} {'중앙값':>7s} {'p10':>6s} {'p90':>6s} {'>+3m':>6s} {'<−3m':>6s}")
    table = {}
    for best, kap, d, v, drift2, c in err:
        table.setdefault((cls_of(kap, d), c), []).append(best)
        table.setdefault((cls_of(kap, d), "all"), []).append(best)
    for name in ("straight", "gentle", "curve_center", "curve_inner", "curve_outer"):
        for c in ("car", "big", "moto", "all"):
            vals = table.get((name, c), [])
            if not vals:
                continue
            have = np.array([x for x in vals if x is not None])
            miss = 1 - len(have) / len(vals)
            if len(have) == 0:
                continue
            print(f"{name:14s} {c:5s} {len(vals):6d} {miss:8.0%} {np.median(have):+7.2f} {np.percentile(have, 10):+6.2f} "
                  f"{np.percentile(have, 90):+6.2f} {np.mean(have > 3):6.0%} {np.mean(have < -3):6.0%}")
    print("\n== 3. 기억 위치 오차와 지난 2초 주행 거리 오차(v·dt − 중심선, +는 더 많이 셈) ==")
    have = np.array([(b, drift2, v) for b, kap, d, v, drift2, c in err if b is not None])
    for lo, hi in ((-99, -2), (-2, -1), (-1, -0.3), (-0.3, 0.3), (0.3, 1), (1, 2), (2, 99)):
        m = (have[:, 1] >= lo) & (have[:, 1] < hi)
        if m.sum() < 5:
            continue
        print(f"  drift2 [{lo:+5.1f}, {hi:+5.1f}) 표본 {m.sum():5d}  기억 오차 중앙값 {np.median(have[m, 0]):+6.2f}  "
              f"p90 {np.percentile(have[m, 0], 90):+6.2f}  속도 중앙값 {np.median(have[m, 2]):5.1f}km/h")
    r = np.corrcoef(have[:, 0], have[:, 1])[0, 1]
    slope = np.polyfit(have[:, 1], have[:, 0], 1)
    print(f"  상관계수 {r:+.3f}, 기울기 {slope[0]:+.2f}(가설: −1), 절편 {slope[1]:+.2f}")
    for vlo, vhi in ((0, 40), (40, 70), (70, 101)):
        m = (have[:, 2] >= vlo) & (have[:, 2] < vhi)
        if m.sum() > 20:
            print(f"  속도 {vlo}~{vhi}km/h: 표본 {m.sum()}, 기억 오차 중앙값 {np.median(have[m, 0]):+.2f}, "
                  f"|drift2| 중앙값 {np.median(np.abs(have[m, 1])):.2f}, 상관 {np.corrcoef(have[m, 0], have[m, 1])[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
