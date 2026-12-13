"""④' 통로(corridor) 계획기 (aiad-pass, C.PLANNER2=1).

v07 계획기(planning.py)는 차량마다 '옆을 지나는 고원'을 놓고 그 사이를 코사인으로 이었다. 그래서
  - 고원 경계에 큰 여유(앞뒤 LONG_MARGIN, 옆 TARGET_MARGIN 1.3m)가 쌓여 늦게 출발하고 멀리 떨어져 지났고,
  - 남은 거리로 옮길 수 있는 속도를 횡가속 규칙(12m/s²)으로 따로 깎았다(facts 7.8·7.9절).
여기서는
  1. 차량을 시간에 따라 움직이는 상자로 보고(6km/h), 내 차 중심 s마다 '지나가도 되는 d 범위'(통로)를 만든다.
     자동차·큰 차는 차로를 바꾸지 않고 차로 중앙(±0.15m)으로 다닌다(facts 4절): 횡위치를 차로 중앙에 붙이고
     폭은 차종 값을 쓴다. 지난 차의 앞면은 그 차가 우리 뒤 범퍼보다 뒤로 가는 순간 바로 풀린다.
  2. 통로 안에서 가장 매끄러운 d(s)를 최소제곱(1·2·3차 차분)으로 구한다. 경계는 벌점으로 지키고 반복한다.
     최소로 옮기므로 경계에 붙어 지난다(여유 = P2_CLEAR).
  3. 속도는 경로 자체의 곡률(도로 곡률 + d'')로만 정한다. 같은 경로는 어느 속도에서나 같은 조향으로 따라간다
     (facts 5.6절). 제동 거리 안의 곡률만 본다.
"""
import math

import numpy as np

from . import config as C
from .planning import Plan, finish
from .world import WIDTH


class PathPlan(Plan):
    """격자 경로 d(s). offset은 선형 보간(빠름)."""

    def __init__(self, ss, ds, limits, blocked):
        knots = [(float(ss[i]), float(ss[i + 4]), float(ds[i]), float(ds[i + 4])) for i in range(0, len(ss) - 4, 4)]
        super().__init__(knots, 0.0, "", blocked, limits)
        self.ss, self.ds = ss, ds

    def offset(self, s):
        return float(np.interp(s, self.ss, self.ds))

    def offsets(self, s):
        return np.interp(s, self.ss, self.ds)


def _second(n):
    m = np.zeros((n - 2, n))
    r = np.arange(n - 2)
    m[r, r], m[r, r + 1], m[r, r + 2] = 1.0, -2.0, 1.0
    return m


_CACHE = {}


def _ops(n, h):
    key = (n, h)
    if key not in _CACHE:
        d1 = np.diff(np.eye(n), axis=0) / h
        d2 = _second(n) / h ** 2
        d3 = np.diff(d2, axis=0) / h
        base = C.P2_W1 * d1.T @ d1 + C.P2_W2 * d2.T @ d2 + C.P2_W3 * d3.T @ d3
        _CACHE[key] = (base, d2)
    return _CACHE[key]


def _obstacles(world, road, vehicles, d_now):
    """(id, s 뒷면, s 앞면, d_lo, d_hi, moto) 내 차 중심 기준 상대 s. 기억 + 설명 안 되는 이번 검출."""
    W = road.width
    out, boxes = [], []
    for track in world.tracks:
        rear = track.s_back - world.s
        front = track.s_front - world.s
        if front + C.P2_LONG - C.REAR_X <= 0:
            continue
        moto = track.kind == "moto" or (C.MOTO_STICKY > 0 and track.moto_count >= C.MOTO_STICKY)
        lo, hi = track.box(d_now)
        if not moto and getattr(track, "lane_locked", False):
            c = track.lane * W / 2                      # 고정한 차로의 중앙, 차종 폭
            half = WIDTH[track.kind] / 2 + 0.15
            lo, hi = c - half, c + half
        elif C.P2_SNAP and not moto and track.moto_count < 3:
            c = (lo + hi) / 2
            if abs(c) > C.P2_SNAP_MIN * W:              # 한쪽 차로에 있다: 차로 중앙, 차종 폭
                c = math.copysign(W / 2, c)
                half = WIDTH[track.kind] / 2 + 0.15
                lo, hi = c - half, c + half
        if C.WM_BULGE and len(road.kappa_s) > 1:
            # 곡선에서 직사각형 앞뒤 모서리는 차로 중심선보다 바깥으로 L²κ/8 나온다. 내 차도 앞 모서리가
            # 내 경로보다 바깥으로 FRONT_X²κ/2 나간다. 둘 다 곡선 바깥쪽(오른쪽으로 굽으면 왼쪽)으로 넓힌다
            kap = float(np.interp((rear + front) / 2, road.kappa_s, road.kappa_sgn))
            length = front - rear
            veh = length ** 2 / 8 if length >= C.WM_BULGE_MINLEN else 0.0   # 짧은 차·오토바이는 몇 cm라 뺀다
            bulge = (veh + C.WM_BULGE_EGO * C.FRONT_X ** 2 / 2) * abs(kap)
            bulge = min(bulge, C.WM_BULGE_MAX)
            if kap > 0:
                lo -= bulge
            else:
                hi += bulge
        if moto and C.P2_MOTO_STEADY >= 0:
            # 차로 중앙(±0.6m)에 있는 오토바이는 흔들려도 ±0.55m 안이다(facts 8절): 작은 여유. 벗어나 있으면 차로 변경 중
            c = (lo + hi) / 2
            if abs(abs(c) - W / 2) < C.P2_MOTO_LANE_TOL:
                moto = 2
        boxes.append((rear, front, lo, hi))
        out.append((track.track_id, rear, front, lo, hi, moto))
    for vehicle in vehicles:
        if vehicle.s_far < 0 or vehicle.s_near > C.DETECTION_RANGE:
            continue
        if any(b0 - 2.0 <= vehicle.s_far and vehicle.s_near <= b1 + 1.0
               and lo - 0.4 <= vehicle.d_min and vehicle.d_max <= hi + 0.4 for b0, b1, lo, hi in boxes):
            continue
        c, half = (vehicle.d_min + vehicle.d_max) / 2, max((vehicle.d_max - vehicle.d_min) / 2, C.WIDTH_MOTO / 2)
        out.append((None, vehicle.s_near - C.OVERHANG_CAR, max(vehicle.s_far, vehicle.s_near + C.LENGTH_MOTO),
                    c - half, c + half, True))
    if C.P2_BLIND:
        # 본 적 없는 곡선 안쪽 차로: 차로 중앙에 차가 있다고 본다(id "blind"는 막혀도 서지 않는다)
        real = list(out)
        for s0, s1, side in world.blind_spans(road):
            if C.P2_BLIND_OUTER > 0 and any((lo_ + hi_) * side < 0 and rear_ < s1 + C.P2_BLIND_OUTER and front_ > s0 - 3.0
                                            for _, rear_, front_, lo_, hi_, _m in real):
                continue    # 바깥 차로에 보이는 차가 있다: 보이는 위험이 우선(바깥에 붙었다가 그 차 뒤에 갇혀 섰다, seed 7000015)
            c = side * W / 2
            out.append(("blind", s0, s1, c - C.P2_BLIND_HALF, c + C.P2_BLIND_HALF, False))
    return sorted(out, key=lambda o: o[1])


def plan2(scene, world, speed):
    road = scene.road
    v = max(speed, 0.0)
    d_now = road.offset
    W = road.width
    if C.P2_SPLIT:
        # 도로 경계는 채점 기준(바퀴 중심 ±1.1m)으로, 차량 충돌은 차체(1.38m)로 본다
        limit = W - C.P2_WHEEL_HALF - C.P2_EDGE_PERC
    else:
        limit = W - C.P2_EGO_HALF - C.EDGE_MARGIN
    h = C.P2_STEP
    ss = np.arange(0.0, C.P2_HORIZON + 1e-6, h)
    n = len(ss)
    limits = {"max": C.V_MAX}
    sides = getattr(world, "_p2_sides", {})
    k = C.OBJ_SPEED / max(v, 1.5 * C.OBJ_SPEED)          # 차량도 앞으로 간다: 내 차가 s만큼 갈 때 k·s
    obstacles = _obstacles(world, road, scene.vehicles, d_now)
    slope = np.zeros(n)
    kap = np.zeros(n)
    if (C.P2_RACE > 0 or C.P2_CURVE_EDGE > 0) and len(road.kappa_s) > 1:
        # 도로 곡률(오른쪽 +)을 격자에. 실제 달리는 경로의 곡률 ≈ 도로 곡률 + d''
        kap = np.interp(ss, road.kappa_s, road.kappa_sgn, left=0.0, right=0.0)
        kap[ss > max(road.s_visible, 8.0)] = 0.0
    for _pass in range(C.P2_PASSES):
        lo, hi, end, blocked, new_sides = _corridor(obstacles, ss, limit, k, d_now, sides, slope, limits)
        if C.P2_SPLIT:
            # 비스듬하면 앞뒤 바퀴(±1.6m)가 더 바깥으로 나간다
            edge = limit - C.P2_WHEEL_X * np.minimum(slope, 0.5) - C.P2_CURVE_EDGE * (np.abs(kap) > C.P2_KAPPA_BENT)
            edge = np.maximum(edge, 0.3)
            lo, hi = np.maximum(lo, -edge), np.minimum(hi, edge)
            bad = np.flatnonzero(lo[:end] > hi[:end])
            if len(bad):
                end = max(int(bad[0]), 2)
        if C.P2_RAMP > 0:
            # 내 차 바로 앞에서 지금 위치를 벗어난 경계는 '즉시 옆으로 뛰라'는 요구가 된다(seed 7000035: 곡선 속도
            # 40km/h 아래). 따라갈 수 있는 만큼(r = P2_RAMP·s²)만 경계를 지금 위치에서 벌린다. 비상 정지 검사는 그대로다
            reach = C.P2_RAMP * ss ** 2
            lo = np.minimum(lo, d_now + reach)
            hi = np.maximum(hi, d_now - reach)
        prev = None
        if C.P2_STITCH > 0 and getattr(world, "_p2_prev", None) is not None:
            # 지난 프레임 경로를 지금 위치 기준으로 옮겨 기준으로 삼는다(Apollo trajectory stitching).
            # 매 프레임 새로 풀면서 생기는 출렁임 → 순간 급한 휨 → 감속을 줄인다. 통로는 그대로 지킨다
            ps, pss, pd, pend = world._p2_prev
            shift = world.s - ps
            q = ss + shift
            ok = (q >= C.P2_STITCH_SKIP) & (q <= pss[max(pend - 1, 0)])
            if ok.any() and 0.0 <= shift < 10.0:
                prev = (np.where(ok, C.P2_STITCH, 0.0), np.interp(q, pss, pd))
        d = _solve(ss, lo, hi, end, d_now, road.heading, kap * C.P2_RACE if C.P2_RACE > 0 else None,
                   kap_full=kap if C.P2_MINT else None, prev=prev)
        # 경로가 기울어 있으면 차체 앞 모서리가 그만큼 옆으로 나간다: 다음 회에 통로를 좁힌다
        slope = np.abs(np.gradient(d, h))
    world._p2_sides = new_sides
    world._p2_prev = (world.s, ss, d, end)
    result = PathPlan(ss, d, limits, blocked)
    result.lo, result.hi = lo, hi
    result.kap = kap
    result.track_boxes = {o[0]: (o[3], o[4]) for o in obstacles if o[0] is not None and o[0] != "blind"}
    m = end
    road_v = C.V_MAX
    d2op = _ops(m, h)[1]
    look = min(max(C.LOOK_K * v, C.LOOK_MIN), C.LOOK_MAX)
    win = max(int(round(look / h)), 1) if C.P2_V_AVG else 1

    def smooth(x):
        # 제어기가 따라가는 구간(주시 거리) 평균 곡률: 경로 한 점의 순간 곡률로 속도를 정하지 않는다
        if win <= 1 or len(x) < 2:
            return x
        w = min(win, len(x))                # 'same'은 창이 더 길면 길이가 바뀐다(예외 → 조향 0으로 잔디)
        return np.convolve(x, np.ones(w) / w, mode="same")


    # 속도: 도로 곡률 + 경로 곡률(d''). 제동 거리 안만
    a_curve = C.P2_A_CURVE or C.A_LAT_CURVE
    if C.P2_A_CURVE_FREE > 0 and not any(o[0] != "blind" and o[1] < C.P2_FREE_RANGE for o in obstacles):
        # 앞에 아는 차량이 없다: 곡선을 더 빨리(차량 충돌은 곡선 상한을 올릴수록 늘었다, 도로 이탈은 적었다)
        a_curve = C.P2_A_CURVE_FREE
    if C.P2_RACE > 0:
        # 곡선 속도도 실제 경로 곡률로(도로가 굽은 곳만, 차로 변경 휨은 아래 path 규칙)
        kp = np.abs(smooth(kap[1:m - 1] + (d2op @ d[:m] if m > 2 else 0.0)))
        if C.P2_CURVE_ROAD_ONLY:
            # 경로 d''는 추정 흔들림으로 프레임마다 출렁여 순간 감속을 만든다(seed 7000060 32.3초 93→48km/h).
            # 레이싱 라인은 실제 곡률을 줄이므로 도로 곡률만으로 정한다
            kp = np.abs(smooth(kap[1:m - 1] + (1.0 - C.P2_CURVE_ROAD_ONLY) * (d2op @ d[:m] if m > 2 else 0.0)))
        sk = ss[1:m - 1]
        bent = (np.abs(kap[1:m - 1]) > C.P2_KAPPA_BENT) & (sk >= C.P2_V_SKIP)
        if bent.any():
            v2 = a_curve / np.maximum(kp[bent], 1e-4) + 2 * C.CURVE_DECEL * np.maximum(sk[bent] - C.CURVE_LEAD, 0.0)
            limits["curve"] = float(math.sqrt(v2.min()))
            kr = np.abs(kap[1:m - 1])[bent]       # 도로 곡률만으로의 상한(경로 휨 몫을 뺀 것): 이건 미루지 않는다
            road_v = float(math.sqrt((a_curve / np.maximum(kr, 1e-4)
                                      + 2 * C.CURVE_DECEL * np.maximum(sk[bent] - C.CURVE_LEAD, 0.0)).min()))
        else:
            limits["curve"] = C.V_MAX
    elif C.CURVE_PROFILE:
        use = (road.kappa_s >= 0.0) & (road.kappa_s <= max(road.s_visible, 8.0))
        if use.any():
            v2 = (C.A_LAT_CURVE / np.maximum(road.kappa[use], 1e-4)
                  + 2 * C.CURVE_DECEL * np.maximum(road.kappa_s[use] - C.CURVE_LEAD, 0.0))
            limits["curve"] = float(math.sqrt(v2.min()))
    else:
        kappa = road.curvature_max(0.0, max(road.s_visible, 8.0))
        limits["curve"] = math.sqrt(C.A_LAT_CURVE / max(kappa, 1e-4))
    if m > 4:
        dd = np.abs(smooth(d2op @ d[:m]))
        if C.P2_RACE > 0:
            dd = np.where(np.abs(kap[1:m - 1]) > C.P2_KAPPA_BENT, 0.0, dd)
        sk = ss[1:m - 1]
        dd = np.where(sk < C.P2_V_SKIP, 0.0, dd)
        v2 = C.P2_A_PATH / np.maximum(dd, 1e-4) + 2 * C.P2_PATH_DECEL * np.maximum(sk - C.P2_PATH_LEAD, 0.0)
        limits["path"] = float(math.sqrt(v2.min()))
    if C.P2_DEBOUNCE > 1:
        # 곡선·경로 감속은 N프레임 넘게 이어질 때만: 한두 프레임 튐도 제동이 세서(약 70m/s²) 그대로 감속이 된다
        # (seed 7000014 21.28초: 한 프레임 20km/h 명령에 83→57km/h). 지난 N프레임 중 가장 높은 값을 쓴다
        hist = getattr(world, "_p2_lim_hist", None)
        if hist is None:
            hist = world._p2_lim_hist = {}
        for key in ("curve", "path"):
            h = hist.setdefault(key, [])
            h.append(limits.get(key, C.V_MAX))
            del h[:-C.P2_DEBOUNCE]
            if key in limits:
                limits[key] = max(h)
                if key == "curve" and C.P2_DEBOUNCE_ROAD:
                    limits[key] = min(limits[key], road_v)     # 도로 자체 곡률 감속은 즉시
    if not road.valid:
        limits["no_road"] = C.V_NO_ROAD
    return finish(result, scene, world, d_now, limits)


def _corridor(obstacles, ss, limit, k, d_now, sides, slope, limits):
    h = ss[1] - ss[0]
    n = len(ss)
    lo = np.full(n, -limit)
    hi = np.full(n, limit)
    blocked = False
    new_sides = {}
    deferred = []
    end = n
    for tid, rear, front, d_lo, d_hi, moto in obstacles:
        s0 = (rear - C.FRONT_X - C.P2_LONG) / (1 - k)
        s1 = (front - C.REAR_X + C.P2_LONG) / (1 - k)
        if s1 <= 0 or s0 >= ss[end - 1]:
            continue
        i0, i1 = max(int(math.floor(s0 / h)), 0), min(int(math.ceil(s1 / h)) + 1, n)
        tilt = min(C.FRONT_X * float(slope[i0:i1].max()), C.P2_SLOPE_CAP) if i1 > i0 else 0.0
        # 여유는 원하는 값(기울기·오토바이 포함)부터 최소값까지 줄여 가며 지나갈 쪽이 생기는지 본다
        extra = C.P2_MOTO_STEADY if moto == 2 else (C.P2_CLEAR_MOTO if moto else 0.0)
        for clear in (C.P2_CLEAR + extra + tilt,
                      C.P2_CLEAR + extra,
                      C.P2_CLEAR_MIN):
            left_hi = d_lo - C.P2_EGO_HALF - clear            # 왼쪽으로 지날 때 내 d 상한
            right_lo = d_hi + C.P2_EGO_HALF + clear           # 오른쪽으로 지날 때 하한
            ok_left, ok_right = left_hi >= -limit, right_lo <= limit
            if ok_left or ok_right:
                break
        if tid == "blind":
            if not (ok_left or ok_right):
                continue
            side = -1 if ok_left and (not ok_right or (d_lo + d_hi) > 0) else 1
            if s0 <= 0:
                # 이미 사각 옆이다: 지금보다 안쪽으로만 안 간다
                left_hi, right_lo = max(left_hi, d_now), min(right_lo, d_now)
            deferred.append((i0, i1, side, left_hi, right_lo))
            continue
        if s0 <= 0:
            # 이미 옆: 지금 있는 쪽. 그쪽 경계를 크게 넘었으면 추정이 틀린 것이다(가로지르지 않는다)
            side = -1 if d_now < (d_lo + d_hi) / 2 else 1
            need = d_now - left_hi if side < 0 else right_lo - d_now
            if C.P2_ALONG_HOLD and need > 0:
                # 이미 옆에 있는 차: 지금 위치에서 더 벌어지라고 요구하지 않는다(즉시 점프 → 곡선 속도 급감, seed 7000035).
                # 그 차 쪽으로 다가가지만 않으면 된다. 정말 붙었으면 비상 정지 검사가 막는다
                left_hi, right_lo = max(left_hi, d_now), min(right_lo, d_now)
            elif need > C.CROSS_MAX:
                if not C.P2_HOLD_SIDE:
                    continue
                # 이미 옆인데 경계 안쪽에 있다: 무시하지 않고(seed 7000024 충돌) 지금 위치보다 그 차 쪽으로는 가지 않는다
                left_hi, right_lo = max(left_hi, d_now), min(right_lo, d_now)
        elif ok_left and ok_right:
            room_l, room_r = left_hi + limit, limit - right_lo
            side = -1 if room_l >= room_r else 1
            prev = sides.get(tid)
            if prev is not None and abs(room_l - room_r) < C.P2_SIDE_HYST:
                side = prev
        elif ok_left:
            side = -1
        elif ok_right:
            side = 1
        else:
            blocked = True
            stop = rear - C.FRONT_X
            limits["blocked"] = math.sqrt(2 * C.A_BRAKE * max(0.0, stop - C.EMERGENCY_GAP)) if stop > C.EMERGENCY_GAP \
                else C.OBJ_SPEED
            end = min(end, max(int(max(s0, 0.0) / h), 2))
            continue
        if tid is not None:
            new_sides[tid] = side
        if side < 0:
            hi[i0:i1] = np.minimum(hi[i0:i1], left_hi)
        else:
            lo[i0:i1] = np.maximum(lo[i0:i1], right_lo)
    for i0, i1, side, left_hi, right_lo in deferred:
        # 사각은 실제 차량을 피할 자리를 빼앗지 않을 때만 쓴다(바깥 차로의 차 뒤에 갇혀 서지 않게)
        if side < 0:
            cand = np.minimum(hi[i0:i1], left_hi)
            if np.all(cand >= lo[i0:i1]):
                hi[i0:i1] = cand
        else:
            cand = np.maximum(lo[i0:i1], right_lo)
            if np.all(cand <= hi[i0:i1]):
                lo[i0:i1] = cand
    bad = np.flatnonzero(lo > hi)                         # 통로가 끊기면 그 앞까지만 계획한다
    if len(bad):
        end = min(end, max(int(bad[0]), 2))
    return lo, hi, end, blocked, new_sides


def _solve(ss, lo, hi, end, d_now, heading, kap=None, kap_full=None, prev=None):
    if kap_full is None or end <= 4:
        return _solve1(ss, lo, hi, end, d_now, heading, kap, prev=prev)
    # 최소 시간 근사(P2_MINT): 감속이 안 걸리는 곡률(κ* = a/V_MAX²)까지는 거의 공짜, 넘는 곡률에 큰 벌점.
    # 반복 재가중 최소제곱: 넘은 곳의 d'' 무게를 키워 다시 푼다
    h = ss[1] - ss[0]
    m = end
    kstar = (C.P2_A_CURVE or C.A_LAT_CURVE) / C.V_MAX ** 2
    rw = np.full(m - 2, C.P2_MINT_FREE)
    d = None
    for _ in range(C.P2_MINT_ITERS):
        d = _solve1(ss, lo, hi, end, d_now, heading, kap, row_w=rw, prev=prev)
        _, d2 = _ops(m, h)
        kt = np.abs(kap_full[1:m - 1] + d2 @ d[:m])
        over = np.maximum(kt / kstar - 1.0, 0.0)
        rw = C.P2_MINT_FREE + C.P2_MINT_W * over ** 2
    return d


def _solve1(ss, lo, hi, end, d_now, heading, kap=None, row_w=None, prev=None):
    """통로 [lo, hi] 안에서 1·2·3차 차분 최소. 경계는 넘은 점만 큰 무게로 경계에 묶어 다시 푼다."""
    h = ss[1] - ss[0]
    n, m = len(ss), end
    lo_u, hi_u = lo[:m], hi[:m]
    base, d2 = _ops(m, h)
    wref = np.full(m, C.P2_WREF)
    rw = np.ones(m - 2) if row_w is None else row_w
    if row_w is not None:     # d'' 항을 행마다 다른 무게로
        base = base - C.P2_W2 * d2.T @ d2 + C.P2_W2 * d2.T @ (rw[:, None] * d2)
    rhs0 = wref * C.D_PREF
    if prev is not None:
        pw, pt = prev[0][:m], prev[1][:m]
        wref = wref + pw
        rhs0 = rhs0 + pw * pt
    matrix0 = base + np.diag(wref)
    if kap is not None and m > 2:
        rhs0 = rhs0 - C.P2_W2 * d2.T @ (rw * kap[1:m - 1])     # 최소화 대상: (도로 곡률 + d'')²
    anchor_w = np.zeros(m)
    anchor_t = np.zeros(m)
    anchor_w[0], anchor_t[0] = 1e6, d_now
    if m > 1:
        anchor_w[1], anchor_t[1] = C.P2_WHEAD, d_now + h * math.tan(heading)
    act_hi = np.zeros(m, bool)
    act_lo = np.zeros(m, bool)
    d = np.full(m, d_now)
    for _ in range(C.P2_ITERS):
        act = act_hi | act_lo
        w = anchor_w + np.where(act, C.P2_WBOUND, 0.0)
        t = np.where(anchor_w > 0, anchor_t, np.where(act_hi, hi_u, np.where(act_lo, lo_u, 0.0)))
        d = np.linalg.solve(matrix0 + np.diag(w), rhs0 + w * t)
        new_hi = (d > hi_u + 0.01) & ~act_hi
        new_lo = (d < lo_u - 0.01) & ~act_lo
        if not (new_hi.any() or new_lo.any()):
            break
        act_hi |= new_hi
        act_lo |= new_lo
    if m < n:
        d = np.concatenate([d, np.full(n - m, d[-1])])
    return d
