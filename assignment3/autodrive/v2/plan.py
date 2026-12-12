"""④' 계획 v2 (설계 4절): 통로 → 지날 쪽 조합 → 경로 d(s) → 실행 가능한 가장 빠른 속도.

입력(모두 도로 좌표, 오른쪽 +)
- ego: EgoState(s, d, psi, v, kappa, width, t)
- road: RoadModel(perception/scene.py). 보이는 거리(s_visible)와 곡률만 쓴다
- tracks: predict(t 배열) → (s_rear, s_front, d_lo, d_hi) 배열을 주는 차량 목록(state.Track, 정답 실험대의 GTTrack)
- signal: SignalState(red, stop_s, t_trigger)

방법
1. 내 차의 시간별 위치 ego_s(t)(속도 후보마다 등속, 신호 정지 중에는 서고 출발하는 모양)와 차량 예측을 겹쳐
   차량마다 "옆에 있는 구간" [S_a, S_b](내 차체 중심 s)과 그동안 차량이 차지할 횡범위를 구한다.
2. 그 횡범위에 내 반폭 + 여유를 더한 막는 범위의 왼쪽·오른쪽이 통로다(도로 범위 안).
3. 차량마다 왼쪽/오른쪽 조합을 모두 보고, 조합마다 경로를 만든다. 옆 구간 안에서는 통로 안, 사이는 코사인 전이.
   전이 길이는 옆 이동량 h에 맞춘 L_min = K·√h 이상(속도와 무관, facts 5.6). 자리가 없으면 그 조합은 버린다.
4. 속도 후보를 빠른 것부터 보고 실행 가능한 조합이 있는 첫 속도를 고른다. 모두 안 되면 막는 차량 뒤를 따라간다.
"""
import itertools
import math
from dataclasses import dataclass, field
from typing import List

import numpy as np

from . import config as C

S_GRID = np.arange(C.HORIZON + 1, dtype=float)
T_GRID = np.arange(0.0, C.PREDICT_T + 1e-9, C.PREDICT_DT)


@dataclass
class Box:
    tid: int
    s_a: float          # 옆에 있는 구간(내 차체 중심 s, 지금 0)
    s_b: float
    lo: float           # 내 차체 중심이 들어가면 안 되는 횡범위(차량 범위 + 반폭 + 여유)
    hi: float
    d_lo: float         # 차량이 차지할 횡범위
    d_hi: float
    moto: bool
    t_a: float


@dataclass
class Plan:
    path_d: np.ndarray                  # S_GRID(0~HORIZON m, 1m 간격)에서의 목표 d
    speed: float                        # m/s
    reason: str
    sides: dict = field(default_factory=dict)
    knots: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    limits: dict = field(default_factory=dict)

    def offset(self, s):
        return float(np.interp(s, S_GRID, self.path_d))

    def offsets(self, s):
        return np.interp(s, S_GRID, self.path_d)


def k_of(v):
    """전이 길이 계수 K(v): 정지 근처 L_MIN_K_LOW에서 100km/h L_MIN_K까지 속도에 비례."""
    return C.L_MIN_K_LOW + (C.L_MIN_K - C.L_MIN_K_LOW) * min(max(v / C.V_MAX, 0.0), 1.0)


def l_min(h, v):
    """옆 이동 h를 코사인으로 옮기는 데 필요한 전이 길이 K(v)·√h. PATH_SLOPE_MAX > 0이면 기울기 상한도
    (코사인 전이 최대 기울기 (π/2)·h/L ≤ PATH_SLOPE_MAX): 크게 비스듬하면 인식이 도로 방향을 놓친다."""
    length = k_of(v) * math.sqrt(abs(h))
    if C.PATH_SLOPE_MAX > 0:
        length = max(length, 1.5708 * abs(h) / C.PATH_SLOPE_MAX)
    return length


_L_SCAN = np.arange(1.0, 80.0, 0.5)


def hermite_min_len(h, p, v):
    """지금 기울기 p(= tanψ)에서 출발해 h만큼 옮기고 기울기 0으로 끝나는 3차 Hermite의 최소 길이.
    곡률(d'') 상한은 같은 속도의 코사인 전이와 같게 π²/(2K²)로 둔다."""
    d2 = math.pi ** 2 / (2 * k_of(v) ** 2)
    L = _L_SCAN
    worst = np.maximum(np.abs(6 * h - 4 * L * p), np.abs(2 * L * p - 6 * h))
    ok = np.flatnonzero(worst <= d2 * L * L)
    return float(L[ok[0]]) if len(ok) else math.inf


def path_from(knots, d0):
    """knots: (s0, s1, a, b, p) 목록. p가 None이면 코사인, 아니면 시작 기울기 p의 3차 Hermite."""
    d = np.full(len(S_GRID), float(d0))
    for s0, s1, a, b, p in knots:
        length = max(s1 - s0, 1e-6)
        tau = np.clip((S_GRID - s0) / length, 0.0, 1.0)
        if p is None:
            seg = a + (b - a) * (1 - np.cos(math.pi * tau)) / 2
        else:
            t2, t3 = tau * tau, tau * tau * tau
            seg = (2 * t3 - 3 * t2 + 1) * a + (t3 - 2 * t2 + tau) * length * p + (3 * t2 - 2 * t3) * b
        d = np.where(S_GRID >= s0, seg, d)
    return d


def signed_kappa_grid(road, base=C.KAPPA_BASE):
    """RoadModel 중심선의 부호 있는 곡률(오른쪽 +)을 S_GRID에서. env 도로는 약 4m마다 0.3rad씩 꺾이는
    꺾은선이라 마디별 차분은 쓸 수 없다: base m 간격 방향각 차이를 다섯 위치에서 평균(삼각 창, 폭 2·base)."""
    tan = road.tan
    if len(tan) < 2:
        return np.zeros(len(S_GRID))
    theta = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
    mid = (road.s[:-1] + road.s[1:]) / 2
    h = base / 2
    k = np.zeros(len(S_GRID))
    for o in np.linspace(-h, h, 5):
        k += np.interp(S_GRID + o + h, mid, theta) - np.interp(S_GRID + o - h, mid, theta)
    return k / (5 * base)


def kappa_box_grid(road, base):
    """제어 피드포워드용 곡률: base m 방향각 차이(가운데 창). 계획용 삼각 창(폭 12m)은 짧은 곡선을 앞뒤로 번지게 해
    일찍 꺾게 만든다."""
    tan = road.tan
    if len(tan) < 2:
        return np.zeros(len(S_GRID))
    theta = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
    mid = (road.s[:-1] + road.s[1:]) / 2
    h = base / 2
    return (np.interp(S_GRID + h, mid, theta) - np.interp(S_GRID - h, mid, theta)) / base


def time_to_cover(dist, v0):
    """정지선까지 dist m를 최대 가속(ACCEL, 상한 V_MAX)으로 가는 시간 + 명령 지연."""
    dist = max(dist, 0.0)
    v0 = min(max(v0, 0.0), C.V_MAX)
    t1 = (C.V_MAX - v0) / C.ACCEL
    d1 = v0 * t1 + 0.5 * C.ACCEL * t1 * t1
    if dist <= d1:
        t = (-v0 + math.sqrt(v0 * v0 + 2 * C.ACCEL * dist)) / C.ACCEL
    else:
        t = t1 + (dist - d1) / C.V_MAX
    return t + C.CMD_DELAY


class Planner:
    def __init__(self):
        self.sides = {}            # 차량 id → -1(내가 왼쪽으로 지남) / +1(오른쪽)
        self.stopped_time = 0.0
        self.last = None
        self.last_s = None
        self.zones = []
        self.kgrid = np.zeros(len(S_GRID))
        self.kgrid_ff = self.kgrid
        self.hold = C.HOLD         # 이번 신호에서 설 자리(정지선 앞 거리). 가까운 자리로 바꾸면 그 신호 동안 유지
        self.spot_d = None         # 이번 신호에서 고른 정지 횡위치
        self.rest_sign = None      # REST_MODE: 마지막에 지난 차량의 차로(-1 왼쪽, +1 오른쪽)

    def ego_bulge(self, s_a, s_b, v=0.0):
        """곡선에서 곧은 내 차체 앞끝이 바깥쪽으로 나가는 양(현과 호의 차). 반환 (왼쪽, 오른쪽) 더할 양.
        오른쪽 굽음(κ>0)이면 끝이 왼쪽(-d)으로 나간다.
        v>0이면 곡률이 갑자기 바뀌는 곳의 추종 오차도 더한다: 조향 속도 한계로 곡선 들머리에서 바깥으로,
        날머리에서 안쪽으로 밀린다. 오차 ≈ TRANS_K·Δκ·v² (구간 앞 TRANS_PRE m부터 본다)."""
        i0, i1 = int(max(math.floor(s_a), 0)), int(min(math.ceil(s_b), C.HORIZON))
        if i1 < i0:
            return 0.0, 0.0
        k = self.kgrid[i0:i1 + 1]
        half = C.FRONT_X ** 2 / 2
        left, right = max(float(k.max()), 0.0) * half, max(-float(k.min()), 0.0) * half
        if C.TRANS_K > 0 and v > C.TRANS_MIN_V:
            kw = self.kgrid[int(max(math.floor(s_a - C.TRANS_PRE), 0)):i1 + 1]
            if len(kw) > 1:
                e = C.TRANS_K * v * v
                left += float((kw - np.minimum.accumulate(kw)).max()) * e
                right += float((np.maximum.accumulate(kw) - kw).max()) * e
        return left, right

    # ---------- 1. 옆 구간과 막는 범위 ----------
    @staticmethod
    def predictions(tracks, ego, t):
        """차량마다 시간 격자에서의 예측(내 s 기준 상대 뒷면·앞면, 횡범위)."""
        out = []
        times = t + T_GRID
        for tr in tracks:
            sr, sf, lo, hi = tr.predict(times)
            out.append((tr, np.asarray(sr) - ego.s, np.asarray(sf) - ego.s, np.asarray(lo), np.asarray(hi)))
        return out

    def boxes_const(self, preds, v, ego, t, margin_car, margin_moto):
        """등속 v일 때의 옆 구간. 차량 진행 속도 u(6km/h)로 겹침 시간 창 [t_a, t_b]를 풀고,
        그 창 앞뒤에서 예측을 다시 표본해 창과 횡범위를 맞춘다(오토바이의 앞뒤 출렁임·차로 변경)."""
        out = []
        front, rear = C.FRONT_X + C.MARGIN_LONG, C.REAR_X - C.MARGIN_LONG
        w = v - C.OBJ_SPEED
        for tr, rr, rf, lo, hi in preds:
            r0, f0 = float(rr[0]), float(rf[0])
            if w > 0.05:
                t_a, t_b = (r0 - front) / w, (f0 - rear) / w
            elif w < -0.05:
                t_a, t_b = (rear - f0) / -w, (front - r0) / -w
            elif r0 < front and f0 > rear:
                t_a, t_b = 0.0, math.inf
            else:
                continue
            if t_b < 0.0 or v * max(t_a, 0.0) > C.HORIZON + 5.0 or t_a > 20.0:
                continue
            t_a = max(t_a, 0.0)
            t_end = min(t_b, t_a + 4.0)
            times = np.linspace(max(t_a - 0.8, 0.0), t_end + 0.8, 15)
            sr, sf, plo, phi = tr.predict(t + times)
            ego_s = v * times
            over = (np.asarray(sr) - ego.s < ego_s + front) & (np.asarray(sf) - ego.s > ego_s + rear)
            if over.any():
                idx = np.flatnonzero(over)
                d_lo, d_hi = float(np.asarray(plo)[idx].min()), float(np.asarray(phi)[idx].max())
                t_a = min(t_a, float(times[idx[0]]))
                if idx[-1] < len(times) - 1:
                    t_b = max(min(t_b, float(times[idx[-1] + 1])), float(times[idx[-1]]))
            else:
                d_lo, d_hi = float(np.min(plo)), float(np.max(phi))
            s_a = v * t_a
            s_b = v * t_b if math.isfinite(t_b) else math.inf
            if s_b > C.HORIZON + 10.0:
                s_b = C.HORIZON + 10.0
            if s_a > C.HORIZON:
                continue
            moto = tr.kind == "moto"
            reach = C.HALF_WIDTH + (margin_moto if moto else margin_car) + C.MARGIN_STEER
            bulge_l, bulge_r = self.ego_bulge(s_a, s_b, v)
            out.append(Box(tr.id, s_a, s_b, d_lo - reach - bulge_r, d_hi + reach + bulge_l, d_lo, d_hi, moto, t_a))
        return sorted(out, key=lambda b: b.s_a)

    def boxes(self, preds, ego_s, margin_car, margin_moto):
        """ego_s: T_GRID 시각의 내 차체 중심 s(지금 0). 앞뒤 여유를 둔 겹침 시간 창의 처음~끝이 옆 구간이다."""
        out = []
        horizon_end = ego_s[-1]
        for tr, rr, rf, lo, hi in preds:
            over = (rr < ego_s + C.FRONT_X + C.MARGIN_LONG) & (rf > ego_s + C.REAR_X - C.MARGIN_LONG)
            if not over.any():
                continue
            idx = np.flatnonzero(over)
            i0, i1 = int(idx[0]), int(idx[-1])
            s_a, s_b = float(ego_s[i0]), float(ego_s[i1])
            if s_a > C.HORIZON:
                continue
            if i1 == len(T_GRID) - 1:              # 예측 시간 끝까지 옆이다: 계속 막는다고 본다
                s_b = max(s_b, horizon_end, C.HORIZON + 10.0)
            d_lo, d_hi = float(lo[i0:i1 + 1].min()), float(hi[i0:i1 + 1].max())
            moto = tr.kind == "moto"
            reach = C.HALF_WIDTH + (margin_moto if moto else margin_car) + C.MARGIN_STEER
            bulge_l, bulge_r = self.ego_bulge(s_a, s_b)
            out.append(Box(tr.id, s_a, s_b, d_lo - reach - bulge_r, d_hi + reach + bulge_l, d_lo, d_hi, moto, float(T_GRID[i0])))
        return sorted(out, key=lambda b: b.s_a)

    # ---------- 2~3. 조합과 경로 ----------
    @staticmethod
    def first_transition(knots, end, a, b, slope, v):
        """지금(s=0)에서 시작하는 첫 전이. 끝점을 공간에 고정한다(옆 구간 시작 앞 FIRST_BUFFER):
        매 프레임 지금 위치에서 다시 짜도 끝점이 밀리지 않는다. 이미 전이 구간 안이면 지금 기울기를 잇는 Hermite."""
        h = b - a
        length = max(l_min(h, v) * C.L_PREF_FACTOR, 1.0)
        if C.FIRST_EARLY:
            length = max(length, min(end, C.L_MAX))
        start = end - length
        if start > 0.5 and abs(slope) < 0.05:
            if abs(h) > 0.03:
                knots.append((start, end, a, b, None))
            return
        span = min(max(end, hermite_min_len(h, slope, v), 2.0), C.L_MAX)
        knots.append((0.0, span, a, b, slope))

    @staticmethod
    def between(knots, start, window, a, b, v):
        """앞 구간 끝 start에서 window 안에 a → b(코사인, 일찍). 자리가 모자라면 False."""
        h = b - a
        if abs(h) <= 0.03:
            return True
        need = l_min(h, v)
        if need > window + 1e-6:
            return False
        knots.append((start, start + max(min(need * C.L_PREF_FACTOR, window, C.L_MAX), need), a, b, None))
        return True

    def solve(self, boxes, combo, d_now, lim, v, slope=0.0, rest=None):
        """조합 하나의 경로. 반환 (비용, 전이 목록) 또는 실행 불가면 None.
        제약 = 차량 옆 구간(고른 쪽 통로) + 도로 곡률 구간(self.zones). 곡률 구간은 겹치는 차량 구간의 통로만 좁히고
        (구간 길이는 늘리지 않는다), 따로는 지금 목표가 그 범위를 벗어날 때만 옮길 구간이 된다.
        실행 가능 = 만든 경로가 구간마다 통로 안이고, 구간 사이 전이가 L_min 이상."""
        cons = []
        for b, side in zip(boxes, combo):
            c_lo, c_hi = (-lim, b.lo) if side < 0 else (b.hi, lim)
            cons.append((b.s_a, b.s_b, c_lo, c_hi, b, side))
        cons.sort(key=lambda c: c[0])
        groups = []                                    # [s_a, s_b, c_lo, c_hi, [(box, side)]]; 빈 목록 = 곡률 구간
        for s_a, s_b, c_lo, c_hi, b, side in cons:
            if groups and s_a <= groups[-1][1]:        # 구간이 겹친다: 통로의 교집합
                g = groups[-1]
                g[1], g[2], g[3] = max(g[1], s_b), max(g[2], c_lo), min(g[3], c_hi)
                g[4].append((b, side))
            else:
                groups.append([s_a, s_b, c_lo, c_hi, [(b, side)]])
        zone_groups = []
        for z_a, z_b, z_lo, z_hi in self.zones:
            lo, hi = max(z_lo, -lim), min(z_hi, lim)
            if z_a <= 0.0:                             # 이미 곡선 안: 지금 자리는 받아들인다(못 지킨 것을 실행 불가로 보지 않는다)
                lo, hi = min(lo, d_now), max(hi, d_now)
            hit = False
            for g in groups:
                if z_a < g[1] and z_b > g[0]:
                    g[2], g[3] = max(g[2], lo), min(g[3], hi)
                    hit = True
            if not hit:
                zone_groups.append([z_a, z_b, lo, hi, []])
        groups = sorted(groups + zone_groups, key=lambda g: g[0])
        knots, prev_d, prev_end, cost = [], d_now, None, 0.0
        targets = []
        for s_a, s_b, c_lo, c_hi, members in groups:
            if c_lo > c_hi:
                self.why = ("empty", s_a, c_lo, c_hi)
                return None
            if not members:                            # 곡률 구간: 지금 목표가 범위 안이면 검사만
                targets.append((s_a, s_b, c_lo, c_hi, False))
                if c_lo - C.ALONG_TOL <= prev_d <= c_hi + C.ALONG_TOL:
                    continue
                if prev_end is not None and s_a < prev_end:
                    if C.ZONE_SOFT:                    # 앞 통로와 겹쳐 옮길 수 없다: 벌점만(검사에서 다시 잰다)
                        continue
                    self.why = ("zone_overlap", s_a, prev_d, c_lo, c_hi)
                    return None
                pref = min(max(prev_d, c_lo), c_hi)
            else:
                m = min(C.PREF_MARGIN, (c_hi - c_lo) / 2)
                pref = min(max(prev_d, c_lo + m), c_hi - m)
                pref += C.CENTER_PULL * ((c_lo + c_hi) / 2 - pref)   # 여유가 남으면 통로 가운데 쪽으로(설계 4.2)
                msides = {side for _, side in members}
                if C.PASS_EDGE and len(msides) == 1:   # 해결안 2: 차량에서 멀리(바깥 끝 쪽), 필요한 만큼만
                    pref = max(c_lo, c_hi - C.PASS_CLEAR) if -1 in msides else min(c_hi, c_lo + C.PASS_CLEAR)
            want = None
            if s_a <= 0.0:                             # 이미 옆이다: 지금 자리가 통로 안이어야 한다
                if members and not (c_lo - C.ALONG_TOL <= d_now <= c_hi + C.ALONG_TOL):
                    # 여유 안쪽이지만 차체끼리는 안 겹친다: 지금 자리까지 통로를 넓혀 받아들이고 바깥으로 비킨다
                    hard_lo = max([b.d_hi + C.HALF_WIDTH for b, side in members if side > 0], default=-lim - 1.0)
                    hard_hi = min([b.d_lo - C.HALF_WIDTH for b, side in members if side < 0], default=lim + 1.0)
                    if hard_lo < d_now < hard_hi:
                        want = (c_lo, c_hi)
                        c_lo, c_hi = min(c_lo, d_now), max(c_hi, d_now)
                if d_now < c_lo - C.ALONG_TOL or d_now > c_hi + C.ALONG_TOL:
                    self.why = ("along", s_a, c_lo, c_hi)
                    return None
                target = min(max(d_now, c_lo), c_hi)
                if want is not None and want[0] <= want[1]:
                    target = min(max(d_now, want[0]), want[1])
                self.first_transition(knots, 0.0, d_now, target, slope, v)
            elif prev_end is None:                     # 첫 전이(지금부터)
                target = pref
                self.first_transition(knots, max(s_a - C.FIRST_BUFFER, 0.0), d_now, target, slope, v)
            else:
                target = pref
                window = s_a - prev_end
                if not self.between(knots, prev_end, window, prev_d, target, v):
                    target = min(max(prev_d, c_lo), c_hi)          # 여유 없이 통로 경계까지만
                    if not self.between(knots, prev_end, window, prev_d, target, v):
                        self.why = ("between", s_a, prev_d, target, window)
                        return None
            cost += abs(target - prev_d)
            for b, side in members:                    # 차량 쪽 여유가 적으면 벌점
                slack = (b.lo - target) if side < 0 else (target - b.hi)
                cost += C.W_SLACK * max(0.0, C.GOOD_SLACK - slack)
            if members:
                targets.append((s_a, s_b, c_lo, c_hi, True))
            prev_d, prev_end = target, max(s_b, 0.0)
        rest = min(max(C.D_REST if rest is None else rest, -lim), lim)
        after = [g for g in zone_groups if g[1] > (prev_end or 0.0)]   # 쉬는 자리도 뒤 곡률 구간 범위 안으로
        if after:
            r_lo, r_hi = max(g[2] for g in after), min(g[3] for g in after)
            if r_lo <= r_hi:
                rest = min(max(rest, r_lo), r_hi)
        if prev_end is None:                          # 제약이 없다: 지금 기울기에서 쉬는 자리로(매 프레임 다시, 천천히 다가간다)
            if abs(rest - d_now) > 0.03 or abs(slope) > 0.01:
                span = min(max(l_min(rest - d_now, v) * C.L_PREF_FACTOR, 10.0, hermite_min_len(rest - d_now, slope, v)), C.L_MAX)
                knots.append((0.0, span, d_now, rest, slope))
        elif prev_end < C.HORIZON and abs(rest - prev_d) > 0.03:
            knots.append((prev_end, prev_end + max(l_min(rest - prev_d, v) * C.L_PREF_FACTOR, 10.0), prev_d, rest, None))
        if targets:                                    # 실행 가능 검사: 경로가 구간마다 통로 안
            path = path_from(knots, d_now)
            for s_a, s_b, c_lo, c_hi, hard in targets:
                i0, i1 = int(max(math.ceil(s_a), 0)), int(min(math.floor(s_b), C.HORIZON))
                if i1 < i0:
                    continue
                seg = path[i0:i1 + 1]
                excess = max(c_lo - C.ALONG_TOL - float(seg.min()), float(seg.max()) - c_hi - C.ALONG_TOL, 0.0)
                if excess > 0.0:
                    if not hard and C.ZONE_SOFT:      # 곡률 구간(인식 곡률은 잡음이 크다): 실행 불가 대신 벌점
                        cost += C.W_ZONE * excess
                        continue
                    self.why = ("outside", s_a, s_b, c_lo, c_hi, round(float(seg.min()), 2), round(float(seg.max()), 2))
                    return None
        return cost, knots

    def road_zones(self, road, lim):
        """도로 곡률 구간: 급커브는 바깥쪽에만(경로 곡률 κ/(1 − κd) ≤ KAPPA_LIM, 최소 회전 반경 8.1m에 여유),
        곡선 바깥 도로 끝은 곡률에 비례해 더 안쪽까지만(곡선에서 추종 오차가 커진다). 반환 (s_a, s_b, lo, hi) 목록."""
        k = self.kgrid
        ak = np.abs(k)
        # 안쪽 한계: 경로 곡률 κ/(1 − κ·d_안쪽) ≤ KAPPA_LIM → 안쪽으로 (1 − |κ|/KAPPA_LIM)/|κ| 까지만(급커브면 음수 = 바깥쪽에 있어야)
        need = np.where(ak > 1e-3, (ak / C.KAPPA_LIM - 1) / np.maximum(ak, 1e-6), -np.inf)
        need = np.minimum(need, lim)
        shrink = C.CURVE_EDGE_K * np.maximum(ak - C.CURVE_EDGE_FROM, 0.0)
        lo = np.where(k < 0, np.maximum(need, -lim), -lim + np.where(k > 0, shrink, 0.0))
        hi = np.where(k > 0, np.minimum(-need, lim), lim - np.where(k < 0, shrink, 0.0))
        lo = np.minimum(lo, hi)
        active = (lo > -lim + 0.05) | (hi < lim - 0.05)
        zones, i, n = [], 0, len(S_GRID)
        while i < n:
            if not active[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and active[j + 1] and j + 1 - i < C.ZONE_SPLIT:
                j += 1
            zones.append((float(S_GRID[i]) - 1.0, float(S_GRID[j]) + 1.0, float(lo[i:j + 1].max()), float(hi[i:j + 1].min())))
            i = j + 1
        return zones

    def options(self, box, d_now, lim):
        """차량 하나의 선택지(-1 왼쪽 통로, +1 오른쪽). 이미 옆이면 지금 있는 쪽만, 가까우면 고른 쪽 고정."""
        left_ok, right_ok = box.lo >= -lim, box.hi <= lim
        if box.s_a <= 0.0:
            side = -1 if d_now < (box.d_lo + box.d_hi) / 2 else 1
            return [side]
        opts = [s for s, ok in ((-1, left_ok), (1, right_ok)) if ok]
        if C.LANE_SIDE and len(opts) == 2:
            return [1 if (box.d_lo + box.d_hi) < 0 else -1]
        kept = self.sides.get(box.tid)
        if kept in opts and box.s_a < C.COMMIT_DIST:
            return [kept]
        return opts

    def best(self, boxes, d_now, lim, v, slope=0.0, rest=None):
        """모든 조합 중 가장 싼 실행 가능한 경로. 반환 (비용, 전이, 조합) 또는 None."""
        if not boxes:
            res = self.solve([], (), d_now, lim, v, slope, rest)
            return None if res is None else (res[0], res[1], ())
        head, tail = boxes[:C.MAX_BOXES], boxes[C.MAX_BOXES:]
        choice_lists = [self.options(b, d_now, lim) for b in head]
        tail_choice = []
        for b in tail:                                 # 먼 차량은 넓은 쪽 하나로
            opts = self.options(b, d_now, lim)
            if not opts:
                choice_lists.append([])
                continue
            tail_choice.append(max(opts, key=lambda s: (b.lo + lim) if s < 0 else (lim - b.hi)))
        if any(len(c) == 0 for c in choice_lists):
            return None
        found = None
        for combo in itertools.product(*choice_lists):
            full = tuple(combo) + tuple(tail_choice)
            res = self.solve(boxes, full, d_now, lim, v, slope, rest)
            if res is None:
                continue
            cost = res[0] - C.HYSTERESIS * sum(1 for b, s in zip(boxes, full) if self.sides.get(b.tid) == s)
            if found is None or cost < found[0]:
                found = (cost, res[1], full)
        return found

    # ---------- 4. 속도 ----------
    def caps(self, ego, road, signal, t):
        """속도 상한(m/s)과 이유. 보이는 거리, 곡선(스위치), 신호."""
        caps = {"max": C.V_MAX}
        visible = getattr(road, "s_visible", None)
        if visible is not None and visible < C.V_MAX * C.VISIBLE_T + C.VISIBLE_MIN:
            caps["visible"] = max((visible - C.VISIBLE_MIN) / C.VISIBLE_T, 3.0)
        if C.A_LAT_CURVE > 0:
            kappa = road.curvature_max(0.0, max(getattr(road, "s_visible", 30.0), 8.0))
            caps["curve"] = math.sqrt(C.A_LAT_CURVE / max(kappa, 1e-4))
        stop = self.signal_stop(ego, signal, t)
        if stop is not None:
            caps["signal"] = stop
        return caps

    def signal_stop(self, ego, signal, t, hold=None):
        """빨간불에서의 속도 상한. 15m 구역에 전속력으로 들어가 hold 앞에 서고, 초록 직후 정지선을 넘게 출발한다."""
        if signal is None or not signal.red or signal.stop_s is None:
            self.hold, self.spot_d = C.HOLD, None
            return None
        hold = self.hold if hold is None else hold
        dist = signal.stop_s - (ego.s + C.FRONT_X)
        if dist < -0.3:
            return None
        if signal.t_trigger is not None:
            t_green = signal.t_trigger + C.GREEN_WAIT
            if t + time_to_cover(dist, ego.v) >= t_green + C.LAUNCH_MARGIN:
                return None                            # 지금 출발하면 초록 직후에 넘는다
        return math.sqrt(2 * C.A_STOP * max(0.0, dist - hold)) if dist > hold else 0.0

    def signal_profile(self, ego, signal, t, v_cap, hold=None):
        """신호 정지 중 내 차 시간별 위치: 지금 상한으로 hold까지 서고, 출발 시각부터 가속."""
        hold = self.hold if hold is None else hold
        dist = signal.stop_s - (ego.s + C.FRONT_X)
        s_stop = max(dist - hold, 0.0) if dist > hold else max(min(ego.v * ego.v / (2 * C.A_STOP), dist - 0.5), 0.0)
        t_go = math.inf
        if signal.t_trigger is not None:
            t_go = signal.t_trigger + C.GREEN_WAIT + C.LAUNCH_MARGIN - time_to_cover(dist - s_stop, 0.0) - t
        v0 = min(ego.v, max(v_cap, 0.0) + 0.5)
        brake_t = v0 / C.A_STOP
        s = np.where(T_GRID < brake_t, v0 * T_GRID - 0.5 * C.A_STOP * T_GRID ** 2, v0 * brake_t - 0.5 * C.A_STOP * brake_t ** 2)
        s = np.minimum(s, s_stop)
        if math.isfinite(t_go):
            tg = np.maximum(T_GRID - max(t_go, brake_t), 0.0)
            s = s + np.minimum(0.5 * C.ACCEL * tg ** 2, C.V_MAX * tg)
        return s

    def signal_spot(self, preds, ego, signal, t, v_cap, d_now, slope, lim):
        """신호 정지 자리 찾기. 후보 = 정지선 앞 거리(HOLD, 가운데, HOLD_NEAR) × 횡위치(0.25m 간격).
        후보마다 내 차 시간별 자리(제동 → 정지 → 출발)와 차량 시간별 예측을 맞대 겹치는지 본다.
        상자(옆 구간 전체를 한 횡범위로 묶음)로는 정지 중 차로를 바꾸는 오토바이가 양쪽을 다 막아 버린다.
        겹치지 않는 후보 중 지금 횡위치(전에 고른 자리)에 가까운 것, 없으면 처음 겹치는 시각이 가장 늦은 것."""
        holds = []
        for h in (self.hold, C.HOLD, (C.HOLD + C.HOLD_NEAR) / 2, C.HOLD_NEAR):
            if h not in holds and h <= self.hold + 1e-6:
                holds.append(h)
        ds = np.arange(-lim, lim + 1e-6, C.SPOT_STEP)
        prev = self.spot_d if self.spot_d is not None else d_now
        order = np.argsort(np.abs(ds - prev) + 0.3 * np.abs(ds - d_now))
        v_plan = max(ego.v, 1.0)
        best = None                                    # (첫 겹침 시각, hold, d, v_h)
        h_all = np.abs(ds - d_now)
        reach = np.where(h_all > 0.03, np.array([l_min(h, v_plan) for h in h_all]) * C.L_PREF_FACTOR, 0.0)
        for hold in holds:
            v_h = self.signal_stop(ego, signal, t, hold)
            v_h = v_cap if v_h is None else min(v_h, C.V_MAX)
            es = self.signal_profile(ego, signal, t, v_h, hold)
            ok = ~((reach > max(float(es[-1]), 0.0) + 2.0) & (h_all > 0.3))    # 서기 전에 옆으로 다 못 가는 후보는 뺀다
            moving = es[None, :] < reach[:, None]                               # (후보, 시각)
            d_lo = np.where(moving, np.minimum(ds, d_now)[:, None], ds[:, None])
            d_hi = np.where(moving, np.maximum(ds, d_now)[:, None], ds[:, None])
            first = np.full(len(ds), math.inf)
            for tr, rr, rf, lo, hi in preds:
                m = C.MARGIN_MOTO if tr.kind == "moto" else C.MARGIN_CAR
                along = (rr < es + C.FRONT_X + C.MARGIN_LONG) & (rf > es + C.REAR_X - C.MARGIN_LONG)
                if not along.any():
                    continue
                hit = along[None, :] & (lo[None, :] < d_hi + C.HALF_WIDTH + m) & (hi[None, :] > d_lo - C.HALF_WIDTH - m)
                any_hit = hit.any(axis=1)
                idx = np.argmax(hit, axis=1)
                first = np.minimum(first, np.where(any_hit, T_GRID[idx], math.inf))
            first = np.where(ok, first, -1.0)
            for i in order:
                if best is None or first[i] > best[0] + 1e-9:
                    best = (float(first[i]), hold, float(ds[i]), v_h)
                if math.isinf(first[i]):
                    break
            if best is not None and math.isinf(best[0]):
                break
        first, hold, d, v_h = best
        self.hold, self.spot_d = hold, d
        res = self.best([], d_now, lim, v_plan, slope, rest=d) or (0.0, [], ())
        reason = "signal" if hold == C.HOLD else "signal_near"
        if not math.isinf(first):
            reason = "signal_blocked"
        return res, [], v_h, reason

    def plan(self, ego, road, tracks, signal, t):
        self._dbg_ego = ego
        lim = ego.width - C.WHEEL_HALF - C.EDGE_MARGIN
        self.kgrid = signed_kappa_grid(road)
        self.kgrid_ff = kappa_box_grid(road, C.TR_KBASE) if C.TR_KBASE > 0 else self.kgrid
        self.zones = self.road_zones(road, lim)
        d_now = ego.d
        slope = math.tan(max(min(ego.psi, C.SLOPE_MAX), -C.SLOPE_MAX))   # 큰 방향 오차를 그대로 이으면 경로가 도로 밖으로 넘친다
        if C.CONTINUITY and self.last is not None and self.last_s is not None:
            # 계획 연속: 지난 계획의 지금 자리 값에서 다시 짠다(측정값에서 다시 짜면 추종 오차가 계획에 흡수돼 되돌아오지 않는다)
            ds = ego.s - self.last_s
            if 0.0 <= ds < C.HORIZON - 5.0:
                d_ref = float(np.interp(ds, S_GRID, self.last.path_d))
                if abs(d_ref - ego.d) < C.REANCHOR:
                    d_now = d_ref
                    p_ref = (float(np.interp(ds + 1.0, S_GRID, self.last.path_d)) - float(np.interp(max(ds - 1.0, 0.0), S_GRID, self.last.path_d))) / (ds + 1.0 - max(ds - 1.0, 0.0))
                    slope = max(min(p_ref, C.SLOPE_MAX), -C.SLOPE_MAX)
        self.last_s = ego.s
        preds = self.predictions(tracks, ego, t)
        self.update_rest_sign(tracks, ego)
        caps = self.caps(ego, road, signal, t)
        cap_reason = min(caps, key=caps.get)
        v_cap = caps[cap_reason]
        self.stopped_time = self.stopped_time + 0.02 if ego.v < 0.3 else 0.0

        chosen = None
        if "signal" in caps and v_cap < C.V_MAX - 0.1:
            # 신호 정지: 설 자리(정지선 앞 거리 × 횡위치)를 시간별 예측과 겹치지 않게 고른다
            chosen = self.signal_spot(preds, ego, signal, t, v_cap, d_now, slope, lim)
        else:
            candidates = sorted({min(c / 3.6, v_cap) for c in C.SPEEDS_KMH}, reverse=True)
            for mc, mm, edge, v_top in ((C.MARGIN_CAR, C.MARGIN_MOTO, C.EDGE_MARGIN, C.V_MAX),
                                        (C.MARGIN_TIGHT, C.MARGIN_TIGHT, C.EDGE_TIGHT, 55.0 / 3.6)):
                lim_m = ego.width - C.WHEEL_HALF - edge
                for v in candidates:
                    if v > v_top + 1e-6:
                        continue
                    boxes = self.boxes_const(preds, v, ego, t, mc, mm)
                    rest = self.rest_for(boxes, ego, lim_m)
                    res = self.best(boxes, d_now, lim_m, v, slope, rest)
                    if res is None and C.DECIDE_T > 0:      # 먼 차량 때문에 지금 늦추지 않는다(가까이 와서 다시 판단)
                        near = [b for b in boxes if b.s_a < C.DECIDE_T * v + C.DECIDE_MIN]
                        if len(near) < len(boxes):
                            res = self.best(near, d_now, lim_m, v, slope, self.rest_for(near, ego, lim_m))
                            if res is not None:
                                boxes = near
                    if res is not None:
                        reason = cap_reason if v >= v_cap - 1e-6 else f"corridor{round(v * 3.6)}"
                        if mc == C.MARGIN_TIGHT:
                            reason += "_tight"
                        chosen = (res, boxes, v, reason)
                        break
                if chosen is not None:
                    break
            if chosen is None:
                chosen = self.follow(preds, ego, t, lim, v_cap, d_now, slope)
        (cost, knots, combo), boxes, speed, reason = chosen
        if self.stopped_time > C.STOP_RESCUE_TIME and speed < C.V_CREEP and not reason.startswith("signal"):
            speed, reason = C.V_CREEP, reason + "+creep"
        sides = {b.tid: s for b, s in zip(boxes, combo)}
        live = {tr.id for tr in tracks}
        self.sides = {k: v for k, v in {**self.sides, **sides}.items() if k in live}
        result = Plan(np.clip(path_from(knots, d_now), -lim, lim), speed, reason, sides, knots, boxes, caps)
        self.last = result
        return result

    def rest_for(self, boxes, ego, lim):
        """차량이 없을 때 돌아갈 자리. REST_MODE 1: 마지막 차량의 차로 쪽(차량은 차로를 번갈아 놓인다)."""
        if not C.REST_MODE:
            return None
        if boxes:
            last = max(boxes, key=lambda b: b.s_a)
            sign = -1.0 if (last.d_lo + last.d_hi) < 0 else 1.0
        elif self.rest_sign is not None:
            sign = self.rest_sign
        else:
            return None
        return float(min(max(sign * ego.width * C.REST_FRAC, -lim), lim))

    def update_rest_sign(self, tracks, ego):
        """옆에 있거나 막 지난 차량의 차로를 기억한다."""
        best = None
        for tr in tracks:
            if tr.s_rear - ego.s < C.FRONT_X and (best is None or tr.s_rear > best.s_rear):
                best = tr
        if best is not None:
            self.rest_sign = -1.0 if (best.d_min + best.d_max) < 0 else 1.0

    def follow(self, preds, ego, t, lim, v_cap, d_now, slope):
        """통로가 없다: 실행 가능한 앞부분까지만 경로를 만들고, 막는 차량 뒤에서 그 속도로 따라간다(서지 않는다).
        따라가는 동안 막는 차량을 지나갈 쪽(옆 이동이 작은 쪽)으로 미리 옮겨 둔다: 바로 뒤에서는 옆 이동 거리가 모자라
        보통 계획이 영영 실행 가능해지지 않는다."""
        v = max(min(C.SPEEDS_KMH) / 3.6, 0.5)
        boxes = self.boxes_const(preds, v, ego, t, C.MARGIN_TIGHT, C.MARGIN_TIGHT)
        lim_t = ego.width - C.WHEEL_HALF - C.EDGE_TIGHT
        res, keep = None, 0
        for k in range(len(boxes), -1, -1):
            res = self.best(boxes[:k], d_now, lim_t, v, slope, rest=d_now)
            if res is not None:
                keep = k
                break
        if res is None:
            res = (0.0, [], ())
        speed = v
        if keep < len(boxes):
            blocker = boxes[keep]
            target, h_best = None, math.inf
            for side in (-1, 1):
                lo, hi = (-lim, blocker.lo) if side < 0 else (blocker.hi, lim)
                if lo > hi:
                    continue
                cand = min(max(d_now, lo), hi)
                if abs(cand - d_now) < h_best:
                    target, h_best = cand, abs(cand - d_now)
            if target is not None and C.FOLLOW_PREPOS < 1:   # 미리 옮기는 자리를 도로 끝에서 더 떼어 둔다
                edge = max(lim - C.FOLLOW_PREPOS_EDGE, 0.0)
                target = min(max(target, -edge), edge)
                h_best = abs(target - d_now)
            if target is not None and h_best > 0.03 and C.FOLLOW_PREPOS > 0:
                moved = self.best(boxes[:keep], d_now, lim_t, v, slope, rest=target)
                if moved is not None:
                    res = moved
            speed = v_cap
            for tr, rr, rf, lo, hi in preds:
                if tr.id == blocker.tid:
                    gap = float(rr[0]) - C.FRONT_X - C.FOLLOW_GAP
                    speed = min(v_cap, C.FOLLOW_MAX, C.OBJ_SPEED + math.sqrt(2 * C.A_FOLLOW * max(gap, 0.0)))
                    if C.FOLLOW_STOP_GO:
                        # 아주 느리게 기어가며 꺾지 않는다(시뮬레이터가 덜 돌고 인식 방향이 틀어져 잔디로 나갔다):
                        # 간격이 있으면 FOLLOW_MIN 이상, 없으면 선다(앞차가 6km/h로 멀어지면 곧 다시 간다)
                        speed = max(speed, C.FOLLOW_MIN) if gap > 0 else 0.0
                    elif gap < 0:
                        speed = min(speed, C.OBJ_SPEED * 0.5)
                    break
        return res, boxes[:keep], speed, "follow"
