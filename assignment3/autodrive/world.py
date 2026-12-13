"""③ World Model: 주행 거리(odometry), 차량 추적, 신호 기억 (전략 4.4절).

차량은 옆을 지날 때 화면에서 사라진다. 그래서 차량을 '주행 거리 s 위의 구간'으로 기억하고,
보이지 않는 동안은 기준 속도(6km/h)로 앞으로 간다고 예측한다(오토바이도 평균은 6km/h, spec 7.2절).
내 뒤 범퍼가 차량 앞면을 지나면 지운다. s는 도로 중심선을 따라 잰 거리라 곡선에서도 앞뒤 관계가 맞다.
길이는 옆면이 잘 안 보여 직접 재면 조각·먼 거리 오차로 부풀었다(6.7m 트럭이 12.6m). 폭·높이로 차종을 가려
그 차종의 길이 상한을 쓴다.
"""
import math
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

from . import config as C


def vehicle_class(span, height):
    """보인 횡범위(폭)와 높이로 가린 차종: 'moto', 'car', 'big'. 모르면 큰 쪽으로 가정한다."""
    if span is not None and span < C.MOTO_SPAN:
        return "moto"
    if height is None:
        return "car" if span is not None and span < C.CAR_SPAN else "big"
    return "car" if height < C.CAR_HEIGHT else "big"


LENGTH = {"moto": C.LENGTH_MOTO, "car": C.LENGTH_CAR, "big": C.LENGTH_BIG}
OVERHANG = {"moto": C.OVERHANG_MOTO, "car": C.OVERHANG_CAR, "big": C.OVERHANG_BIG}
WIDTH = {"moto": C.WIDTH_MOTO, "car": C.WIDTH_CAR, "big": C.WIDTH_BIG}


@dataclass
class Track:
    track_id: int
    s_rear: float             # 차량 뒷면의 주행 거리 좌표
    d_min: float              # 도로 중심선 기준 횡범위
    d_max: float
    last_seen: float
    seen: int = 1
    spans: list = field(default_factory=list)   # 최근 전체 관측의 횡범위
    heights: list = field(default_factory=list) # 잰 높이들(최근 것)
    jumps: int = 0                              # 기억과 크게 다른 관측이 연속으로 온 횟수
    age: float = 0.0                            # 마지막으로 본 뒤 지난 시간
    moto_count: int = 0                         # 횡범위가 오토바이만큼 좁게 보인 전체 관측 수
    lane: int = 0                               # (WM_PRIOR) 고정한 차로: -1 왼쪽, +1 오른쪽, 0 모름
    lane_votes: int = 0
    lane_contra: int = 0
    len_obs: float = 0.0                        # (WM_PRIOR) 가까이서 본 앞면까지 길이(s_rear 기준)
    # (WM_KF) 칼만 필터 상태: 뒷면 s와 횡중심 c의 분산, 고정한 차종
    p_s: float = 4.0
    p_c: float = 1.0
    kind_lock: Optional[str] = None
    kind_votes: dict = field(default_factory=dict)
    kind_contra: int = 0
    outliers: int = 0
    # 관측 횡중심의 기울기로 횡속도를 예측해 보니 오히려 나빠졌다(16맵 충돌 5 → 12, 2026-12-12): 쓰지 않는다

    @property
    def span(self):
        return sorted(self.spans)[len(self.spans) // 2] if self.spans else None

    @property
    def kind(self):
        if self.kind_lock is not None:
            return self.kind_lock
        return vehicle_class(self.span, self.height)

    @property
    def raw_kind(self):
        return vehicle_class(self.span, self.height)

    @property
    def height(self):
        """잰 높이의 중앙값. 최댓값을 쓰면 뒤 차량이 위로 겹쳐 보인 한 프레임에 오토바이가 영영 큰 차가 됐다
        (2026-12-12: 바로 앞 오토바이를 큰 차로 보고 '이미 옆'이라 계획에서 빠져 추돌 4건)."""
        return sorted(self.heights)[len(self.heights) // 2] if self.heights else None

    @property
    def length(self):
        if C.WM_PRIOR:
            # 실제 길이(facts 3.2): 승용차·SUV 4.4~4.8m, 트럭 6.8m, 버스 9m, 트레일러 12m. 길이표 기본값에
            # 가까이서 본 앞면을 더한다(트레일러는 옆에 오면 길게 보인다)
            base = {"moto": C.LENGTH_MOTO, "car": C.WM_LEN_CAR, "big": C.WM_LEN_BIG}[self.kind]
            return min(max(base, self.len_obs), LENGTH[self.kind])
        return LENGTH[self.kind]

    @property
    def lane_locked(self):
        return C.WM_PRIOR and self.lane != 0 and self.kind != "moto" and self.moto_count < 3

    @property
    def s_back(self):
        """차량 뒷면(뒤 오버행 포함)의 주행 거리 좌표. s_rear는 바닥 접점(뒷바퀴)이다."""
        return self.s_rear - OVERHANG[self.kind]

    @property
    def s_front(self):
        return self.s_rear + self.length

    @property
    def side(self):
        return 1 if (self.d_min + self.d_max) > 0 else -1

    def box(self, d_ego=0.0):
        """충돌 직사각형의 횡범위 (d 왼쪽, d 오른쪽). 화면에 보이는 모양은 충돌 박스보다 좁다
        (정답 비교 2026-12-12: 오토바이 -0.5m, 승용차 -0.4m). 보인 범위가 차종 폭보다 좁으면 넓힌다.
        오토바이·승용차는 뒷면 전체가 보여 가운데 기준으로, 큰 차는 조각만 보이는 일이 많아(보통 내 쪽 옆면)
        내 쪽 경계는 두고 먼 쪽으로 넓힌다(2026-12-12 seed 6000048: 버스 조각을 가운데로 넓혀 길이 막혔다)."""
        lo, hi = self.d_min, self.d_max
        extra = max(0.0, WIDTH[self.kind] - (hi - lo))
        center = (lo + hi) / 2
        if self.kind == "big" and center > d_ego + 0.5:
            hi += extra
        elif self.kind == "big" and center < d_ego - 0.5:
            lo -= extra
        else:
            lo, hi = lo - extra / 2, hi + extra / 2
        if self.kind == "moto":     # 안 보이는 동안 차로를 바꿀 수 있다: 본 지 오래될수록 넓게 잡는다
            grow = min(C.MOTO_GROWTH * self.age, C.MOTO_GROWTH_MAX)
            lo, hi = lo - grow, hi + grow
        return lo, hi


class World:
    def __init__(self):
        self.s = 0.0
        self.t: Optional[float] = None
        self.dt = 0.0
        self.speed = 0.0
        self.tracks: List[Track] = []
        self._next_id = 0
        self.red_last = -math.inf
        self.red_state = False                    # 빨간불 상태(초록 확인 또는 오래 못 볼 때까지 유지)
        self.green_count = 0
        self.stop_s: Optional[float] = None       # 확인한 정지선(가까운 끝)의 주행 거리 좌표
        self.panel_line_s: Optional[float] = None # 패널 크기로 어림한 정지선 위치(가장 가까운 경우)
        self._line_candidate = None               # (s, 연속 횟수)
        self.red_wait = 0.0                       # 빨간불에 서 있은 시간
        self.trigger_t: Optional[float] = None    # 확인한 정지선 15m 안에 처음 든 시각(신호가 초록으로 바뀌는 기준)
        self.stopped_time = 0.0                   # 이유와 상관없이 서 있은 시간(5초면 실격, spec 9.4절)

    @property
    def light_red(self):
        return self.red_state

    def update(self, t, speed, scene):
        self.dt = 0.0 if self.t is None else min(max(t - self.t, 0.0), 0.2)
        self.t = t
        self.speed = speed
        self.s += speed * self.dt
        hist = getattr(self, "_s_hist", None)
        if hist is None:
            hist = self._s_hist = []
        hist.append((t, self.s))
        if len(hist) > 600:
            del hist[:100]
        self.stopped_time = self.stopped_time + self.dt if speed < C.STOPPED_SPEED else 0.0
        for track in self.tracks:
            track.s_rear += C.OBJ_SPEED * self.dt
            track.age = t - track.last_seen
            if C.WM_KF:     # 예측: 차량 속도는 일정(자동차), 내 주행 거리 오차와 오토바이 횡이동만큼 불확실성이 커진다
                moto = track.kind == "moto"
                track.p_s += (C.KF_Q_S + (C.KF_Q_ODO * speed) ** 2) * self.dt
                track.p_c += (C.KF_Q_C_MOTO if moto else C.KF_Q_C) * self.dt
        self._road_valid = scene.road.valid
        self._W = scene.road.width
        self._vis = scene.road.s_visible if scene.road.valid else float("inf")
        self._associate(scene.vehicles, t)
        if C.P2_BLIND:
            self._blind_mark(scene.road, t)
        self._prune(t, scene.road)
        self._signal(scene.signal, t)

    # ---------- 곡선 안쪽 사각 ----------
    def _blind_mark(self, road, t):
        """카메라 화각 안에 들어온 도로 위치(차로별)를 기록한다. 0.5m 칸, 차로 -1(왼쪽)·+1(오른쪽)."""
        seen = getattr(self, "_seen", None)
        if seen is None:
            seen = self._seen = {-1: {}, 1: {}}
            for side in (-1, 1):                      # 출발: 차 근처는 비어 있다
                for b in range(-30, 30):
                    seen[side][b] = t
        if not road.valid:
            return
        top = min(road.s_visible + 3.0, 30.0)
        ss = np.arange(-3.0, top, 0.5)
        if not len(ss):
            return
        tan = math.tan(math.radians(C.P2_BLIND_ANG))
        for side in (-1, 1):
            xy = road.points(ss, side * road.width / 2)
            x = xy[:, 0] - C.CAM_X
            ok = (x > 2.0) & (np.abs(xy[:, 1]) <= tan * x)
            for s_, o in zip(ss, ok):
                if o:
                    seen[side][int(math.floor((self.s + s_) * 2))] = t

    def blind_spans(self, road):
        """내 차 앞 P2_BLIND_AHEAD 안에서 최근 본 적 없는 곡선 안쪽 차로 구간 [(s0, s1, side)] (상대 s)."""
        seen = getattr(self, "_seen", None)
        if seen is None or not road.valid or len(road.kappa_s) < 2:
            return []
        ss = np.arange(-3.0, C.P2_BLIND_AHEAD, 0.5)
        kap = np.interp(ss, road.kappa_s, road.kappa_sgn)
        out, cur = [], None
        for s_, k in zip(ss, kap):
            side = 0
            if abs(k) > C.P2_BLIND_KAPPA:
                side_ = 1 if k > 0 else -1             # 오른쪽으로 굽으면 안쪽은 오른쪽
                last = seen[side_].get(int(math.floor((self.s + s_) * 2)))
                if last is None or self.t - last > C.P2_BLIND_AGE:
                    side = side_
            if side and cur is not None and cur[2] == side and s_ - cur[1] <= 0.6:
                cur[1] = s_ + 0.5
            else:
                if cur is not None:
                    out.append(tuple(cur))
                cur = [s_, s_ + 0.5, side] if side else None
        if cur is not None:
            out.append(tuple(cur))
        return out

    # ---------- 차량 ----------
    @staticmethod
    def _full(vehicle):
        """차량 전체가 화면 안에 있고 횡범위가 차량 한 대 크기다(뒷면 위치와 횡범위를 믿을 수 있다).
        너무 좁은 덩어리(차량 일부, 바퀴 사이로 보인 차체 밑면 등)는 믿지 않는다."""
        span = vehicle.d_max - vehicle.d_min
        return not (vehicle.touches_side or vehicle.touches_bottom) and C.VEH_MIN_SPAN <= span < C.VEH_MAX_SPAN

    def _associate(self, vehicles, t):
        """검출을 기억한 차량에 묶는다. 한 차량이 여러 덩어리로 보여도 같은 차량으로 합친다
        (도로 단면마다 차량은 최대 1대다, spec 7.2절)."""
        assigned, unmatched = {}, []
        for vehicle in sorted(vehicles, key=lambda v: v.s_near):
            s_near, s_far = self.s + vehicle.s_near, self.s + vehicle.s_far
            best, best_gap = None, C.TRACK_GATE
            full = self._full(vehicle)
            for track in self.tracks:
                gap = max(0.0, track.s_rear - s_far, s_near - track.s_front)
                # C.TRACK_LATERAL_GATE: 전체가 보인 덩어리는 옆으로도 가까워야 같은 차량이다. s만 보면 옆 차로의 다른
                # 물체가 틀린 기억을 계속 '봤다'로 살려 둘 수 있다(seed 8000012). 실험, 128맵 합계는 나아지지 않음
                if full and C.TRACK_LATERAL_GATE > 0 and track.seen > 5:
                    lateral = max(0.0, track.d_min - vehicle.d_max, vehicle.d_min - track.d_max)
                    if lateral > C.TRACK_LATERAL_GATE:
                        continue
                if gap < best_gap:
                    best, best_gap = track, gap
            if best is None:
                unmatched.append(vehicle)
            else:
                assigned.setdefault(best.track_id, []).append(vehicle)
        for track in self.tracks:
            if track.track_id in assigned:
                self._update(track, assigned[track.track_id], t)
        groups = []
        for vehicle in unmatched:                      # 새 차량: 가까운 덩어리끼리 묶는다
            if groups and vehicle.s_near - groups[-1][-1].s_far < C.TRACK_GATE:
                groups[-1].append(vehicle)
            else:
                groups.append([vehicle])
        for group in groups:
            full = [v for v in group if self._full(v)]
            if not full or min(v.s_near for v in full) < 3.0:
                continue                               # 전체가 보일 때만 새로 기억한다
            near = min(v.s_near for v in full)
            if C.WM_NEW_MAX > 0 and (near > C.WM_NEW_MAX or near > self._vis + C.WM_NEW_VIS_MARGIN):
                continue    # 도로 모양을 모르는 먼 곳(곡선 너머 직선 연장)의 검출은 위치가 2m씩 틀린다: 가까워지면 새로 기억(seed 7000014 27초 유령)
            track = Track(self._next_id, self.s + min(v.s_near for v in full),
                          min(v.d_min for v in full), max(v.d_max for v in full), t, seen=0)
            track.spans = [track.d_max - track.d_min]
            self._next_id += 1
            self._update(track, group, t)
            self.tracks.append(track)

    def _update(self, track, group, t):
        if C.WM_KF:
            return self._kf_update(track, group, t)
        track.seen += 1
        track.last_seen = t
        if any(v.touches_side or v.touches_bottom for v in group):
            if C.WM_PRIOR:
                near = [v for v in group if v.s_near < C.WM_LEN_NEAR and v.touches_side]
                if near:
                    track.len_obs = max(track.len_obs, self.s + max(v.s_far for v in near) - track.s_rear)
            if track.lane_locked:
                return          # 차로를 아는 자동차·큰 차: 화면 끝 조각으로 횡위치를 바꾸지 않는다(seed 7000024)
            if C.PARTIAL_SHIFT and getattr(self, '_road_valid', True):
                # 보이는 조각은 실제 차량의 일부다: 기억 횡범위와 아예 다른 쪽이면 기억이 틀렸다(seed 7000024:
                # 급커브 너머에서 본 버스를 도로 밖에 기억하고, 가까이선 화면 끝에 걸려 고칠 수 없었다)
                lo = min(v.d_min for v in group)
                hi = max(v.d_max for v in group)
                w = track.d_max - track.d_min
                if lo > track.d_max + 1.0 or hi < track.d_min - 1.0:
                    track.pshift = getattr(track, "pshift", 0) + 1
                    if track.pshift >= C.PARTIAL_SHIFT_N:
                        if lo > track.d_max:
                            track.d_min, track.d_max = lo, lo + max(w, hi - lo)
                        else:
                            track.d_min, track.d_max = hi - max(w, hi - lo), hi
                        track.pshift = 0
                else:
                    track.pshift = 0
            if C.PARTIAL_EDGE and track.seen > 5 and getattr(self, '_road_valid', True):
                # 옆 끝에 걸린 조각: 화면 가운데 쪽 경계는 실제 차량 경계다(seed 9000011: 승용차를 폭 3.3m로 기억한 채
                # 옆에 붙은 동안 갱신하지 못해 좁은 길에서 22초 6km/h로 따라감)
                pieces = [v for v in group if v.touches_side and not v.touches_bottom and v.ys is not None and len(v.ys)]
                if pieces:
                    right = sum(float(np.mean(v.ys)) for v in pieces) > 0
                    width = WIDTH[track.kind] + 0.3
                    if right:
                        track.d_min = min(v.d_min for v in pieces)
                        track.d_max = min(track.d_max, track.d_min + width) if track.d_max > track.d_min else track.d_min + width
                    else:
                        track.d_max = max(v.d_max for v in pieces)
                        track.d_min = max(track.d_min, track.d_max - width) if track.d_max > track.d_min else track.d_max - width
            return              # 일부가 화면 밖이다: 조각들의 위치·횡범위·높이는 믿지 않는다
        for v in group:
            if v.height is not None and C.HEIGHT_RANGE[0] <= v.s_near - C.CAM_X <= C.HEIGHT_RANGE[1]:
                track.heights = (track.heights + [v.height])[-15:]
        full = [v for v in group if self._full(v)]
        if full and track.seen > 5 and C.TRACK_PIECE_FILTER:
            # C.TRACK_PIECE_FILTER: 같은 s에 묶였어도 기억한 횡범위에서 1m 넘게 떨어진 조각은 합치지 않는다
            # (합치면 폭 7m 트럭이 되어 길을 막았다, seed 7000017). 실험, 128맵 합계는 나아지지 않음
            near = [v for v in full if v.d_min < track.d_max + 1.0 and v.d_max > track.d_min - 1.0]
            full = near or full
        if not full:
            return
        s_rear = self.s + min(v.s_near for v in full)
        if track.seen > 5 and abs(s_rear - track.s_rear) > C.TRACK_JUMP:
            track.jumps += 1
            if track.jumps < C.TRACK_JUMP_ACCEPT:
                return          # 차량은 순간 이동하지 않는다: 잘못 묶인 조각
            # 계속 같은 말을 하면 기억이 틀렸다(2026-12-12 seed 6000045: 앞 트럭을 옆에 있다고 기억해 8초 갇힘)
        track.jumps = 0
        track.s_rear = s_rear
        track.d_min = min(v.d_min for v in full)
        track.d_max = max(v.d_max for v in full)
        if C.WM_PRIOR:
            W = getattr(self, "_W", C.WIDTH_INIT)
            c = (track.d_min + track.d_max) / 2
            side = 1 if c > C.WM_LANE_MIN * W else (-1 if c < -C.WM_LANE_MIN * W else 0)
            if track.lane == 0:
                if side:
                    track.lane_votes = track.lane_votes + side if track.lane_votes * side >= 0 else side
                    if abs(track.lane_votes) >= C.WM_LANE_N:
                        track.lane = side
            elif side == -track.lane:
                track.lane_contra += 1
                if track.lane_contra >= C.WM_LANE_UNLOCK:      # 계속 반대쪽으로 보이면 고정이 틀렸다
                    track.lane, track.lane_votes, track.lane_contra = side, 0, 0
            else:
                track.lane_contra = 0
            if min(v.s_near for v in full) < C.WM_LEN_NEAR:
                track.len_obs = max(track.len_obs, self.s + max(v.s_far for v in full) - track.s_rear)
        track.spans = (track.spans + [track.d_max - track.d_min])[-5:]
        if track.d_max - track.d_min < C.MOTO_SPAN:
            track.moto_count += 1

    def _kf_update(self, track, group, t):
        """칼만 필터 갱신(1차원 두 개: 뒷면 s, 횡중심 c). 상자 폭·길이는 차종 값으로 고정해 관측 크기에 따라 튀지 않는다.
        - 전체가 보인 관측: s는 가까운 바닥선, c는 횡범위 가운데. 관측 오차는 거리에 비례
        - 화면 끝 조각: s는 쓰지 않고, 화면 가운데 쪽 경계 + 차종 반폭으로 c를 약하게 갱신
        - 관측이 예측에서 3σ 넘게 벗어나면 버리고, 연속 KF_RESET 번이면 관측으로 다시 시작한다"""
        track.seen += 1
        track.last_seen = t
        full = [v for v in group if self._full(v)]
        W = getattr(self, "_W", C.WIDTH_INIT)
        if full:
            for v in full:
                if v.height is not None and C.HEIGHT_RANGE[0] <= v.s_near - C.CAM_X <= C.HEIGHT_RANGE[1]:
                    track.heights = (track.heights + [v.height])[-15:]
            if track.seen > 5 and C.TRACK_PIECE_FILTER:
                near = [v for v in full if v.d_min < track.d_max + 1.0 and v.d_max > track.d_min - 1.0]
                full = near or full
            s_near = min(v.s_near for v in full)
            lo, hi = min(v.d_min for v in full), max(v.d_max for v in full)
            span = hi - lo
            track.spans = (track.spans + [span])[-7:]
            if span < C.MOTO_SPAN:
                track.moto_count += 1
            self._kf_kind(track)
            dist = max(s_near - C.CAM_X, 0.0)
            z_s, r_s = self.s + s_near, (C.KF_R_S0 + C.KF_R_S1 * dist) ** 2
            z_c, r_c = (lo + hi) / 2, (C.KF_R_C0 + C.KF_R_C1 * dist) ** 2
            if track.seen <= 2:
                track.s_rear, track.p_s = z_s, r_s
                c0, track.p_c = z_c, r_c
            else:
                c0 = (track.d_min + track.d_max) / 2
                ok_s = (z_s - track.s_rear) ** 2 <= 9 * (track.p_s + r_s)
                ok_c = (z_c - c0) ** 2 <= 9 * (track.p_c + r_c)
                if ok_s and ok_c:
                    track.outliers = 0
                    k = track.p_s / (track.p_s + r_s)
                    track.s_rear += k * (z_s - track.s_rear)
                    track.p_s *= 1 - k
                    k = track.p_c / (track.p_c + r_c)
                    c0 += k * (z_c - c0)
                    track.p_c *= 1 - k
                else:
                    track.outliers += 1
                    if track.outliers >= C.KF_RESET:     # 계속 같은 말을 하면 기억이 틀렸다
                        track.s_rear, track.p_s = z_s, r_s
                        c0, track.p_c = z_c, r_c
                        track.outliers = 0
            if min(v.s_near for v in full) < C.WM_LEN_NEAR:
                track.len_obs = max(track.len_obs, self.s + max(v.s_far for v in full) - track.s_rear)
            if dist < C.KF_LANE_DIST:
                # 차로 판단은 걸러진 값이 아니라 가까이서 본 관측으로 한다(걸러진 값은 틀린 고정을 스스로 지킨다)
                before = track.lane
                self._kf_lane(track, z_c, W)
                if before != 0 and track.lane != before:
                    c0, track.p_c = z_c, r_c
        else:
            c0 = (track.d_min + track.d_max) / 2
            pieces = [v for v in group if v.touches_side and not v.touches_bottom and v.ys is not None and len(v.ys)]
            near = [v for v in group if v.s_near < C.WM_LEN_NEAR and v.touches_side]
            if near:
                track.len_obs = max(track.len_obs, self.s + max(v.s_far for v in near) - track.s_rear)
            if pieces and getattr(self, "_road_valid", True) and not track.lane_locked and track.kind != "moto":
                right = sum(float(np.mean(v.ys)) for v in pieces) > 0
                half = WIDTH[track.kind] / 2
                z_c = min(v.d_min for v in pieces) + half if right else max(v.d_max for v in pieces) - half
                r_c = C.KF_R_PART ** 2
                if (z_c - c0) ** 2 <= 9 * (track.p_c + r_c):
                    k = track.p_c / (track.p_c + r_c)
                    c0 += k * (z_c - c0)
                    track.p_c *= 1 - k
                    track.part_out = 0
                else:
                    # 조각도 계속 다른 곳을 말하면 기억이 틀렸다(seed 7000035: 트럭을 도로 밖에 기억한 채 옆에 붙어 멈춤)
                    track.part_out = getattr(track, "part_out", 0) + 1
                    if track.part_out >= C.KF_RESET:
                        c0, track.p_c, track.part_out = z_c, r_c, 0
        if C.KF_ROAD_CLAMP and track.kind != "moto":
            # 자동차·큰 차는 도로 위 차로 안에 있다: 횡중심을 차로 중앙 ± KF_ROAD_CLAMP 안으로 제한
            lim = W / 2 + C.KF_ROAD_CLAMP
            if abs(c0) > lim:
                c0 = math.copysign(lim, c0)
                track.p_c = max(track.p_c, 0.25)
        if track.lane_locked:
            c0 = track.lane * W / 2 + C.KF_LANE_PULL * (c0 - track.lane * W / 2)
        if track.kind == "moto":
            half = max(sorted(track.spans)[len(track.spans) // 2] if track.spans else C.WIDTH_MOTO, C.WIDTH_MOTO) / 2
        else:
            half = WIDTH[track.kind] / 2
        track.d_min, track.d_max = c0 - half, c0 + half

    def _kf_kind(self, track):
        """차종은 KF_KIND_N 번 본 뒤 다수결로 고정한다. 그 뒤 반대 판정이 연속 KF_KIND_FLIP 번이면 바꾼다."""
        raw = track.raw_kind
        track.kind_votes[raw] = track.kind_votes.get(raw, 0) + 1
        if track.kind_lock is None:
            if sum(track.kind_votes.values()) >= C.KF_KIND_N:
                track.kind_lock = max(track.kind_votes, key=track.kind_votes.get)
        elif raw != track.kind_lock:
            track.kind_contra += 1
            if track.kind_contra >= C.KF_KIND_FLIP:
                track.kind_lock, track.kind_contra = raw, 0
        else:
            track.kind_contra = 0

    def _kf_lane(self, track, c, W):
        side = 1 if c > C.WM_LANE_MIN * W else (-1 if c < -C.WM_LANE_MIN * W else 0)
        if track.lane == 0:
            if side:
                track.lane_votes = track.lane_votes + side if track.lane_votes * side >= 0 else side
                if abs(track.lane_votes) >= C.WM_LANE_N:
                    track.lane = side
        elif side == -track.lane:
            track.lane_contra += 1
            if track.lane_contra >= C.WM_LANE_UNLOCK:
                track.lane, track.lane_votes, track.lane_contra = side, 0, 0
        else:
            track.lane_contra = 0

    def _should_see(self, track, road):
        """카메라 화각(좌우 40°)의 0.8 안에 있어야 하는 위치인가. 기본(v04)은 도로 좌표 s, d로 따진다.
        급커브에서는 커브 너머 차량이 화각 밖인데도 '보여야 한다'가 되어 기억이 지워질 수 있다(seed 7000017).
        C.TRACK_FOV_ROAD: 뒷면 가운데를 도로 모델로 차체 좌표로 바꿔 따진다(실험, 128맵 합계는 나아지지 않음)."""
        s = track.s_rear - self.s
        if s - C.CAM_X < 3.0:
            return False
        if not C.TRACK_FOV_ROAD:
            d_ego = road.offset
            lateral = 0.0 if track.d_min <= d_ego <= track.d_max else min(abs(track.d_min - d_ego), abs(track.d_max - d_ego))
            return lateral < 0.8 * (s - C.CAM_X) * C.TAN_HALF_FOV
        x, y = road.point(s, (track.d_min + track.d_max) / 2)
        x_cam = x - C.CAM_X
        return x_cam >= 3.0 and abs(y) < 0.8 * x_cam * C.TAN_HALF_FOV

    def _prune(self, t, road):
        rear_bumper = self.s + C.REAR_X
        kept = []
        for track in sorted(self.tracks, key=lambda tr: tr.s_rear):
            if track.s_front + C.LONG_MARGIN < rear_bumper:
                continue                                    # 지나갔다
            if C.OFFROAD_DROP and road.valid and (track.d_max < -road.width + 0.3 or track.d_min > road.width - 0.3):
                continue                                    # 차량은 도로 위에만 있다
            if t - track.last_seen > C.TRACK_LOST_TIME and self._should_see(track, road):
                continue                                    # 보여야 하는데 안 보인다(오검출이었거나 놓침)
            dup_gap = 0.0
            if C.WM_PRIOR and kept and track.kind != "moto" and kept[-1].kind != "moto" \
                    and (track.lane == kept[-1].lane or track.side == kept[-1].side):
                dup_gap = C.WM_DUP_GAP      # 같은 차로의 자동차끼리는 20m 넘게 떨어져 있다(facts 4절)
            if kept and track.s_rear < kept[-1].s_front + dup_gap:     # 같은 차량이 둘로 기억됐다: 더 많이 본 쪽으로 합친다
                other = kept[-1]
                keep = track if track.seen > other.seen else other
                lateral = max(0.0, track.d_min - other.d_max, other.d_min - track.d_max)
                if C.TRACK_LATERAL_GATE > 0 and lateral > C.TRACK_LATERAL_GATE:
                    # 옆으로 떨어졌다: 한쪽은 틀린 기억이다. 최근에 본 쪽만 남기고 섞지 않는다
                    kept[-1] = track if track.last_seen > other.last_seen else other
                    continue
                keep.s_rear = min(other.s_rear, track.s_rear)
                keep.heights = (other.heights + track.heights)[-15:]
                kept[-1] = keep
                continue
            kept.append(track)
        self.tracks = kept

    # ---------- 신호 ----------
    def _signal(self, view, t):
        if view.red:
            self.red_last = t
            self.red_state = True
            self.green_count = 0
            distance = view.panel_distance()
            self.panel_line_s = self.s + C.CAM_X + distance - C.PANEL_TO_LINE_MAX
        elif view.green:
            self.green_count += 1
            if self.green_count >= C.GREEN_CONFIRM:
                self.red_state = False
        else:
            self.green_count = 0
        if (self.red_state and self.stop_s is not None and self.trigger_t is None
                and self.stop_s - (self.s + C.FRONT_X) <= C.SIGNAL_TRIGGER_DISTANCE):
            self.trigger_t = t      # 신호는 앞 범퍼가 정지선 15m 안에 든 뒤 3초에 초록이 된다(spec 8절)
        if self.red_state and t - self.red_last > C.RED_MEMORY:
            # 패널을 놓쳤다. 정지선 가까이에서는 옆 트럭이 패널을 가린 것일 수 있다: 초록이 될 시각까지 기다린다
            # (2026-12-12 seed 6000006, 6000027: 가려진 1.5초 뒤 출발해 신호 위반)
            if self.trigger_t is None or t >= self.trigger_t + C.SIGNAL_GREEN_DELAY:
                self.red_state = False
        if view.stop_line_s is not None:
            s_line = self.s + view.stop_line_s
            previous = self._line_candidate
            count = previous[1] + 1 if previous and abs(previous[0] - s_line) < 1.5 else 1
            self._line_candidate = (s_line, count)
            if count >= C.STOP_LINE_CONFIRM and (self.light_red or view.red):
                self.stop_s = s_line
        else:
            self._line_candidate = None
        if self.stop_s is not None and self.s + C.FRONT_X > self.stop_s + 3.0:
            self.stop_s = None                              # 정지선을 지났다
            self.trigger_t = None
        if not self.light_red:
            self.panel_line_s = None
            self.red_wait = 0.0
        elif self.speed < 0.5:
            self.red_wait += self.dt                        # 빨간불에 서 있은 시간(다가가는 동안은 유지)

    def trigger_time(self):
        """앞 범퍼가 정지선 15m 안에 든 시각을 가장 최근 정지선 추정으로 다시 계산한다(정지선을 늦게·가까이서
        처음 봐 첫 추정이 0.16초 이르게 나왔다, seed 7000001). 주행 거리 기록으로 그 거리를 지난 시각을 찾는다"""
        if self.stop_s is None:
            return self.trigger_t
        target = self.stop_s - C.SIGNAL_TRIGGER_DISTANCE - C.FRONT_X
        hist = getattr(self, "_s_hist", [])
        if not hist or hist[-1][1] < target:
            return None
        if hist[0][1] >= target:
            return self.trigger_t
        for (t0, s0), (t1, s1) in zip(hist[:-1], hist[1:]):
            if s0 < target <= s1:
                return t0 + (t1 - t0) * (target - s0) / max(s1 - s0, 1e-9)
        return self.trigger_t

    def stop_distance(self):
        """앞 범퍼에서 정지선까지(m). 확인한 정지선이 없으면 패널로 어림한 가장 가까운 값. 모르면 None."""
        line = self.stop_s if self.stop_s is not None else self.panel_line_s
        return None if line is None else line - (self.s + C.FRONT_X)
