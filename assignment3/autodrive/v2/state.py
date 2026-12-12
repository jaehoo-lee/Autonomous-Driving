"""③' 상태 추정 v2 (설계 3절): 내 차 도로 좌표, 차량 트랙(자동차 운동·오토바이 예측), 신호.

모든 위치는 도로 좌표 (s, d)다. 내 차 s는 도로 중심선 기준으로 적분한다(ds = v·cosψ/(1 − κd)·dt).
차량 위치는 관측한 순간의 내 s + 관측 s로 저장하므로 두 값이 같은 좌표다(설계 3.1).
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import config as C


@dataclass
class EgoState:
    s: float            # 도로 중심선 기준 누적 거리
    d: float            # 중심선에서 오른쪽 + 횡위치
    psi: float          # 도로 방향 대비 차체 방향(오른쪽 +)
    v: float            # m/s
    kappa: float        # 내 위치 도로 곡률(오른쪽 +)
    width: float        # 차로 폭 W = 도로 반폭
    t: float
    steer: float = 0.0  # 측정 조향각(명령 단위 도)


@dataclass
class SignalState:
    red: bool = False
    stop_s: Optional[float] = None      # 정지선(띠 가운데)의 도로 s
    t_trigger: Optional[float] = None   # 앞 범퍼가 정지선 15m 안에 처음 든 시각

    @property
    def t_green(self):
        return None if self.t_trigger is None else self.t_trigger + C.GREEN_WAIT


def signed_kappa(road, s=0.0):
    """RoadModel 중심선의 부호 있는 곡률(오른쪽 +) at s."""
    tan = road.tan
    if len(tan) < 3:
        return 0.0
    theta = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
    k = np.diff(theta) / ((road.seg_len[:-1] + road.seg_len[1:]) / 2)
    k = np.convolve(k, np.ones(3) / 3, mode="same")
    return float(np.interp(s, road.s[1:-1], k))


# ====================== 상태 추정기 (인식 → 도로 좌표 상태) ======================

def vehicle_class(span, height):
    """잰 높이와 보인 횡범위(폭)로 가린 차종: 'moto', 'car', 'big'. 모르면 큰 쪽.
    높이를 먼저 본다: 큰 차는 조각만 보이면 폭이 좁아 v07 규칙(폭 먼저)으로는 오토바이가 됐다
    (32맵: 화물 트럭 관측의 17%, 관광버스 44%). 높이는 트럭 3.1~3.4, 버스 3.2~4.1, 트레일러 3.9~4.3, 승용 1.4~2.1, 오토바이 1.2~1.5m로 잡힌다."""
    if height is not None and height >= C.CAR_HEIGHT:
        return "big"
    if span is not None and span < C.MOTO_SPAN:
        return "moto"
    if height is None:
        return "car" if span is not None and span < C.CAR_SPAN else "big"
    return "car"


_LENGTH = {"moto": C.LENGTH_MOTO, "car": C.LENGTH_CAR, "big": C.LENGTH_TRAILER}
_OVERHANG = {"moto": C.OVERHANG_MOTO, "car": C.OVERHANG_CAR, "big": C.OVERHANG_BIG}
_WIDTH = {"moto": C.WIDTH_MOTO, "car": C.WIDTH_CAR, "big": C.WIDTH_BIG}


class Track:
    """기억한 차량 한 대. s_rear는 바닥 접점(뒷바퀴)의 도로 s, d_min·d_max는 보인 횡범위.
    predict(times)는 계획기가 쓰는 시간별 (뒷면 s, 앞면 s, 횡 하한, 횡 상한)이다(정답 실험대 GTTrack과 같은 꼴)."""

    def __init__(self, track_id, s_rear, d_min, d_max, t):
        self.id = track_id
        self.s_rear, self.d_min, self.d_max = s_rear, d_min, d_max
        self.last_seen, self.seen = t, 0
        self.spans, self.heights = [d_max - d_min], []
        self.jumps = 0
        self.age = 0.0
        self.hist = []                 # (t, 횡중심) 전체가 보인 관측
        self.vd = 0.0                  # 횡속도(오른쪽 +)
        # 예측 문맥(추정기가 매 프레임 채운다)
        self.t_now, self.d_ego, self.kappa, self.lane_w = t, 0.0, 0.0, 4.3

    @property
    def span(self):
        return sorted(self.spans)[len(self.spans) // 2] if self.spans else None

    @property
    def height(self):
        return sorted(self.heights)[len(self.heights) // 2] if self.heights else None

    @property
    def kind(self):
        return vehicle_class(self.span, self.height)

    vehicle_type = kind

    @property
    def length(self):
        kind = self.kind
        if kind == "big":
            h = self.height
            if h is None and C.BIG_UNKNOWN_LEN:
                return C.LENGTH_BIG
            return C.LENGTH_TRAILER if h is None or h >= C.TRAILER_HEIGHT else C.LENGTH_BIG
        return _LENGTH[kind]

    @property
    def s_back(self):
        return self.s_rear - _OVERHANG[self.kind]

    @property
    def s_front(self):
        return (self.s_back if C.LENGTH_FROM_BACK else self.s_rear) + self.length

    def box(self):
        """충돌 횡범위(v07 box와 같음): 보인 범위가 차종 폭보다 좁으면 넓힌다. 큰 차는 먼 쪽으로."""
        lo, hi = self.d_min, self.d_max
        extra = max(0.0, _WIDTH[self.kind] - (hi - lo))
        center = (lo + hi) / 2
        if self.kind == "big" and center > self.d_ego + 0.5:
            hi += extra
        elif self.kind == "big" and center < self.d_ego - 0.5:
            lo -= extra
        else:
            lo, hi = lo - extra / 2, hi + extra / 2
        return lo, hi

    def predict(self, times):
        times = np.asarray(times, dtype=float)
        tau = np.maximum(times - self.t_now, 0.0)
        kind = self.kind
        rear = self.s_back + C.OBJ_SPEED * tau
        front = self.s_front + C.OBJ_SPEED * tau
        lo0, hi0 = self.box()
        if kind == "moto":
            # 오토바이: 보인 횡범위 + 횡속도로 옮긴 몫(목표 차로 중심까지) + 반대 차로 쪽 기습 변경 몫 + 못 본 시간만큼 넓힘
            w = self.lane_w
            center = (lo0 + hi0) / 2
            vd = self.vd
            shift = vd * tau
            if vd > 0:
                shift = np.minimum(shift, max(w / 2 + C.MOTO_TARGET_PAD - center, 0.0))
            elif vd < 0:
                shift = np.maximum(shift, min(-w / 2 - C.MOTO_TARGET_PAD - center, 0.0))
            grow = min(C.MOTO_GROW * self.age, C.MOTO_GROW_MAX) + C.MOTO_WOBBLE
            sudden = np.minimum(C.MOTO_SUDDEN * tau, C.MOTO_SUDDEN_MAX)
            toward_center = -1.0 if center > 0 else 1.0      # 변경은 늘 반대 차로로 간다
            lo = lo0 + np.minimum(shift, 0.0) - grow - (sudden if toward_center < 0 else 0.0)
            hi = hi0 + np.maximum(shift, 0.0) + grow + (sudden if toward_center > 0 else 0.0)
            lo = np.maximum(lo, -w - 0.5)
            hi = np.minimum(hi, w + 0.5)
        else:
            lo = np.full_like(tau, lo0)
            hi = np.full_like(tau, hi0)
            if C.CAR_BULGE:
                k = self.kappa
                half = self.length / 2
                bulge = k / max(1.0 - k * (lo0 + hi0) / 2, 0.3) * half * half / 2
                lo = lo - max(bulge, 0.0)
                hi = hi + max(-bulge, 0.0)
        return rear, front, lo, hi

    def now(self, t):
        sr, sf, lo, hi = self.predict(np.array([t]))
        return float(sr[0]), float(sf[0]), float(lo[0]), float(hi[0])


class StateEstimator:
    """설계 3절. 내 차 s는 도로 중심선 기준으로 적분하고, 차량은 관측 순간의 내 s + 관측 s로 저장한다.
    연결·지우기·신호 기억은 v07 world.py를 옮겨 왔다(같은 조건에서 검증된 동작)."""

    def __init__(self):
        self.s = 0.0
        self.t = None
        self.dt = 0.0
        self.speed = 0.0
        self.tracks = []
        self._next_id = 0
        self.signal = SignalState()
        self.red_last = -math.inf
        self.green_count = 0
        self.panel_line_s = None
        self._line_candidate = None
        self.line_s = None             # 확인한 정지선 가까운 끝의 도로 s
        self.kappa = 0.0
        self.ratio = 1.0
        self.road = None
        self.d_raw = self.psi_raw = 0.0
        self.kmem = np.zeros(C.KMEM_BINS)                 # 도로 s(1m 칸)별 부호 있는 곡률 기억
        self.kmem_key = np.full(C.KMEM_BINS, -10 ** 9, dtype=np.int64)

    # ---------- 내 차 근처 중심선 다시 만들기 ----------
    @staticmethod
    def node_kappa(road):
        """중심선 마디(1m)의 부호 있는 곡률(오른쪽 +), KMEM_SMOOTH 마디 평균. 반환 (s, κ).
        signed_kappa_grid(삼각 창 12m)는 곡선을 앞뒤 직선으로 번지게 해서 기억에는 쓰지 않는다."""
        theta = np.unwrap(np.arctan2(road.tan[:, 1], road.tan[:, 0]))
        if len(theta) < 3:
            return np.zeros(1), np.zeros(1)
        k = np.diff(theta) / ((road.seg_len[:-1] + road.seg_len[1:]) / 2)
        n = C.KMEM_SMOOTH
        if n > 1 and len(k) > n:
            k = np.convolve(k, np.ones(n) / n, mode="same")
        return road.s[1:-1], k

    def _remember_kappa(self, road, s_lo, s_hi):
        ks, k = self.node_kappa(road)
        for q in np.arange(math.ceil(s_lo), math.floor(s_hi) + 1e-9, 1.0):
            b = int(math.floor(self.s + q))
            j = b % C.KMEM_BINS
            kq = float(np.interp(q + 0.5, ks, k))
            if self.kmem_key[j] == b:
                self.kmem[j] += C.KMEM_ALPHA * (kq - self.kmem[j])
            else:
                self.kmem_key[j], self.kmem[j] = b, kq

    def _road_fix(self, road, kgrid):
        """카메라가 못 보는 내 차 근처(s < s_r) 중심선은 SceneParser가 이전 중심선을 내 차 움직임만큼 옮기고 매 프레임
        매끄럽게 펴서 채운다: 느린 곡선에서 1m·15도까지 틀어진다(v2_log 단계 2). 보이는 첫 자리 s_r의 점·방향에서
        그 구간이 보였을 때 기억한 곡률로 거꾸로 적분해 다시 만든다(오도메트리 회전을 쓰지 않는다)."""
        from ..perception.scene import RoadModel
        if not road.valid or len(road.samples) < 3:
            return road
        ss, _ = road.project(road.samples[:, 0], road.samples[:, 1])
        s_r = min(max(float(ss.min()) + C.HIDDEN_PAD, C.HIDDEN_S_MIN), C.HIDDEN_S_MAX)
        if s_r > road.s_visible - 3.0:
            return road
        self._remember_kappa(road, max(s_r, C.KMEM_OBS[0]), min(C.KMEM_OBS[1], road.s_visible))
        ks, kn = self.node_kappa(road)
        x, y = road.point(s_r)
        i = int(np.clip(np.searchsorted(road.s, s_r) - 1, 0, len(road.tan) - 1))
        th = math.atan2(road.tan[i, 1], road.tan[i, 0])
        h = C.HIDDEN_STEP
        back = [(x, y)]
        s = s_r
        while s > -C.HIDDEN_BACK:
            b = int(math.floor(self.s + s - h / 2))
            j = b % C.KMEM_BINS
            k = self.kmem[j] if self.kmem_key[j] == b else float(np.interp(s - h / 2, ks, kn))
            mid = th - k * h / 2
            x, y = x - h * math.cos(mid), y - h * math.sin(mid)
            th -= k * h
            s -= h
            back.append((x, y))
        ahead = road.pts[road.s > s_r + 0.5]
        pts = np.concatenate([np.array(back[::-1]), ahead], 0)
        fixed = RoadModel(True, road.width, pts, road.s_visible, road.samples)
        self.fix_info = (round(s_r, 1), round(math.degrees(math.atan2(road.tan[i, 1], road.tan[i, 0])), 1),
                         [round(float(self.kmem[int(math.floor(self.s + q)) % C.KMEM_BINS]), 3)
                          if self.kmem_key[int(math.floor(self.s + q)) % C.KMEM_BINS] == int(math.floor(self.s + q)) else None
                          for q in (0.5, 2.5, 4.5)])
        return fixed

    @staticmethod
    def _reproject(vehicles, road):
        from dataclasses import replace
        out = []
        for v in vehicles:
            if v.xs is None or len(v.xs) == 0:
                out.append(v)
                continue
            ss, ds = road.project(v.xs, v.ys)
            out.append(replace(v, s_near=float(ss.min()), s_far=float(ss.max()), d_min=float(ds.min()),
                               d_max=float(ds.max()), ss=ss, ds=ds))
        return out

    # ---------- 한 프레임 ----------
    def update(self, t, speed, steer_deg, scene):
        from .plan import signed_kappa_grid
        road = scene.road
        self.dt = 0.0 if self.t is None else min(max(t - self.t, 0.0), 0.2)
        self.t = t
        self.speed = speed
        self.s += speed * self.ratio * self.dt            # 지난 프레임 비율로 적분(근처 중심선 기억이 이 s를 쓴다)
        self.d_raw, self.psi_raw = float(road.offset), float(road.heading)
        kgrid = signed_kappa_grid(road)
        vehicles = scene.vehicles
        if C.PH_FILTER:                                   # 도로 밖 유령(떠 있는 차체 조각이 먼 바닥으로 잡힘)
            edge = float(road.width) - C.PH_IN
            vehicles = [v for v in vehicles if v.d_max >= -edge and v.d_min <= edge]
        if C.HIDDEN_FIX:
            fixed = self._road_fix(road, kgrid)
            if fixed is not road:
                road = fixed
                kgrid = signed_kappa_grid(road)
                vehicles = self._reproject(vehicles, road)
        self.road = road
        self.kappa = float(kgrid[0])
        d, psi = float(road.offset), float(road.heading)
        ratio = math.cos(psi) / max(1.0 - self.kappa * d, 0.3)
        self.ratio = min(max(ratio, C.S_RATIO_MIN), C.S_RATIO_MAX)
        for tr in self.tracks:
            tr.s_rear += C.OBJ_SPEED * self.dt
            tr.age = t - tr.last_seen
        self._associate(vehicles, t)
        self._prune(t, road)
        if C.PH_FILTER:
            edge = float(road.width) - C.PH_IN
            self.tracks = [tr for tr in self.tracks if tr.d_max >= -edge and tr.d_min <= edge]
        if C.LOW_H > 0:
            self.tracks = [tr for tr in self.tracks if tr.height is None or tr.height >= C.LOW_H]
        self._signal_update(scene.signal, t)
        from .plan import S_GRID
        for tr in self.tracks:
            tr.t_now, tr.d_ego, tr.lane_w = t, d, float(road.width)
            rel = (tr.s_rear + tr.s_front) / 2 - self.s
            tr.kappa = float(np.interp(rel, S_GRID, kgrid)) if 0.0 <= rel <= S_GRID[-1] else self.kappa
        ego = EgoState(self.s, d, psi, speed, self.kappa, float(road.width), t, steer_deg)
        return ego, self.tracks, self.signal

    # ---------- 차량 ----------
    @staticmethod
    def _full(vehicle):
        span = vehicle.d_max - vehicle.d_min
        return not (vehicle.touches_side or vehicle.touches_bottom) and C.VEH_MIN_SPAN <= span < C.VEH_MAX_SPAN

    def _associate(self, vehicles, t):
        assigned, unmatched = {}, []
        for vehicle in sorted(vehicles, key=lambda v: v.s_near):
            s_near, s_far = self.s + vehicle.s_near, self.s + vehicle.s_far
            best, best_gap = None, C.TRACK_GATE
            for tr in self.tracks:
                gap = max(0.0, tr.s_rear - s_far, s_near - tr.s_front)
                if gap < best_gap:
                    best, best_gap = tr, gap
            if best is None:
                unmatched.append(vehicle)
            else:
                assigned.setdefault(best.id, []).append(vehicle)
        for tr in self.tracks:
            if tr.id in assigned:
                self._update_track(tr, assigned[tr.id], t)
        groups = []
        for vehicle in unmatched:
            if groups and vehicle.s_near - groups[-1][-1].s_far < C.TRACK_GATE:
                groups[-1].append(vehicle)
            else:
                groups.append([vehicle])
        for group in groups:
            full = [v for v in group if self._full(v)]
            if not full or min(v.s_near for v in full) < 3.0:
                continue
            tr = Track(self._next_id, self.s + min(v.s_near for v in full),
                       min(v.d_min for v in full), max(v.d_max for v in full), t)
            self._next_id += 1
            self._update_track(tr, group, t)
            self.tracks.append(tr)

    def _update_track(self, tr, group, t):
        tr.seen += 1
        tr.last_seen = t
        tr.age = 0.0
        if any(v.touches_side or v.touches_bottom for v in group):
            return
        for v in group:
            if v.height is not None and C.HEIGHT_RANGE[0] <= v.s_near - C.CAM_X <= C.HEIGHT_RANGE[1]:
                tr.heights = (tr.heights + [v.height])[-15:]
        full = [v for v in group if self._full(v)]
        if not full:
            return
        s_rear = self.s + min(v.s_near for v in full)
        if tr.seen > 5 and abs(s_rear - tr.s_rear) > C.TRACK_JUMP:
            tr.jumps += 1
            if tr.jumps < C.TRACK_JUMP_ACCEPT:
                return
        tr.jumps = 0
        tr.s_rear = s_rear
        tr.d_min = min(v.d_min for v in full)
        tr.d_max = max(v.d_max for v in full)
        tr.spans = (tr.spans + [tr.d_max - tr.d_min])[-5:]
        tr.hist = [h for h in tr.hist if t - h[0] <= C.MOTO_FIT_T]
        if not C.VD_RANGE or s_rear - self.s < C.VD_RANGE:
            tr.hist.append((t, (tr.d_min + tr.d_max) / 2))
        tr.vd = self._lateral_speed(tr.hist)

    @staticmethod
    def _lateral_speed(hist):
        if len(hist) < C.MOTO_FIT_MIN:
            return 0.0
        ts = np.array([h[0] for h in hist])
        ds = np.array([h[1] for h in hist])
        if ts[-1] - ts[0] < C.VD_SPAN:
            return 0.0
        tm = ts - ts.mean()
        vd = float((tm * (ds - ds.mean())).sum() / max((tm * tm).sum(), 1e-9))
        if abs(vd) < C.MOTO_VD_DEAD:
            return 0.0
        return max(min(vd, C.MOTO_VD_MAX), -C.MOTO_VD_MAX)

    def _should_see(self, tr, road):
        s = tr.s_rear - self.s
        if s - C.CAM_X < 3.0:
            return False
        d_ego = road.offset
        lateral = 0.0 if tr.d_min <= d_ego <= tr.d_max else min(abs(tr.d_min - d_ego), abs(tr.d_max - d_ego))
        return lateral < 0.8 * (s - C.CAM_X) * C.TAN_HALF_FOV

    def _prune(self, t, road):
        rear_bumper = self.s + C.REAR_X
        kept = []
        for tr in sorted(self.tracks, key=lambda x: x.s_rear):
            if tr.s_front + C.LONG_MARGIN < rear_bumper:
                continue
            if t - tr.last_seen > C.TRACK_LOST_TIME and self._should_see(tr, road):
                continue
            if kept and tr.s_rear < kept[-1].s_front:
                other = kept[-1]
                keep = tr if tr.seen > other.seen else other
                keep.s_rear = min(other.s_rear, tr.s_rear)
                keep.heights = (other.heights + tr.heights)[-15:]
                kept[-1] = keep
                continue
            kept.append(tr)
        self.tracks = kept

    # ---------- 신호 (v07 world.py, 결과를 SignalState로) ----------
    def _signal_update(self, view, t):
        sig = self.signal
        if view.red:
            self.red_last = t
            sig.red = True
            self.green_count = 0
            distance = view.panel_distance()
            self.panel_line_s = self.s + C.CAM_X + distance - C.PANEL_TO_LINE_MAX
        elif view.green:
            self.green_count += 1
            if self.green_count >= C.GREEN_CONFIRM:
                sig.red = False
        else:
            self.green_count = 0
        if view.stop_line_s is not None:
            s_line = self.s + view.stop_line_s
            previous = self._line_candidate
            count = previous[1] + 1 if previous and abs(previous[0] - s_line) < 1.5 else 1
            self._line_candidate = (s_line, count)
            if count >= C.STOP_LINE_CONFIRM and (sig.red or view.red):
                self.line_s = s_line
        else:
            self._line_candidate = None
        line_mid = None if self.line_s is None else self.line_s + C.STOP_WIDTH / 2
        if (sig.red and line_mid is not None and sig.t_trigger is None
                and line_mid - (self.s + C.FRONT_X) <= C.SIGNAL_ZONE):
            sig.t_trigger = t
        if sig.red and t - self.red_last > C.RED_MEMORY:
            if sig.t_trigger is None or t >= sig.t_trigger + C.SIGNAL_GREEN_DELAY:
                sig.red = False
        if line_mid is not None and self.s + C.FRONT_X > line_mid + 3.0:
            self.line_s = None
            line_mid = None
            sig.t_trigger = None
        if not sig.red:
            self.panel_line_s = None
        # 계획기에 줄 정지선: 확인한 띠 가운데, 없으면 패널로 어림한 가장 가까운 경우
        sig.stop_s = line_mid if line_mid is not None else (self.panel_line_s if sig.red else None)

    def stop_distance(self):
        return None if self.signal.stop_s is None else self.signal.stop_s - (self.s + C.FRONT_X)
