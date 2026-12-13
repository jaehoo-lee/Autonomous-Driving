"""② 장면 해석: SegNet 클래스 지도 → 도로 중심선, 차량, 신호 (전략 4.3절).

도로 (원형 주사)
- 카메라를 중심으로 반지름 3.5~32m 원을 그리고, 원 위에서 도로 면(노면·흰 표시·정지선·출발선, 그 위 차량 포함)이
  이어진 호를 찾는다. 띠 모양 도로를 가로지르는 호의 가운데는 도로 중심선 위에 있다.
  급커브에서 도로가 화면을 옆으로 가로질러도 원은 도로를 가로지르므로 중심선을 잃지 않는다.
  (처음에는 행마다 좌우 끝을 재서 y = a + bx + cx²로 맞췄는데, 급커브에서 덜 꺾인 선이 나와 차가 바깥으로 밀렸다.)
- 호의 한쪽 끝이 화면 밖이거나 차량에 가려졌으면 남은 끝과 차로 폭 W로 가운데를 복원한다.
- 중심선은 1m 간격 꺾은선이다. 이전 프레임 중심선을 내 차 움직임(속도·조향, 자전거 모형)만큼 옮긴 것을 기준으로,
  이번 중심점과 매끄러움(2차 차분)을 함께 최소제곱으로 맞춘다. 카메라가 못 보는 내 차 바로 앞(약 3.5m 안)과 뒤는
  이전에 본 중심선이 채운다. (중심점만으로 맞추고 가까운 쪽을 늘였더니 급커브·차량 뒤에서 방향이 30~50° 틀렸다.)
  s는 내 차 위치(0)부터 중심선을 따라 잰 거리, d는 중심선에서 오른쪽(+)으로 잰 횡위치다.

차량: 열마다 차량 픽셀의 가장 아래 행(바닥 접점)을 지면 좌표로 바꾸고, 이어진 열을 한 대로 묶어 (s, d)로 바꾼다.
신호: 패널 색 픽셀 수(멀리서도 보인다, 크기로 거리 추정)와 도로를 가로지르는 정지선의 가장 가까운 행.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .. import config as C
from .. import geometry as G

_COLS = np.arange(C.IMAGE_W)
_ROWS = np.arange(C.IMAGE_H)


def _polar_lut():
    """원형 주사 표: 반지름 × 각도 → 픽셀(없으면 화면 밖)."""
    radius = C.SCAN_RADII[:, None]
    angle = C.SCAN_ANGLES[None, :]
    x_cam, y = radius * np.cos(angle), radius * np.sin(angle)
    u, v = G.ground_to_pixel(x_cam + C.CAM_X, y)
    inside = (u >= 0) & (u < C.IMAGE_W) & (v >= 0) & (v < C.IMAGE_H)
    return np.clip(u.astype(int), 0, C.IMAGE_W - 1), np.clip(v.astype(int), 0, C.IMAGE_H - 1), inside


_SCAN_U, _SCAN_V, _SCAN_IN = _polar_lut()
_ANGLE_STEP = float(C.SCAN_ANGLES[1] - C.SCAN_ANGLES[0])


class RoadModel:
    """도로 중심선 꺾은선과 도로 좌표(s, d) 변환. 꺾은선 양 끝 너머는 직선으로 이어진다고 본다."""

    def __init__(self, valid, width, points=None, s_visible=0.0, samples=None):
        self.valid = valid
        self.width = width
        self.s_visible = s_visible           # 중심점이 실제로 보인 가장 먼 s
        self.samples = samples if samples is not None else np.zeros((0, 2))
        if points is None:                   # 처음: 출발선은 직선 도로 가운데에 있다
            xs = np.arange(-C.GRID_BACK, 45.0, C.GRID_STEP)
            points = np.stack([xs, np.zeros_like(xs)], 1)
        self.pts = points
        seg = np.diff(points, axis=0)
        self.seg_len = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-6)
        self.tan = seg / self.seg_len[:, None]
        s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        s_ego, d_ego = self._project_raw(np.zeros(1), np.zeros(1), s)
        self.s = s - s_ego[0]
        self.offset = float(d_ego[0])        # 도로 중심선 기준 내 차(차체 중심) 횡위치 d
        i = int(np.clip(np.searchsorted(self.s, 0.0) - 1, 0, len(self.tan) - 1))
        self.heading = -math.atan2(self.tan[i, 1], self.tan[i, 0])   # 도로 방향 대비 차체 방향(오른쪽 +)
        theta = np.unwrap(np.arctan2(self.tan[:, 1], self.tan[:, 0]))
        if len(theta) >= 3:
            kappa = np.diff(theta) / ((self.seg_len[:-1] + self.seg_len[1:]) / 2)
            self.kappa_sgn = np.convolve(kappa, np.ones(5) / 5, mode="same")   # 오른쪽으로 굽으면 +
            self.kappa = np.abs(self.kappa_sgn)
            self.kappa_s = self.s[1:-1]
        else:
            self.kappa, self.kappa_s = np.zeros(1), np.zeros(1)
            self.kappa_sgn = np.zeros(1)

    def _project_raw(self, xs, ys, s_nodes):
        q = np.stack([np.atleast_1d(np.asarray(xs, float)), np.atleast_1d(np.asarray(ys, float))], 1)[:, None, :]
        a = self.pts[None, :-1, :]
        rel = q - a
        lo = np.zeros(len(self.seg_len))
        hi = self.seg_len.copy()
        lo[0], hi[-1] = -np.inf, np.inf                  # 양 끝 구간은 직선으로 늘인다
        along = np.clip((rel * self.tan[None]).sum(-1), lo[None], hi[None])
        foot = a + along[..., None] * self.tan[None]
        dist = np.hypot(*(q - foot).transpose(2, 0, 1))
        best = np.argmin(dist, axis=1)
        idx = np.arange(len(best))
        t = self.tan[best]
        r = q[idx, 0] - self.pts[best]
        d = r[:, 0] * -t[:, 1] + r[:, 1] * t[:, 0]       # 오른쪽 법선 (-ty, tx)
        return s_nodes[best] + along[idx, best], d

    def project(self, xs, ys):
        """차체 좌표 점들 → (s, d)."""
        return self._project_raw(xs, ys, self.s)

    def points(self, s, d=0.0):
        """도로 좌표 (s, d) 배열 → 차체 좌표 (N, 2)."""
        s = np.atleast_1d(np.asarray(s, float))
        i = np.clip(np.searchsorted(self.s, s) - 1, 0, len(self.tan) - 1)
        t = self.tan[i]
        base = self.pts[i] + (s - self.s[i])[:, None] * t
        d = np.broadcast_to(np.asarray(d, float), s.shape)
        return np.stack([base[:, 0] - d * t[:, 1], base[:, 1] + d * t[:, 0]], 1)

    def point(self, s, d=0.0):
        """도로 좌표 (s, d) → 차체 좌표 (x, y)."""
        x, y = self.points(s, d)[0]
        return float(x), float(y)

    def curvature_max(self, s0, s1):
        """s0~s1 구간 중심선 곡률 절댓값의 최대(1/m, 5마디 평균)."""
        use = (self.kappa_s >= s0) & (self.kappa_s <= s1)
        return float(self.kappa[use].max()) if use.any() else 0.0

    def moved(self, dx, dy, dpsi, valid):
        """내 차가 (dx, dy) 옮기고 dpsi(오른쪽 +) 돌았을 때 새 차체 좌표로 본 같은 중심선."""
        c, s = math.cos(dpsi), math.sin(dpsi)
        rel = self.pts - np.array([dx, dy])
        pts = np.stack([rel[:, 0] * c + rel[:, 1] * s, -rel[:, 0] * s + rel[:, 1] * c], 1)
        return RoadModel(valid, self.width, pts, self.s_visible - math.hypot(dx, dy))


def _contact_rows(b, window=2):
    """차량 열마다의 바닥 행 b(클수록 가깝다)로 지면에 닿는 바닥선을 만든다.
    바퀴만 지면에 닿고 바퀴 사이 밑면·범퍼·오토바이 차체 옆은 떠 있어 바닥이 실제보다 멀게 잡힌다
    (정답 비교: 오토바이 옆면 +0.37m, 트럭 +1~2m). 바닥 행의 위 볼록 껍질 꼭짓점 중 이웃보다 낮은(행이 큰) 곳을
    접점(바퀴)으로 보고, 접점 사이는 직선(지면 직선은 화면에서도 직선), 바깥은 끝 접점 값으로 편다(뒷면은 수평).
    관측보다 멀게 두지는 않는다. 접점이 없으면 가장 가까운 바닥 행으로 편다."""
    n = len(b)
    if n < 3:
        return np.full(n, b.max())
    hull = []
    for i in range(n):
        while len(hull) >= 2 and (b[hull[-1]] - b[hull[-2]]) * (i - hull[-2]) <= (b[i] - b[hull[-2]]) * (hull[-1] - hull[-2]):
            hull.pop()
        hull.append(i)
    contacts = [i for i in hull
                if b[i] >= b[max(0, i - window):i + window + 1].max()]
    if not contacts:
        return np.full(n, b.max())
    ground = np.interp(np.arange(n), contacts, b[contacts])
    return np.maximum(ground, b)


@dataclass
class Vehicle:
    s_near: float             # 보이는 바닥선의 도로 좌표 s 범위
    s_far: float
    d_min: float              # 도로 중심선 기준 횡범위
    d_max: float
    touches_side: bool        # 화면 왼쪽·오른쪽 끝에 걸림(뒷면이 화면 밖일 수 있다)
    touches_bottom: bool      # 화면 맨 아래에 걸림(아주 가깝다)
    height: Optional[float] = None   # 바닥 접점 거리와 맨 위 행으로 잰 높이(m). 위가 화면 밖이면 하한
    ss: np.ndarray = field(repr=False, default=None)
    ds: np.ndarray = field(repr=False, default=None)
    xs: np.ndarray = field(repr=False, default=None)
    ys: np.ndarray = field(repr=False, default=None)

    @property
    def side(self):
        return 1 if (self.d_min + self.d_max) > 0 else -1


@dataclass
class SignalView:
    red_pixels: int
    green_pixels: int
    stop_line_s: Optional[float]   # 정지선 가까운 끝의 s(차체 중심 기준). 못 보면 None

    @property
    def red(self):
        return self.red_pixels >= C.SIGNAL_PIXELS

    @property
    def green(self):
        return self.green_pixels >= C.SIGNAL_PIXELS

    def panel_distance(self):
        """빨간 패널 픽셀 수로 어림한 카메라~패널 거리(m). 패널 1.4 × 1.0m(전략 4.3절)."""
        if not self.red:
            return None
        return math.sqrt(C.CAM_FOCAL ** 2 * 1.4 * 1.0 / self.red_pixels)


@dataclass
class Scene:
    road: RoadModel
    vehicles: List[Vehicle]
    signal: SignalView


class SceneParser:
    def __init__(self):
        self.width = C.WIDTH_INIT
        self.road_like = np.zeros(16, bool)
        self.road_like[list(C.ROAD_LIKE)] = True
        self.road_or_vehicle = self.road_like.copy()
        self.road_or_vehicle[C.C_VEHICLE] = True
        self.prediction = np.zeros(len(C.SCAN_RADII))        # 반지름마다 중심선이 있을 것 같은 각도
        self.previous: Optional[RoadModel] = None
        self.lost_time = 0.0
        self.lost_distance = 0.0
        self.flip_count = 0
        self.last_edges, self.last_scene, self.last_road, self.last_vehicles = [], None, None, []

    # ---------- 도로 ----------
    def _scan(self, labels, prior):
        """원형 주사: 반지름마다 도로 중심점 하나(못 찾으면 없음). 반환 (중심점, 가중치, 양 끝 쌍).
        기본(v04): 양 끝이 보이면 호의 가운데 각도, 한 끝만 보이면 그 끝에서 원을 따라 W만큼 안쪽.
        커브에서 원이 도로를 비스듬히 가로지르면 중심에 못 미쳐 0.3~1.5m 바깥으로 치우친다(seed 6000005).
        C.SCAN_EDGE_NORMAL: 양 끝 현의 가운데 / 한 끝 + 이전 중심선(prior) 법선 방향 W. 더 정확하지만 128맵 합계는
        나아지지 않았다(config 실험 스위치 참고)."""
        cls = labels[_SCAN_V, _SCAN_U]
        # 상태: -1 화면 밖, 0 도로 아님, 1 도로, 2 차량(그 뒤 도로 끝은 가려져 모른다)
        state = np.where(_SCAN_IN, np.where(cls == C.C_VEHICLE, 2, self.road_like[cls].astype(np.int8)), -1)
        centers, weights, edges, pairs, singles = [], [], [], [], []
        kinds = []      # 진단: 0 양 끝, 1 한 끝(원 따라), 2 가운데 점선, 3 한 끝(법선)
        width = self.width
        # 기대한 각도에서 이만큼 넘게 떨어진 호는 버린다. C.SCAN_GATE_LOST_OPEN: 도로를 잃은 뒤에는 기대(이전 중심선)부터
        # 틀렸을 수 있어 버리지 않고 가장 가까운 호를 받는다(seed 7000024)
        gate = 2.5 if self.lost_time < C.ROAD_LOST_TIME or not C.SCAN_GATE_LOST_OPEN else math.inf
        for k, radius in enumerate(C.SCAN_RADII):
            row = state[k]
            road = row >= 1
            if not (row == 1).any():
                continue
            padded = np.concatenate([[False], road, [False]])
            change = np.flatnonzero(np.diff(padded.astype(np.int8)))
            starts, ends = change[0::2], change[1::2] - 1
            target = np.argmin(np.abs(C.SCAN_ANGLES - self.prediction[k]))
            gap = np.maximum(0, np.maximum(starts - target, target - ends))
            j = int(np.argmin(gap))
            if gap[j] * _ANGLE_STEP * radius > gate:
                continue                                         # 기대한 곳 근처에 도로가 없다
            a, b = starts[j], ends[j]
            last = len(row) - 1
            cut_a = a == 0 or row[a - 1] == -1 or row[a] == 2 or row[min(a + 1, last)] == 2
            cut_b = b == last or row[b + 1] == -1 or row[b] == 2 or row[max(b - 1, 0)] == 2
            phi_a = C.SCAN_ANGLES[a] - _ANGLE_STEP / 2
            phi_b = C.SCAN_ANGLES[b] + _ANGLE_STEP / 2
            pa = (C.CAM_X + radius * math.cos(phi_a), radius * math.sin(phi_a))
            pb = (C.CAM_X + radius * math.cos(phi_b), radius * math.sin(phi_b))
            if not cut_a:
                edges.append((radius, phi_a))
            if not cut_b:
                edges.append((radius, phi_b))
            if not cut_a and not cut_b:
                if radius * (phi_b - phi_a) < 1.3 * width:
                    continue                                     # 너무 좁다: 가려졌거나 오검출
                if C.SCAN_EDGE_NORMAL:
                    centers.append(((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2))
                else:
                    phi = (phi_a + phi_b) / 2
                    centers.append((C.CAM_X + radius * math.cos(phi), radius * math.sin(phi)))
                weights.append(1.0)
                kinds.append(0)
                pairs.append((pa, pb))
            elif not (C.SCAN_EDGE_NORMAL or C.SCAN_SINGLE_NORMAL) and (not cut_a or not cut_b):
                phi = phi_a + width / radius if not cut_a else phi_b - width / radius
                centers.append((C.CAM_X + radius * math.cos(phi), radius * math.sin(phi)))
                weights.append(0.5)
                kinds.append(1)
            elif not cut_a:
                singles.append((pa[0], pa[1], 1.0))             # 왼쪽 끝: 중심은 오른쪽(+d)
            elif not cut_b:
                singles.append((pb[0], pb[1], -1.0))
        if C.MARK_CENTER:
            marks = []
            n = cls.shape[1]
            for k, radius in enumerate(C.SCAN_RADII):
                m = (cls[k] == C.C_MARK) & _SCAN_IN[k]
                if not m.any():
                    continue
                padded = np.concatenate([[False], m, [False]])
                change = np.flatnonzero(np.diff(padded.astype(np.int8)))
                for a, b in zip(change[0::2], change[1::2] - 1):
                    if (b - a + 1) * _ANGLE_STEP * radius > 0.6 or a < 3 or b > n - 4:
                        continue
                    if not (_SCAN_IN[k, a - 3:a].all() and _SCAN_IN[k, b + 1:b + 4].all()):
                        continue
                    if not ((cls[k, a - 3:a] == C.C_ROAD).all() and (cls[k, b + 1:b + 4] == C.C_ROAD).all()):
                        continue
                    phi = (C.SCAN_ANGLES[a] + C.SCAN_ANGLES[b]) / 2
                    marks.append((C.CAM_X + radius * math.cos(phi), radius * math.sin(phi)))
            if marks:
                mk = np.array(marks)
                _, d_mark = prior.project(mk[:, 0], mk[:, 1])
                ok = np.abs(d_mark) < (C.MARK_GATE * width if math.isfinite(gate) else 1.5 * width)
                centers.extend(mk[ok].tolist())
                weights.extend([C.MARK_W] * int(ok.sum()))
                kinds.extend([2] * int(ok.sum()))
        if singles:
            e = np.array(singles)
            s_edge, d_edge = prior.project(e[:, 0], e[:, 1])
            centers.extend(prior.points(s_edge, d_edge + e[:, 2] * width).tolist())
            weights.extend([0.5] * len(singles))
            kinds.extend([3] * len(singles))
        self.last_edges = edges
        self.last_centers, self.last_kinds = np.array(centers).reshape(-1, 2), np.array(kinds)
        return np.array(centers).reshape(-1, 2), np.array(weights), np.array(pairs).reshape(-1, 2, 2)

    def _road(self, labels, motion, dt):
        """이전 중심선(내 차 움직임만큼 옮김)과 이번 중심점을 함께 매끄러운 꺾은선으로 맞춘다.
        카메라가 못 보는 내 차 바로 앞·뒤는 이전 프레임에서 본 중심선이 채운다."""
        prior = RoadModel(False, self.width, s_visible=5.0) if self.previous is None else self.previous.moved(*motion, False)
        prior.width = self.width
        self._speed = math.hypot(motion[0], motion[1]) / dt if dt > 0 else 0.0
        centers, weights, pairs = self._scan(labels, prior)
        model = None
        if len(centers) >= C.FIT_MIN_POINTS:
            ss, ds = prior.project(centers[:, 0], centers[:, 1])
            if self.previous is not None:                       # 이미 본 구간에서 이전 중심선과 너무 먼 점은 버린다
                keep = (ss > prior.s_visible) | (np.abs(ds) < 2.0 + 0.08 * np.maximum(ss, 0.0))
                if keep.sum() >= C.FIT_MIN_POINTS:
                    centers, weights, ss = centers[keep], weights[keep], ss[keep]
            if np.ptp(ss) >= 5.0:
                model = self._fit(prior, centers, weights, ss)
                if C.ROAD_FLIP_GUARD > 0 and self.previous is not None and model is not None and self._flipped(prior, model):
                    # 헤어핀 안에서 앞 6~12m 굽음이 방금 본 것과 반대로 뒤집혔다(한쪽 끝만 보인 중심점이 원을 따라
                    # 잘못 놓인 경우가 많다). 양 끝이 다 보인 중심점만으로 다시 맞추고, 그래도 뒤집히면 이번 관측을 버린다
                    full = weights >= 1.0
                    model = None
                    if full.sum() >= C.FIT_MIN_POINTS and np.ptp(ss[full]) >= 5.0:
                        model = self._fit(prior, centers[full], weights[full], ss[full])
                        if self._flipped(prior, model):
                            model = None
                    if model is None:
                        self.flip_count += 1
        if model is None:
            # 못 본 동안은 이전 중심선을 내 차 움직임만큼 옮겨 쓴다. 그 오차는 시간보다 달린 거리만큼 쌓인다.
            # C.ROAD_LOST_DISTANCE > 0이면 그 거리 안에서는 시간이 지나도 믿는다(실험, seed 7000004·7000024)
            self.lost_time += dt
            self.lost_distance += math.hypot(motion[0], motion[1])
            model = prior
            model.valid = self.previous is not None and (self.lost_time < C.ROAD_LOST_TIME
                                                         or self.lost_distance < C.ROAD_LOST_DISTANCE)
        else:
            self.lost_time = 0.0
            self.lost_distance = 0.0
            self._update_width(model, pairs)
        self._update_prediction(model)
        self.previous = model
        return model

    @staticmethod
    def _flipped(prior, model):
        lo, hi = C.ROAD_FLIP_RANGE
        kp = np.interp(np.arange(lo, hi, 1.0), prior.kappa_s, prior.kappa_sgn)
        km = np.interp(np.arange(lo, hi, 1.0), model.kappa_s, model.kappa_sgn)
        if prior.s_visible < lo:
            return False
        bad = (np.sign(kp) != np.sign(km)) & (np.abs(kp) > C.ROAD_FLIP_GUARD) & (np.abs(km) > C.ROAD_FLIP_GUARD)
        return bool(bad.mean() > 0.5)

    def _fit(self, prior, centers, weights, ss):
        s_hi = min(max(ss.max(), prior.s_visible) + C.GRID_AHEAD, C.GRID_MAX)
        grid = np.arange(-C.GRID_BACK, s_hi + 1e-6, C.GRID_STEP)
        n = len(grid)
        anchor = prior.points(grid)
        mu = np.where(grid <= prior.s_visible, C.PRIOR_WEIGHT, C.PRIOR_WEIGHT_FAR)
        if C.PRIOR_HIDDEN_W < 1.0 and getattr(self, "_speed", 0.0) < C.PRIOR_HIDDEN_V:
            # 카메라가 못 보는 내 차 근처(가장 가까운 중심점보다 앞쪽 안)는 이전 중심선만 붙잡고 있다. 내 회전 추정 오차가
            # 거기 쌓이면 '차가 도로와 나란하다'로 굳어(저속 3~15km/h에서 방향 오차 평균 10°, 55%가 10° 넘음) 보이는
            # 중심점으로 고쳐지지 않는다. 그 구간의 이전 중심선 무게를 낮춰 보이는 도로를 매끄럽게 이어 붙인다
            near = (grid >= -C.PRIOR_HIDDEN_BACK) & (grid < ss.min())
            mu = np.where(near, mu * C.PRIOR_HIDDEN_W, mu)
        second = np.zeros((n - 2, n))
        rows = np.arange(n - 2)
        second[rows, rows], second[rows, rows + 1], second[rows, rows + 2] = 1.0, -2.0, 1.0
        use = np.ones(len(ss), bool)
        for _ in range(2):
            # 매끄러움: 마디 자체의 2차 차분(곧게 펴는 힘, 잡음을 누른다). 매 프레임 걸려 누적되므로 못 보는 급커브가
            # 조금씩 펴진다(느릴수록 프레임이 많아 심하다: seed 6000005 급커브 뒤 6km/h에서 방향 18°, 횡위치 1.8m 오차).
            # C.SMOOTH_HIDDEN_REL: 가장 가까운 중심점보다 가까운 곳(내 차 근처·뒤)은 이전 중심선에 더하는 보정량에만 건다.
            # (전부 보정량에 걸면 잡음이 쌓여 30초쯤에 깨졌다.)
            hidden = grid[1:-1] < (ss[use].min() if C.SMOOTH_HIDDEN_REL else -np.inf)
            rel, ab = second[hidden], second[~hidden]
            base = C.SMOOTH * (ab.T @ ab + rel.T @ rel) + np.diag(mu)
            pos = (ss[use] - grid[0]) / C.GRID_STEP
            i = np.clip(np.floor(pos).astype(int), 0, n - 2)
            f = np.clip(pos - i, 0.0, 1.0)
            design = np.zeros((use.sum(), n))
            design[np.arange(len(i)), i] = 1.0 - f
            design[np.arange(len(i)), i + 1] = f
            w = weights[use]
            matrix = base + design.T @ (design * w[:, None])
            rhs = mu[:, None] * anchor + C.SMOOTH * rel.T @ (rel @ anchor) + design.T @ (centers[use] * w[:, None])
            nodes = np.linalg.solve(matrix, rhs)
            residual = np.full(len(ss), np.inf)
            residual[use] = np.hypot(*(design @ nodes - centers[use]).T)
            keep = residual < C.FIT_OUTLIER
            if keep.all() or keep.sum() < C.FIT_MIN_POINTS or (keep == use).all():
                break
            use = keep
        model = RoadModel(True, self.width, nodes, 0.0, centers[use])
        s_far, _ = model.project(centers[use, 0], centers[use, 1])
        model.s_visible = float(s_far.max())
        if C.ROAD_END_TRIM > 0:
            model = self._trim_end(model, centers[use])
        return model

    @staticmethod
    def _trim_end(model, centers):
        """헤어핀에서 보이는 끝 쪽(15m 근처) 굽음이 앞쪽 굽음과 반대로 휘는 것은 대개 틀렸다(64맵 측정: 15m 곡률이
        정답의 중앙 0.28배, 4분의 1은 방향 반대). 반대로 꺾이기 시작하는 곳에서 꺾은선을 끊고 그 뒤는 직선으로 본다."""
        g = C.ROAD_END_TRIM
        ks, kk = model.kappa_s, model.kappa_sgn
        near = (ks >= 2.0) & (ks <= 8.0)
        if not near.any():
            return model
        k0 = float(kk[near].mean())
        if abs(k0) < g:
            return model
        bad = np.flatnonzero((ks > 8.0) & (np.sign(kk) != np.sign(k0)) & (np.abs(kk) > g))
        if not len(bad):
            return model
        s_cut = float(ks[bad[0]])
        keep = model.s <= s_cut
        if keep.sum() < 3:
            return model
        out = RoadModel(True, model.width, model.pts[keep], min(model.s_visible, s_cut), centers)
        return out

    def _update_prediction(self, model):
        """다음 프레임에서 반지름마다 중심선을 찾을 각도."""
        rel = model.pts - np.array([C.CAM_X, 0.0])
        dist = np.hypot(rel[:, 0], rel[:, 1])
        ahead = model.s >= 0
        for k, radius in enumerate(C.SCAN_RADII):
            hit = np.flatnonzero(ahead & (dist >= radius))
            if len(hit):
                p = rel[hit[0]]
                self.prediction[k] = math.atan2(p[1], p[0])

    def _update_width(self, model, pairs):
        """차로 폭 W(= 도로 반폭): 양 끝이 다 보인 원의 두 끝점 사이를 도로 방향에 수직으로 잰 거리의 절반.
        커브에서도 잰다. (처음에는 직선 구간의 행 폭만 썼는데, 방향이 조금만 틀려도 갱신이 멈춰
        W가 초깃값 4.3에 묶였고(실제 4.82), 한쪽 끝만 보일 때의 중심점이 0.5m씩 틀렸다.)"""
        if len(pairs) < C.WIDTH_MIN_PAIRS:
            return
        a, b = pairs[:, 0], pairs[:, 1]
        s_mid, _ = model.project((a[:, 0] + b[:, 0]) / 2, (a[:, 1] + b[:, 1]) / 2)
        p0, p1 = model.points(s_mid - 0.5), model.points(s_mid + 0.5)
        tangent = (p1 - p0) / np.maximum(np.linalg.norm(p1 - p0, axis=1, keepdims=True), 1e-6)
        chord = b - a
        length = np.linalg.norm(chord, axis=1)
        across = np.abs(chord[:, 0] * -tangent[:, 1] + chord[:, 1] * tangent[:, 0])   # 법선 방향 성분
        ok = across > 0.5 * length                                                     # 도로를 비스듬히 가로지른 원은 뺀다
        if ok.sum() < C.WIDTH_MIN_PAIRS:
            return
        sample = float(np.median(across[ok])) / 2
        if C.WIDTH_MIN - 0.3 < sample < C.WIDTH_MAX + 0.3:
            self.width += C.WIDTH_EMA * (float(np.clip(sample, C.WIDTH_MIN, C.WIDTH_MAX)) - self.width)

    # ---------- 차량 ----------
    def _vehicles(self, labels, road):
        mask = labels == C.C_VEHICLE
        has = mask.any(axis=0)
        bottom = C.IMAGE_H - 1 - np.argmax(mask[::-1], axis=0)
        has &= bottom > G.HORIZON_ROW + 1
        vehicles = []
        if not has.any():
            return vehicles
        xs_all = np.where(has, G.ROW_X[np.clip(bottom, 0, C.IMAGE_H - 1)], np.nan)
        # 바닥 접점에서 위로 이어진 차량 픽셀의 맨 위 행(그 위에 다른 차량이 겹쳐 보여도 섞지 않는다)
        gap = np.where(~mask & (_ROWS[:, None] < bottom[None, :]), _ROWS[:, None], -1).max(axis=0)
        top = gap + 1
        pieces, start = [], None                      # 바닥 거리가 이어지는 열 묶음
        for u in range(C.IMAGE_W + 1):
            inside = u < C.IMAGE_W and has[u]
            if inside and start is not None and abs(xs_all[u] - xs_all[u - 1]) > max(C.VEH_SPLIT_X, 0.15 * xs_all[u - 1]):
                pieces.append([start, u])
                start = u
            elif inside and start is None:
                start = u
            elif not inside and start is not None:
                pieces.append([start, u])
                start = None
        for start, stop in self._merge_pieces(pieces, xs_all, top):
            vehicle = self._make_vehicle(start, stop, bottom, top, road)
            if vehicle is not None:
                vehicles.append(vehicle)
        return vehicles

    @staticmethod
    def _merge_pieces(pieces, xs_all, top):
        """한 차량이 여러 묶음으로 쪼개진 것을 합친다. 트럭·버스는 바퀴 사이 차체 밑면이 떠 있어(약 0.5m)
        그 열의 바닥이 실제보다 훨씬 멀게 잡힌다(2026-12-12 정답 비교: 트럭 한 대가 4조각, 뒷면 +6m).
          키 큰 차(지붕이 지평선 위): 붙어 있고 윗변 행이 같으면 한 차량이다. 윗변 행은 높이/거리로 정해져
            거리가 다른 두 차량이 같은 행에 오기 어렵다.
          그 밖: 바로 붙은 양옆 묶음보다 먼 묶음(바퀴 - 밑면 - 바퀴)은 한 차량이다.
        승용차는 지붕이 카메라 높이 근처라 윗변 행이 거리와 상관없이 지평선 근처다(윗변으로 가릴 수 없다)."""
        n = len(pieces)
        if n < 2:
            return [tuple(p) for p in pieces]
        near = [float(np.nanmin(xs_all[a:b])) for a, b in pieces]
        top_row = [float(np.median(top[a:b])) for a, b in pieces]
        adjacent = [False] + [pieces[i - 1][1] == pieces[i][0] for i in range(1, n)]   # i가 i-1에 붙어 있다

        def tall_pair(i, j):
            high = min(top_row[i], top_row[j])
            return (max(top_row[i], top_row[j]) < G.HORIZON_ROW - 4
                    and abs(top_row[i] - top_row[j]) <= max(4.0, 0.15 * (G.HORIZON_ROW - high)))

        join = [False] * n                                       # join[i]: i를 i-1에 합친다
        for i in range(1, n):
            if not adjacent[i]:
                continue
            if tall_pair(i - 1, i):
                join[i] = True
            elif (near[i] > xs_all[pieces[i - 1][1] - 1] and i + 1 < n and adjacent[i + 1]
                  and near[i] > xs_all[pieces[i + 1][0]]):
                join[i] = join[i + 1] = True                     # 바퀴 - 밑면 - 바퀴
        groups = []
        for i, (a, b) in enumerate(pieces):
            if join[i] and groups:
                groups[-1][1] = b
            else:
                groups.append([a, b])
        return [tuple(g) for g in groups]

    def _make_vehicle(self, start, stop, bottom, top, road):
        if stop - start < C.VEH_MIN_COLUMNS:
            return None
        cols = np.arange(start, stop)
        rows = bottom[cols]
        ground = _contact_rows(rows.astype(np.float64)) + 0.5    # 바퀴 접점을 이은 바닥선(행, 실수)
        x_cam, k = G._row_terms(ground)
        xs = x_cam + C.CAM_X
        below = C.CAM_PITCH + np.arctan((top[cols] - C.CAM_CY) / C.CAM_FOCAL)   # 맨 위 행 위쪽 끝으로 가는 광선의 내려본 각
        height = float(np.percentile(C.CAM_HEIGHT - x_cam * np.tan(below), 90))
        ys = ((cols + 0.5 - C.CAM_CX) / C.CAM_FOCAL) / k
        ys = np.concatenate([ys, [((start - C.CAM_CX) / C.CAM_FOCAL) / k[0], ((stop - C.CAM_CX) / C.CAM_FOCAL) / k[-1]]])
        xs = np.concatenate([xs, xs[[0]], xs[[-1]]])
        ss, ds = road.project(xs, ys)
        if np.all(np.abs(ds) > road.width + 1.0):   # 도로 밖(오검출)
            return None
        return Vehicle(float(ss.min()), float(ss.max()), float(ds.min()), float(ds.max()),
                       bool(start == 0 or stop == C.IMAGE_W), bool(rows.max() >= C.IMAGE_H - 1), height, ss, ds, xs, ys)

    # ---------- 신호 ----------
    def _signal(self, labels, road):
        top = labels[:G.HORIZON_ROW + C.SIGNAL_ROW_MARGIN]           # 지평선 위만: 차량(초록 오토바이 등)은 아래에 있다
        red = int(np.count_nonzero(top == C.C_RED))
        green = int(np.count_nonzero(top == C.C_GREEN))
        lower = labels[G.HORIZON_ROW + 2:]
        stop_count = np.count_nonzero(lower == C.C_STOP, axis=1)
        road_count = np.count_nonzero(self.road_like[lower], axis=1)
        x_rows = G.ROW_X[G.HORIZON_ROW + 2:]
        # 도로를 가로지르는 띠: 그 행 도로 픽셀의 절반 이상이 정지선이고, 믿을 만한 거리(가까움) 안
        line = (stop_count >= C.STOP_LINE_PIXELS) & (stop_count >= C.STOP_LINE_SHARE * road_count) & (x_rows <= C.STOP_LINE_RANGE)
        stop_s = None
        if line.any():
            i = int(np.nonzero(line)[0].max())                  # 가장 가까운 행
            u = np.flatnonzero(lower[i] == C.C_STOP)
            ss, _ = road.project(np.full(len(u), x_rows[i]), G.lateral(u + 0.5, G.HORIZON_ROW + 2 + i))
            stop_s = float(np.median(ss))
        return SignalView(red, green, stop_s)

    def parse(self, labels, motion=(0.0, 0.0, 0.0), dt=0.0):
        """motion: 지난 프레임 이후 내 차 움직임 (앞 dx, 오른쪽 dy, 회전 dpsi 오른쪽 +)."""
        road = self._road(labels, motion, dt)
        scene = Scene(road, self._vehicles(labels, road), self._signal(labels, road))
        self.last_scene, self.last_road, self.last_vehicles = scene, road, scene.vehicles   # 디버그 그림용
        return scene
