"""④ 계획: 목표 경로(도로 기준 횡위치 d(s))와 목표 속도 (전략 4.5절).

경로: 앞에 있는 차량마다 '그 차량 옆을 지나는 구간'에서는 반대쪽 차로(필요하면 더 바깥)에 있어야 한다.
그 구간들을 고원(plateau)으로 놓고, 고원 사이는 코사인 모양으로 옮긴다(가능한 한 일찍).
속도: 아래 제약의 최솟값 [수업 L3 p20].
  최고 속도, 도로 곡률, 차로 변경에 쓸 수 있는 거리, 막힌 차량 앞 정지, 경로 위 차량 비상 정지,
  빨간불 정지선, 도로를 못 찾음.
"""
import itertools
import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from . import config as C


@dataclass
class Plan:
    knots: List[Tuple[float, float, float, float]]   # (s0, s1, d0, d1): s0~s1에서 d0 → d1 (코사인), 이후 d1 유지
    speed: float                                      # m/s
    reason: str
    blocked: bool = False
    limits: dict = field(default_factory=dict)

    def offset(self, s):
        """차체 중심 기준 전방 s(m)에서의 목표 횡위치 d."""
        d = self.knots[0][2]
        for s0, s1, d0, d1 in self.knots:
            if s < s0:
                return d
            if s <= s1:
                tau = (s - s0) / max(s1 - s0, 1e-6)
                return d0 + (d1 - d0) * (1 - math.cos(math.pi * tau)) / 2
            d = d1
        return d


def _k(v):
    return C.CHANGE_K_LOW + (C.CHANGE_K - C.CHANGE_K_LOW) * min(max(v / C.V_MAX, 0.0), 1.0)


def change_length(v, delta):
    """코사인 모양으로 delta만큼 옮기는 데 필요한 거리(횡가속도 A_LAT_CHANGE)."""
    if C.CHANGE_MODE:
        return min(max(C.CHANGE_MIN_LENGTH, _k(v) * math.sqrt(abs(delta))),
                   max(C.CHANGE_MIN_LENGTH, math.pi * v * math.sqrt(abs(delta) / (2 * C.A_LAT_CHANGE))))
    return max(C.CHANGE_MIN_LENGTH, math.pi * v * math.sqrt(abs(delta) / (2 * C.A_LAT_CHANGE)))


def change_speed(window, delta):
    """window m 안에 delta만큼 옮길 수 있는 최고 속도. 차량도 앞으로 가므로 그만큼 여유가 생긴다."""
    if abs(delta) < 0.05:
        return C.V_MAX
    if C.CHANGE_MODE:
        k_ok = max(window, 0.0) / math.sqrt(abs(delta))      # 쓸 수 있는 K
        if k_ok >= C.CHANGE_K:
            return C.V_MAX
        frac = (k_ok - C.CHANGE_K_LOW) / (C.CHANGE_K - C.CHANGE_K_LOW)
        q = math.pi * math.sqrt(abs(delta) / (2 * C.A_LAT_CHANGE))
        return max(C.OBJ_SPEED + max(window, 0.0) / q, max(frac, 0.0) * C.V_MAX)
    q = math.pi * math.sqrt(abs(delta) / (2 * C.A_LAT_CHANGE))
    return C.OBJ_SPEED + max(window, 0.0) / q


def _options(d_lo, d_hi, clearance, limit):
    left = d_lo - C.CAR_HALF_WIDTH - clearance              # 왼쪽으로 지날 때 d 상한
    right = d_hi + C.CAR_HALF_WIDTH + clearance             # 오른쪽으로 지날 때 d 하한
    options = []
    if left >= -limit:
        options.append((-limit, left))
    if right <= limit:
        options.append((right, limit))
    return options


def _constraints(world, road, vehicles=()):
    """앞에 남은 차량마다 (시작 s, 끝 s, 선택지들, 옆에 있음). s는 내 차체 중심 기준 상대 거리.
    선택지 (lo, hi): 그 구간에서 내 차체 중심의 d가 [lo, hi] 안이면 차량과 CLEARANCE만큼 떨어진다.
    왼쪽으로 지나는 선택지와 오른쪽으로 지나는 선택지가 있다.
    옆에 있음: 관측한 바닥 접점(뒷바퀴)이 내 앞 범퍼보다 뒤다. 차종 오버행을 뺀 s0로 판단하면, 큰 차로 잘못 본
    바로 앞 오토바이가 '이미 옆'이 되어 계획에서 빠졌다(2026-12-12 추돌 4건).
    기억한 차량(track)에 더해, 이번 프레임 검출 중 어느 기억으로도 설명되지 않는 것도 넣는다. 기억이 틀렸을 때
    계획과 비상 정지(검출을 직접 본다)가 엇갈려 갇히는 것을 막는다(2026-12-12 seed 6000045)."""
    limit = road.width - C.CAR_HALF_WIDTH - C.EDGE_MARGIN
    out, boxes = [], []
    for track in sorted(world.tracks, key=lambda tr: tr.s_rear):
        s0 = track.s_back - C.FRONT_X - C.LONG_MARGIN - world.s
        s1 = track.s_front - C.REAR_X + C.LONG_MARGIN - world.s
        if s1 <= 0:
            continue
        moto = track.kind == "moto" or (C.MOTO_STICKY > 0 and track.moto_count >= C.MOTO_STICKY)
        clearance = C.CLEARANCE + (C.CLEARANCE_MOTO_EXTRA if moto else 0.0)
        d_lo, d_hi = track.box(road.offset)
        if C.EGO_NEAR > 0:
            rel0, rel1 = track.s_back - world.s - 2.0, track.s_front - world.s + 1.0
            for vehicle in vehicles:
                if (vehicle.ys is not None and not vehicle.touches_side and vehicle.s_near < C.EGO_NEAR
                        and rel0 <= vehicle.s_near <= rel1):
                    shift = (road.offset + (float(vehicle.ys.min()) + float(vehicle.ys.max())) / 2) - (vehicle.d_min + vehicle.d_max) / 2
                    d_lo, d_hi = d_lo + shift, d_hi + shift
                    break
        boxes.append((track.s_back - world.s, track.s_front - world.s, d_lo, d_hi))
        out.append((s0, s1, _options(d_lo, d_hi, clearance, limit), track.s_rear - world.s < C.FRONT_X, (d_lo + d_hi) / 2))
    for vehicle in vehicles:
        if vehicle.s_far < 0 or vehicle.s_near > C.DETECTION_RANGE:
            continue
        explained = any(b0 - 2.0 <= vehicle.s_far and vehicle.s_near <= b1 + 1.0
                        and lo - 0.4 <= vehicle.d_min and vehicle.d_max <= hi + 0.4 for b0, b1, lo, hi in boxes)
        if explained:
            continue
        center, half = (vehicle.d_min + vehicle.d_max) / 2, max((vehicle.d_max - vehicle.d_min) / 2, C.WIDTH_MOTO / 2)
        s0 = vehicle.s_near - C.OVERHANG_CAR - C.FRONT_X - C.LONG_MARGIN
        s1 = max(vehicle.s_far, vehicle.s_near + C.LENGTH_MOTO) - C.REAR_X + C.LONG_MARGIN
        out.append((s0, s1, _options(center - half, center + half, C.CLEARANCE, limit), vehicle.s_near < C.FRONT_X, center))
    return sorted(out, key=lambda c: c[0])


def _gap(d, option):
    """d에서 선택지 구간까지의 거리(이만큼은 반드시 옮겨야 한다)."""
    lo, hi = option
    return max(0.0, lo - d, d - hi)


def _target(pref, option):
    """선택지 안에서 pref에 가장 가까운 값. 경계에서는 TARGET_MARGIN만큼 안쪽(추종 오차가 있어도 경계를 넘게)."""
    lo, hi = option
    margin = min(C.TARGET_MARGIN, max(0.0, (hi - lo) / 2))
    return min(max(pref, lo + margin), hi - margin)


def _pref(option):
    """선택지 안 선호 위치. PASS_EDGE: 차량에서 먼 끝(도로 바깥 쪽). 선택지는 (-limit, 왼쪽 상한) 또는 (오른쪽 하한, limit)."""
    if C.PASS_EDGE:
        lo, hi = option
        return lo if abs(lo) >= abs(hi) else hi
    return C.D_PREF


def _choose(constraints, d_now):
    """구간마다 선택지 하나와 목표 d를 고른다. 목표는 선택지 안에서 도로 중앙(D_PREF)에 가장 가까운 값
    (이미 그 차량 옆이면 지금 위치에 가장 가까운 값). 고르는 기준은 옆으로 옮길 양 / 쓸 수 있는 거리²의 합
    (필요한 횡가속도에 비례). 차량은 보이는 범위에 몇 대뿐이라 모든 조합을 본다."""
    best = None
    combos = itertools.product(*[c[2] for c in constraints])
    if math.prod(len(c[2]) for c in constraints) > 256:     # 너무 많으면 앞에서부터 하나씩 고른다
        chosen, prev = [], d_now
        for s0, _, options, _, _ in constraints:
            option = min(options, key=lambda o: _gap(prev, o))
            chosen.append(option)
            prev = _target(d_now if s0 <= 0 else _pref(option), option)
        combos = [tuple(chosen)]
    for combo in combos:
        cost, prev_d, prev_end, targets = 0.0, d_now, 0.0, []
        for (s0, s1, _, _, _), option in zip(constraints, combo):
            target = _target(d_now if s0 <= 0 else _pref(option), option)
            window = max(s0 - max(prev_end, 0.0), 1.0)
            cost += abs(target - prev_d) / window ** 2
            targets.append(target)
            prev_d, prev_end = target, s1
        if best is None or cost < best[0]:
            best = (cost, combo, targets)
    return best[1], best[2]


def plan(scene, world, speed):
    road = scene.road
    v = max(speed, 0.0)
    d_now = road.offset
    limits = {"max": C.V_MAX}
    knots = []
    blocked = False
    # 이미 그 차량 옆(s0 ≤ 0)인데 크게 옆으로 옮겨야만(가로질러야만) 피할 수 있다면 실제로는 이미 부딪혔어야 한다:
    # 추정이 틀린 것이다. 그 차량은 계획에서 빼고 지금 자리를 지킨다(정말 앞을 막으면 비상 정지가 맡는다).
    # 멈추면 옆·뒤 차량(6km/h)이 와서 부딪히고, 비스듬히 선 채로 도로 추정이 망가졌다(2026-12-12 seed 6000045).
    # 차량 뒷면이 내 앞 범퍼보다 앞이면(s0 > -LONG_MARGIN) 빼지 않는다: 앞에 끼어든 차량이다. 멈춰서 보낸다
    # (2026-12-12 seed 7000009: 바로 앞 오토바이를 빼서 들이받음)
    constraints = [c for c in _constraints(world, road, scene.vehicles)
                   if not (c[3] and c[2] and min(_gap(d_now, o) for o in c[2]) > C.CROSS_MAX)]
    for index, (s0, s1, options, _, _) in enumerate(constraints):
        if not options:
            blocked = True
            limits["blocked"] = math.sqrt(2 * C.A_BRAKE * max(0.0, s0 - 0.5))
            constraints = constraints[:index]
            break
    combo, targets = _choose(constraints, d_now) if constraints else ((), [])
    prev_end, prev_d = 0.0, d_now
    for index, ((s0, s1, _, alongside, _), option, d) in enumerate(zip(constraints, combo, targets)):
        if knots and abs(d - prev_d) < 0.05:
            prev_end = max(prev_end, s1)                              # 같은 위치: 고원을 잇는다
            continue
        start = max(prev_end, 0.0)
        window = s0 - start
        end = start + min(change_length(v, d - prev_d), max(window, 0.5))
        knots.append((start, end, prev_d, d))
        must = _gap(prev_d, option)
        # 이미 그 차량 옆에 있으면 속도를 줄여도 소용없다. 비상 정지 검사에 맡긴다. 앞에 있으면 그 속도로 따라가며 옮긴다
        if must > 0.05 and not (window <= 0 and alongside):
            v_ch = change_speed(window, must)
            if C.CHANGE_BACKOFF > 0 and window < C.CHANGE_BACKOFF and start <= 0.5:
                v_ch = min(v_ch, C.OBJ_SPEED * 0.5)
            limits[f"change{index}"] = math.sqrt(v_ch ** 2 + 2 * C.A_BRAKE * max(0.0, start))
        prev_end, prev_d = max(s1, end), d
    # 마지막 차량을 지나면(차량이 없으면 지금부터) 도로 중앙으로 천천히 돌아간다: 다음 차량이 어느 쪽에 있든 덜 옮긴다.
    # 막혔으면 차로 중심 안쪽에서 기다린다. '지금 자리 유지'는 추정 오차가 쌓여 도로 끝으로 흘러갔다(seed 6000015)
    rest = C.D_PREF if not blocked else min(max(prev_d, -road.width / 2), road.width / 2)
    if C.REST_LANE > 0 and not blocked:
        sign = getattr(world, "_rest_sign", 0.0)
        if constraints:
            sign = 1.0 if (constraints[-1][4] if len(constraints[-1]) > 4 else 0.0) > 0 else -1.0
        for track in world.tracks:          # 옆에 있거나 막 지난 차량의 차로를 기억
            if track.s_rear - world.s < C.FRONT_X:
                world._rest_sign = sign_of = -1.0 if sum(track.box(d_now)) < 0 else 1.0
                if not constraints:
                    sign = sign_of
        if sign:
            rest = sign * road.width * C.REST_LANE
    if abs(prev_d - rest) > 0.05:
        start = max(prev_end, 0.0)
        knots.append((start, start + max(change_length(v, rest - prev_d), C.RETURN_LENGTH), prev_d, rest))
    if not knots:
        knots.append((0.0, 1.0, d_now, d_now))

    if C.CURVE_PROFILE:
        # 먼 곡선은 거기까지 감속할 거리가 있다: 곡선 속도에 제동 여유를 더한 값 중 최소(실험 스위치)
        use = (road.kappa_s >= 0.0) & (road.kappa_s <= max(road.s_visible, 8.0))
        if use.any():
            v2 = (C.A_LAT_CURVE / np.maximum(road.kappa[use], 1e-4)
                  + 2 * C.CURVE_DECEL * np.maximum(road.kappa_s[use] - C.CURVE_LEAD, 0.0))
            limits["curve"] = float(math.sqrt(v2.min()))
    else:
        kappa = road.curvature_max(0.0, max(road.s_visible, 8.0))
        limits["curve"] = math.sqrt(C.A_LAT_CURVE / max(kappa, 1e-4))
    if not road.valid:
        limits["no_road"] = C.V_NO_ROAD

    result = Plan(knots, 0.0, "", blocked, limits)
    return finish(result, scene, world, d_now, limits)


def finish(result, scene, world, d_now, limits):
    """계획 공통 마무리: 경로 위 차량 비상 정지, 빨간불, 정지 실격 방지. limits 최솟값이 속도와 이유가 된다."""
    # 경로 위에 보이는 차량이 있으면 그 앞에서 선다(계획이 틀렸을 때의 안전장치)
    veh_gap, trk_gap = None, None
    for vehicle in scene.vehicles:
        gap = None
        for s, d in zip(vehicle.ss, vehicle.ds):
            ahead = s - C.FRONT_X
            if ahead < -0.5 or ahead > 30.0:
                continue
            if abs(d - result.offset(s)) < C.CAR_HALF_WIDTH + 0.25:
                gap = ahead if gap is None else min(gap, ahead)
        if gap is not None:
            veh_gap = gap if veh_gap is None else min(veh_gap, gap)
            limits["vehicle_on_path"] = min(limits.get("vehicle_on_path", C.V_MAX),
                                            math.sqrt(2 * C.A_BRAKE * max(0.0, gap - C.EMERGENCY_GAP)))
    # 기억한 차량도 본다: 3.5m 안쪽은 화면 아래로 사라져 검출이 없다(바로 앞 오토바이 추돌)
    for track in world.tracks:
        rear = track.s_back - world.s
        ahead = rear - C.FRONT_X
        if ahead < -0.5 or ahead > 30.0:
            continue
        boxes = getattr(result, "track_boxes", None)
        lo, hi = boxes[track.track_id] if boxes and track.track_id in boxes else track.box(d_now)
        path = result.offset(rear)
        if lo < path + C.CAR_HALF_WIDTH + 0.25 and hi > path - C.CAR_HALF_WIDTH - 0.25:
            trk_gap = ahead if trk_gap is None else min(trk_gap, ahead)
            limits["track_on_path"] = min(limits.get("track_on_path", C.V_MAX),
                                          math.sqrt(2 * C.A_BRAKE * max(0.0, ahead - C.EMERGENCY_GAP)))

    if C.ONPATH_CREEP_V > 0:
        # 앞 차량 바로 뒤에 서 버리면 조향해도 차가 안 돌아 비킬 수 없다(seed 7000007 21~28초: 오토바이 4m 뒤에서 6초 정지,
        # 경로는 옆으로 비키는데 '경로 위 차량' 때문에 0km/h → 도로 잃고 잔디). 방해 차량은 모두 3km/h 이상으로 앞으로 가므로
        # 그보다 느리게는 간격이 줄지 않는다: 간격이 남아 있으면 기어가며 돈다
        for key, gap in (("vehicle_on_path", veh_gap), ("track_on_path", trk_gap)):
            if key in limits and gap is not None and gap > C.ONPATH_CREEP_GAP:
                limits[key] = max(limits[key], C.ONPATH_CREEP_V)
    launch = False
    trig = (world.trigger_time() if C.SIG_RETRO else world.trigger_t) if C.SIG_LAUNCH and world.light_red else None
    if C.SIG_RETRO and trig is not None and world.trigger_t is not None:
        trig = max(trig, world.trigger_t)       # 둘 중 늦은 쪽(이르게 출발하면 위반)
    if C.SIG_LAUNCH and world.light_red and world.stop_s is not None and trig is not None:
        # 초록이 되는 시각을 안다(앞 범퍼 15m 진입 + 3초, 64맵 추정 오차 ±0.02초): 정지선 SIG_HOLD 앞에 서 있다가,
        # 지금부터 최대로 가속해도 초록 전에 정지선에 못 닿는 순간 출발한다 → 초록 순간 고속으로 통과
        stop = world.stop_distance()
        tau = trig + C.SIGNAL_WAIT + C.SIG_MARGIN - world.t
        v0 = world.speed
        vmax = C.V_MAX
        t_cap = max((vmax - v0) / C.SIG_ACCEL, 0.0)
        if tau <= t_cap:
            reach = v0 * max(tau, 0.0) + 0.5 * C.SIG_ACCEL * max(tau, 0.0) ** 2
        else:
            reach = v0 * t_cap + 0.5 * C.SIG_ACCEL * t_cap ** 2 + vmax * (tau - t_cap)
        if reach <= stop - C.SIG_LINE_GAP:
            launch = True
        else:
            limits["red_light"] = math.sqrt(2 * (C.SIG_DECEL or C.A_BRAKE) * max(0.0, stop - C.SIG_HOLD))
    elif C.SIG_LAUNCH and C.SIG_DECEL > 0 and world.light_red and world.stop_s is not None:
        # 15m 진입 전: 진입 시각이 늦어질수록 초록도 늦다. 미리 감속하지 않고 15m 안에서 세게 선다
        limits["red_light"] = math.sqrt(2 * C.SIG_DECEL * max(0.0, world.stop_distance() - C.SIG_HOLD))
    if world.light_red and not launch and "red_light" not in limits:
        stop = world.stop_distance()
        if stop is not None:
            limit = math.sqrt(2 * C.A_BRAKE * max(0.0, stop - C.STOP_HOLD))
            if C.SIG_PANEL_DECEL > 0 and world.stop_s is None:
                # 패널만 보일 때(정지선은 아직): 패널 어림은 정지선을 가장 가깝게 잡는다. 세게 설 수 있으니 늦게 감속
                limit = math.sqrt(2 * C.SIG_PANEL_DECEL * max(0.0, stop - C.STOP_HOLD))
            if world.stop_s is None and world.red_wait > C.RED_WAIT_CREEP:
                # 패널로 어림한 위치에 섰는데 신호가 안 바뀐다: 정지선이 보일 때까지 천천히 다가간다
                limit = max(limit, C.V_CREEP_SIGNAL)
            limits["red_light" if world.stop_s is not None else "red_panel"] = limit
    reason = min(limits, key=limits.get)
    result.speed = limits[reason]
    result.reason = reason
    stop = world.stop_distance() if world.light_red else None
    if world.stopped_time > C.STOP_RESCUE_TIME and result.speed < C.V_RESCUE and (stop is None or stop > C.STOP_HOLD):
        # 5초 서 있으면 실격이다(spec 9.4절). 방해 차량은 모두 3km/h 이상으로 움직이므로 더 느리게 다가가면 닿지 않는다
        # (2026-12-12 seed 6000009: 경로 위 차량 판정이 풀리지 않아 정지 실격)
        result.speed = C.V_RESCUE
        result.reason = reason + "+rescue"
    return result
