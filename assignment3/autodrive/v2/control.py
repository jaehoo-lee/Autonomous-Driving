"""⑤' 제어 v2 (설계 5절): Pure Pursuit(주시 거리 고정 + 지연 보상), 목표 속도 그대로, 마지막 안전 검사.

조향은 오른쪽 +(명령 단위 도). 경로는 도로 좌표 d(s)이고 RoadModel.point()로 내 차 좌표로 바꾼다.
"""
import math

import numpy as np

from . import config as C


def steer_to_curvature(steer_deg):
    return steer_deg * C.CURV_PER_DEG


def predicted_pose(v, steer_deg, tau):
    """지금 조향으로 tau초 굴린 내 차 자세(앞 x, 오른쪽 y, 회전 yaw 오른쪽 +)."""
    yaw = v * tau * steer_to_curvature(steer_deg)
    step = v * tau
    return step * math.cos(yaw / 2), step * math.sin(yaw / 2), yaw


def look_distance(v):
    if C.LOOK_MODE == 1:
        return min(max(C.LOOK_K * v, C.LOOK_MIN), C.LOOK_MAX)
    return C.LOOK_FIXED


def track(ego, plan, kgrid, steer_now):
    """도로 좌표 경로 추종(모드 3). 지연만큼 굴린 자세에서
    곡률 명령 = 경로 곡률(κ_r/(1 − κ_r·d) + d'') + k_ψ·(경로 방향 − ψ) + k_d·(경로 d − d).
    오차 동역학 e'' + 2ζλ e' + λ² e = 0 (공간 기준)이 되게 k_d = λ², k_ψ = 2ζλ. 반환 조향(도)."""
    from .plan import S_GRID
    v = max(ego.v, 0.5)
    tau = C.TR_DELAY
    kr0 = float(np.interp(0.0, S_GRID, kgrid))
    psi = ego.psi + (v * steer_to_curvature(steer_now) - v * kr0) * tau
    d = ego.d + v * math.sin((ego.psi + psi) / 2) * tau
    s = v * tau
    sp = s + v * C.TR_PREVIEW
    path = plan.path_d
    def deriv(x):
        x = min(max(x, 1.0), S_GRID[-2])
        d0 = float(np.interp(x, S_GRID, path))
        d1 = (float(np.interp(x + 1.0, S_GRID, path)) - float(np.interp(x - 1.0, S_GRID, path))) / 2
        d2 = float(np.interp(x + 1.0, S_GRID, path)) - 2 * d0 + float(np.interp(x - 1.0, S_GRID, path))
        return d0, d1, d2
    dp, dp1, _ = deriv(s)
    dp_s = float(np.interp(s, S_GRID, path))
    _, _, dpp2 = deriv(sp)
    kr = float(np.interp(sp, S_GRID, kgrid))
    dpp = float(np.interp(sp, S_GRID, path))
    kappa_path = kr / max(1.0 - kr * dpp, 0.3) + dpp2
    krs = float(np.interp(s, S_GRID, kgrid))
    theta = math.atan2(dp1, max(1.0 - krs * dp_s, 0.3))
    lam = min(C.TR_LAMBDA, C.TR_OMEGA / v)
    kappa = kappa_path + 2 * C.TR_ZETA * lam * (theta - psi) + lam * lam * (dp_s - d)
    track.terms = (round(kappa_path, 4), round(kr, 4), round(2 * C.TR_ZETA * lam * (theta - psi), 4), round(lam * lam * (dp_s - d), 4))
    return kappa / C.CURV_PER_DEG


_RATE_T = None


def rate_envelope(plan, kgrid, v, s0):
    """조향 속도 한계 안에서 앞으로 필요한 조향에 닿을 수 있는 명령 범위(도).
    필요 조향 u(T) = 경로 곡률(s0 + v(T + 지연))/곡률당 조향. |명령 − u(T)| ≤ R·T 를 모든 T에서."""
    global _RATE_T
    from .plan import S_GRID
    if _RATE_T is None:
        _RATE_T = np.arange(0.02, C.RATE_SPAN + 1e-9, 0.02)
    T = _RATE_T
    sp = np.minimum(s0 + v * (T + C.RATE_DELAY), S_GRID[-1] - C.FF_SPAN)
    h = C.FF_SPAN
    d0 = plan.offsets(sp)
    d2 = (plan.offsets(sp + h) - 2 * d0 + plan.offsets(np.maximum(sp - h, 0.0))) / (h * h)
    kr = np.interp(sp, S_GRID, kgrid)
    u = (kr / np.maximum(1.0 - kr * d0, 0.3) + d2) / C.CURV_PER_DEG
    room = C.STEER_RATE * C.RATE_SHARE * T + C.RATE_TOL
    return float(np.max(u - room)), float(np.min(u + room))


def pursuit(road, plan, v, steer_now, kgrid=None):
    """목표 경로 위 주시점을 향하는 조향 명령(도). 반환 (조향, 주시점 x, y)."""
    steer, x, y = _pursuit(road, plan, v, steer_now)
    if C.RATE_ENV and kgrid is not None and v > 5.0:
        # PP 명령을 '앞으로 필요한 조향에 제때 닿을 수 있는 범위'로 묶는다(여유 RATE_TOL은 PP의 되먹임 몫)
        lo, hi = rate_envelope(plan, kgrid, v, max(C.DELAY_COMP * v, 0.0))
        before = steer
        steer = min(max(steer, lo), hi) if lo <= hi else 0.5 * (lo + hi)
        pursuit.env = (round(lo, 1), round(hi, 1), round(steer - before, 1))
    return steer, x, y


def _pursuit(road, plan, v, steer_now):
    px, py, yaw = predicted_pose(v, steer_now, C.DELAY_COMP)
    c, s = math.cos(yaw), math.sin(yaw)
    rx, ry = px + C.REAR_AXLE_X * c, py + C.REAR_AXLE_X * s
    if C.LOOK_MODE == 2:
        return feedforward(road, plan, v, px, py, yaw)
    look = look_distance(v)
    s_aim = px + C.REAR_AXLE_X + look
    ff = 0.0
    if C.LOOK_MODE == 4 and v >= C.FF_MIN_V:
        # 도로 모양과 오차는 PP가, 경로의 옆 이동(전이) 곡률은 d''로 미리: 주시점은 지금 자리의 경로를 곧게 늘인 곳
        s0 = max(px, 0.0)
        d0 = plan.offset(s0)
        d1 = (plan.offset(s0 + 1.0) - plan.offset(max(s0 - 1.0, 0.0))) / (s0 + 1.0 - max(s0 - 1.0, 0.0))
        d_aim = d0 + d1 * (s_aim - s0)
        sp = s0 + v * C.TR_PREVIEW
        d2 = plan.offset(sp + C.FF_SPAN) - 2 * plan.offset(sp) + plan.offset(max(sp - C.FF_SPAN, 0.0))
        ff = C.FF_GAIN * d2 / (C.FF_SPAN ** 2) / C.CURV_PER_DEG
    else:
        d_aim = plan.offset(s_aim)
    x, y = road.point(s_aim, d_aim)
    dx, dy = x - rx, y - ry
    fx, fy = dx * c + dy * s, -dx * s + dy * c
    alpha = math.atan2(fy, fx)
    distance = max(math.hypot(fx, fy), 1.0)
    delta = math.atan(2 * C.WHEELBASE * math.sin(alpha) / distance)
    return delta / C.STEER_LIMIT_RAD * C.STEER_COMMAND_MAX + ff, x, y


def feedforward(road, plan, v, px, py, yaw):
    """경로 곡률 피드포워드 + 횡오차·방향오차 피드백(비교 후보, 설계 5.1)."""
    s_pre = px + v * C.FF_PREVIEW
    pts = road.points(np.array([s_pre - 1.0, s_pre, s_pre + 1.0]), plan.offsets(np.array([s_pre - 1.0, s_pre, s_pre + 1.0])))
    a, b, cc = pts
    cross = (b[0] - a[0]) * (cc[1] - a[1]) - (b[1] - a[1]) * (cc[0] - a[0])
    kappa = 2 * cross / (np.linalg.norm(b - a) * np.linalg.norm(cc - b) * np.linalg.norm(cc - a) + 1e-9)
    # 지금 자리에서의 경로 점·방향과 비교
    s_now = px
    q = road.points(np.array([s_now, s_now + 1.0]), plan.offsets(np.array([s_now, s_now + 1.0])))
    tangent = q[1] - q[0]
    path_heading = math.atan2(tangent[1], tangent[0])
    rel = np.array([px, py]) - q[0]
    normal = np.array([-tangent[1], tangent[0]]) / (np.linalg.norm(tangent) + 1e-9)
    e = float(rel @ normal)                        # 오른쪽 +
    psi_e = yaw - path_heading
    delta = math.atan(C.WHEELBASE * kappa) - C.FF_K_PSI * psi_e - math.atan(C.FF_K_D * e * 10.0 / max(v, 3.0))
    return delta / C.STEER_LIMIT_RAD * C.STEER_COMMAND_MAX, float(q[0][0]), float(q[0][1])


def limit_accel(speed_kmh, v_kmh, steer_deg):
    """조향 중 가속 폭 제한. 시뮬레이터 페달은 (목표−현재)/15라서, 목표를 현재+차로 묶으면 가속이 준다."""
    a = abs(steer_deg)
    if speed_kmh <= v_kmh or a <= C.ACC_STEER_FREE:
        return speed_kmh
    frac = max(0.0, 1.0 - (a - C.ACC_STEER_FREE) / (C.ACC_STEER_FULL - C.ACC_STEER_FREE))
    out = min(speed_kmh, v_kmh + C.ACC_GAP_MIN + (15.0 - C.ACC_GAP_MIN) * frac)
    if C.ACC_FLOOR > 0:
        out = max(out, min(speed_kmh, C.ACC_FLOOR))
    return out


def safe_command(steer, speed_kmh):
    """출력 직전 검사: 유한값, 범위 안(명세 4절)."""
    steer = float(steer) if math.isfinite(steer) else 0.0
    speed_kmh = float(speed_kmh) if math.isfinite(speed_kmh) else 0.0
    return (min(max(steer, -C.STEER_COMMAND_MAX), C.STEER_COMMAND_MAX),
            min(max(speed_kmh, 0.0), C.SPEED_COMMAND_MAX))


def _signed_kappa(road, s):
    """RoadModel 중심선의 부호 있는 곡률(오른쪽 +) at s 배열."""
    tan = road.tan
    theta = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
    if len(theta) < 3:
        return np.zeros_like(s)
    k = np.diff(theta) / ((road.seg_len[:-1] + road.seg_len[1:]) / 2)
    return np.interp(s, road.s[1:-1], k)


def rollout(ego, road, steer_now, steer_cmd, speed_cmd, steps):
    """명령으로 굴려 본 내 차 도로 좌표 (s 상대, d, psi) 배열. 조향은 초당 STEER_RATE로 따라간다."""
    n = len(steps)
    s, d, psi, v, st = 0.0, ego.d, ego.psi, ego.v, steer_now
    out = np.zeros((n, 3))
    dt = C.CHECK_DT
    ks = _signed_kappa(road, np.arange(0.0, 40.0, 1.0))
    for i in range(n):
        st += max(-C.STEER_RATE * dt, min(C.STEER_RATE * dt, steer_cmd - st))
        if speed_cmd < v:
            v = max(speed_cmd, v - C.A_BRAKE * dt)
        else:
            v = min(speed_cmd, v + C.ACCEL * dt)
        kr = float(ks[min(int(max(s, 0.0)), len(ks) - 1)])
        denom = max(1.0 - kr * d, 0.3)
        ds = v * math.cos(psi) / denom * dt
        d += v * math.sin(psi) * dt
        psi += (v * steer_to_curvature(st) - kr * ds / dt) * dt
        s += ds
        out[i] = (s, d, psi)
    return out


def collides(traj, ego, preds_t):
    """굴린 자세와 차량 예측 박스가 겹치는 첫 단계(없으면 None). preds_t: 차량마다 (rel_rear, rel_front, lo, hi) 배열."""
    for k, (s, d, psi) in enumerate(traj):
        half = C.SAFETY_HALF + 2.5 * abs(math.sin(psi))
        for rr, rf, lo, hi in preds_t:
            if rr[k] < s + C.FRONT_X and rf[k] > s + C.REAR_X and lo[k] < d + half and hi[k] > d - half:
                return k
    return None


def safety_check(ego, road, tracks, t, steer_now, steer_cmd, speed_cmd):
    """이번 명령으로 CHECK_T초 굴려 차량과 겹치면 제동하거나(옆에 나란히면 제동하지 않음) 반대로 비킨다.
    반환 (조향, 속도 m/s, 이유 또는 None)."""
    if not C.SAFETY or not tracks:
        return steer_cmd, speed_cmd, None
    steps = np.arange(1, int(round(C.CHECK_T / C.CHECK_DT)) + 1) * C.CHECK_DT
    preds = []
    alongside = []
    for tr in tracks:
        sr, sf, lo, hi = tr.predict(t + steps)
        sr, sf = np.asarray(sr) - ego.s, np.asarray(sf) - ego.s
        if sr[0] > 40.0 or sf[0] < -10.0:
            continue
        preds.append((sr, sf, np.asarray(lo), np.asarray(hi)))
        alongside.append(sr[0] < C.FRONT_X and sf[0] > C.REAR_X)
    if not preds:
        return steer_cmd, speed_cmd, None
    hit = collides(rollout(ego, road, steer_now, steer_cmd, speed_cmd, steps), ego, preds)
    if hit is None:
        return steer_cmd, speed_cmd, None
    if not any(alongside):
        if collides(rollout(ego, road, steer_now, steer_cmd, 0.0, steps), ego, preds) is None:
            return steer_cmd, 0.0, "brake"
    for delta in (5.0, -5.0, 10.0, -10.0, 15.0, -15.0, 25.0, -25.0):
        alt = max(-C.STEER_COMMAND_MAX, min(C.STEER_COMMAND_MAX, steer_cmd + delta))
        later = collides(rollout(ego, road, steer_now, alt, speed_cmd, steps), ego, preds)
        if later is None:
            return alt, speed_cmd, "swerve"
    return steer_cmd, speed_cmd, "unavoidable"
