"""⑤ 제어: Pure Pursuit 횡방향 제어 [수업 L5 p27~32], 명령 범위 검사.

종방향은 따로 성형하지 않는다. 가속·제동이 거의 즉시라(전략 6.1절 측정) 목표 속도를 그대로 보낸다.
"""
import math

import numpy as np

from . import config as C


def pursuit(road, plan, speed):
    """목표 경로 위 주시점을 향하는 조향 명령(도, 오른쪽 +)."""
    look = min(max(C.LOOK_K * speed, C.LOOK_MIN), C.LOOK_MAX)
    if C.PP_SAG > 0:
        look = _limit_sag(road, plan, look)
    s_aim = C.REAR_AXLE_X + look
    x, y = road.point(s_aim, plan.offset(s_aim))
    x, y = float(x), float(y)
    dx = x - C.REAR_AXLE_X
    distance = math.hypot(dx, y)
    alpha = math.atan2(y, dx)
    delta = math.atan(2 * C.WHEELBASE * math.sin(alpha) / distance)
    return delta / C.STEER_LIMIT_RAD * C.STEER_COMMAND_MAX, (x, y)


def _limit_sag(road, plan, look):
    """주시점이 멀면 Pure Pursuit의 원호가 굽은 경로 안쪽을 깎는다(facts 7.9). 원호와 경로의 차이가
    PP_SAG 이하가 될 때까지 주시 거리를 줄인다(최소 PP_LOOK_MIN)."""
    while True:
        s_aim = C.REAR_AXLE_X + look
        ss = C.REAR_AXLE_X + np.linspace(0.5, look, 8)
        offs = np.array([plan.offset(v) for v in ss])
        pts = road.points(ss, offs)
        gx, gy = road.point(s_aim, plan.offset(s_aim))
        dx, dist2 = gx - C.REAR_AXLE_X, (gx - C.REAR_AXLE_X) ** 2 + gy ** 2
        k = 2 * gy / max(dist2, 1e-6)                       # 뒷바퀴 축에서 주시점까지 원호 곡률
        xr = pts[:, 0] - C.REAR_AXLE_X
        sag = float(np.max(np.abs(pts[:, 1] - k * xr ** 2 / 2)))
        if sag <= C.PP_SAG or look <= C.PP_LOOK_MIN:
            return look
        look = max(look * 0.85, C.PP_LOOK_MIN)


def safe_command(steer, speed_kmh):
    """출력 직전 검사: 유한값, 범위 안(spec 4절)."""
    steer = float(steer) if math.isfinite(steer) else 0.0
    speed_kmh = float(speed_kmh) if math.isfinite(speed_kmh) else 0.0
    return (min(max(steer, -C.STEER_COMMAND_MAX), C.STEER_COMMAND_MAX),
            min(max(speed_kmh, 0.0), C.SPEED_COMMAND_MAX))
