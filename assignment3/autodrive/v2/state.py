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
