"""카메라 모델: 픽셀 ↔ 지면 좌표(평지 가정, 전략 4.1절 식). 시작할 때 표를 한 번 계산한다."""
import numpy as np

from . import config as C

_SIN, _COS = np.sin(C.CAM_PITCH), np.cos(C.CAM_PITCH)


def _row_terms(v):
    """행 v(실수 가능) → (카메라 앞 거리 X, 횡위치 환산 계수 k). 지평선 위면 X = inf."""
    yn = (np.asarray(v, dtype=np.float64) - C.CAM_CY) / C.CAM_FOCAL
    denom = _SIN + yn * _COS
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cam = np.where(denom > 1e-6, C.CAM_HEIGHT * (_COS - yn * _SIN) / denom, np.inf)
    k = denom / C.CAM_HEIGHT  # Y = xn / k
    return x_cam, k


ROWS = np.arange(C.IMAGE_H)
# 픽셀 p는 [p, p+1]을 덮고 주점 (160, 90)은 연속 좌표다. 행의 대표값은 가운데(v + 0.5)
ROW_X_CAM, ROW_K = _row_terms(ROWS + 0.5)
ROW_X = ROW_X_CAM + C.CAM_X                        # 차체 중심 기준 전방 거리
HORIZON_ROW = int(np.argmax(np.isfinite(ROW_X_CAM)))


def lateral(u, row):
    """열 u(실수 가능), 행 row(정수) → 지면 횡위치 y(m, 오른쪽 +)."""
    return ((np.asarray(u, dtype=np.float64) - C.CAM_CX) / C.CAM_FOCAL) / ROW_K[row]


def column(y, row):
    """지면 횡위치 y와 행 → 열 u(실수)."""
    return C.CAM_CX + C.CAM_FOCAL * np.asarray(y, dtype=np.float64) * ROW_K[row]


def ground_to_pixel(x, y):
    """차체 좌표 지면 점 (x, y) → 픽셀 좌표 (u, v) 실수. 픽셀 번호는 내림(u, v)이다(픽셀 p가 [p, p+1]을 덮는다)."""
    x_cam = np.asarray(x, dtype=np.float64) - C.CAM_X
    yn = (C.CAM_HEIGHT * _COS - x_cam * _SIN) / (x_cam * _COS + C.CAM_HEIGHT * _SIN)
    k = (_SIN + yn * _COS) / C.CAM_HEIGHT
    return C.CAM_CX + C.CAM_FOCAL * np.asarray(y, dtype=np.float64) * k, C.CAM_CY + C.CAM_FOCAL * yn
