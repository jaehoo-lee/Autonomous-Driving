"""모든 조정값을 한곳에 모은다(전략 0절 3번). 단위: m, s, rad, km/h(이름에 KMH가 붙은 것만).

좌표계(전략 4.1절): 차체 중심이 원점, x는 전방, y는 오른쪽(+). 조향도 오른쪽이 +.
도로 기준 횡위치 d: 도로 중심선에서 오른쪽(+)으로 잰 거리. 차로 중심은 ±W/2(W = 차로 폭 = 도로 반폭).
"""
import math

import numpy as np

# ---- 카메라와 차체 (spec 3.3절, 전략 4.1절, [코드]) ----
IMAGE_H, IMAGE_W = 180, 320
CAM_FOCAL = 160.0 / math.tan(math.radians(40.0))   # 190.7px. 수평 화각 80°
CAM_CX, CAM_CY = 160.0, 90.0
CAM_PITCH = math.radians(8.0)                       # 아래로 8°
CAM_HEIGHT = 1.5
CAM_X = 1.2                                         # 차체 중심에서 카메라까지(전방)
FRONT_X, REAR_X = 2.6, -2.4                         # 앞·뒤 범퍼
CAR_HALF_WIDTH = 1.24
WHEELBASE = 3.24
REAR_AXLE_X = -1.64
STEER_LIMIT_RAD = 0.4                               # 명령 ±30도 = 앞바퀴 ±0.4rad
STEER_COMMAND_MAX = 30.0
SPEED_COMMAND_MAX = 100.0

# ---- SegNet 클래스 번호 (autodrive/perception/segnet.py CLASSES 순서) ----
C_GRASS, C_ROAD, C_MARK, C_STOP, C_START, C_VEHICLE, C_RED, C_GREEN = 1, 2, 3, 4, 5, 6, 7, 8
ROAD_LIKE = (C_ROAD, C_MARK, C_STOP, C_START)

# ---- 도로 모델 (원형 주사, perception/scene.py) ----
SCAN_RADII = np.arange(3.5, 33.0, 1.0)                    # 카메라 중심 원의 반지름
SCAN_ANGLES = np.radians(np.arange(-52.0, 52.01, 0.5))     # 화면(±40°)보다 넓게: 밖은 '모름'
FIT_OUTLIER = 0.8          # 1차 맞춤에서 이만큼 벗어난 중심점은 버리고 다시 맞춘다
FIT_MIN_POINTS = 6
GRID_STEP = 1.0            # 중심선 꺾은선 마디 간격(s)
GRID_BACK = 15.0           # 내 차 뒤로 기억하는 길이
GRID_AHEAD = 12.0          # 마지막 중심점 너머로 늘이는 길이(직선)
GRID_MAX = 60.0
SMOOTH = 10.0              # 매끄러움 가중치(마디 2차 차분)
PRIOR_WEIGHT = 1.0         # 이전 프레임 중심선(내 차 움직임만큼 옮김)의 가중치. 중심점 하나 = 1
PRIOR_WEIGHT_FAR = 0.05    # 이전 프레임에서도 직선으로 늘인 부분
YAW_GAIN = 0.8             # 실제 회전 ≈ 자전거 모형 v·tanδ/L × YAW_GAIN / (1 + YAW_UNDERSTEER·v²)
YAW_UNDERSTEER = 0.0      # 정답 정보로 다시 재면(8맵 2.7만 프레임) GAIN 1.0, UNDERSTEER 2e-4가 맞다(2초 방향 오차 p90
                          # 10.6° → 2.4°). 그런데 128맵 주행에서는 나아지지 않아(아래 실험 스위치 참고) v04 값을 쓴다
ROAD_LOST_TIME = 0.5       # 중심점을 이만큼 못 찾으면 도로를 잃은 것으로 본다
ROAD_LOST_DISTANCE = 0.0   # 또는 못 본 채 이만큼 달리기 전까지는 이전 중심선을 믿는다(실험: 8m. 0이면 시간만 본다)
WIDTH_INIT = 4.3           # 차로 폭 W 초깃값. 맵 안에서 일정(3.6~5.0m)
WIDTH_MIN, WIDTH_MAX = 3.5, 5.1
WIDTH_EMA = 0.05
WIDTH_MIN_PAIRS = 5        # 양 끝이 다 보인 원이 이만큼 있어야 폭을 잰다

# ---- 차량 검출·추적 ----
VEH_MIN_COLUMNS = 3        # 이보다 좁은 덩어리는 버린다
VEH_SPLIT_X = 3.0          # 이웃 열의 바닥 거리 차가 이보다 크면 다른 차량
OBJ_SPEED = 6.0 / 3.6      # 방해 차량 기준 속도(spec 7.2절)
TRACK_GATE = 4.0           # 기억한 차량 구간과 이만큼 안에서 겹치면 같은 차량
TRACK_LOST_TIME = 0.5      # 화각 안에 있어야 하는데 이만큼 안 보이면 지운다
TAN_HALF_FOV = math.tan(math.radians(40.0))
VEH_MAX_SPAN = 3.4         # 차량 한 대의 횡범위 상한(폭 2.6m + 흔들림). 넘으면 횡범위를 믿지 않는다
VEH_MIN_SPAN = 0.5         # 이보다 좁게 보인 덩어리로는 새 차량을 만들거나 횡범위를 고치지 않는다(오토바이 폭 0.75m)
TRACK_JUMP = 3.0           # 여러 번 본 차량의 뒷면 위치가 한 프레임에 이보다 많이 바뀌면 그 관측은 버린다
MOTO_GROWTH = 0.0         # 오토바이를 못 본 시간 1초마다 좌우로 넓히는 양(m). 0.4는 느리기만 하고 안전 이득 없음(v04)
MOTO_GROWTH_MAX = 0.8
TRACK_JUMP_ACCEPT = 10    # 그런 관측이 연속 이만큼(0.2초) 오면 기억이 틀린 것으로 보고 받아들인다
HEIGHT_RANGE = (4.0, 35.0) # 차량 높이는 이 거리(카메라 기준) 안에서 위가 화면에 다 들어올 때만 잰다
# 차종별 길이 상한(spec 7.1절, 기준값 × 1.05). 길이는 옆면이 잘 안 보여 직접 재기 어렵다: 폭·높이로 차종을 가린다.
# 바닥 접점은 뒷바퀴라 뒷면보다 뒤 오버행만큼 멀게 잡히고, 높이도 그만큼 크게 나온다(트럭 3.1m → 4.4m,
# 트레일러 3.8m → 6.2m, 2026-12-11 seed 6000009). 그래서 트럭·버스·트레일러는 '큰 차' 하나로 묶는다.
MOTO_SPAN = 1.3            # 보인 횡범위가 이보다 좁으면 오토바이(폭 0.75~0.8m)
CAR_SPAN = 2.15            # 높이를 모를 때: 이보다 좁으면 승용차(폭 1.8~1.95m)
CAR_HEIGHT = 2.6           # 잰 높이가 이보다 낮으면 승용차(1.45~1.8m, 지붕이 카메라보다 낮아 1.5 이하로 나온다)
LENGTH_MOTO, LENGTH_CAR, LENGTH_BIG = 2.3, 4.9, 12.6
OVERHANG_MOTO, OVERHANG_CAR, OVERHANG_BIG = 0.3, 0.8, 2.5   # 바닥 접점(뒷바퀴)에서 뒷면까지 여유
WIDTH_MOTO, WIDTH_CAR, WIDTH_BIG = 0.85, 2.05, 2.65        # 차종별 충돌 박스 폭 상한(spec 7.1절 × 1.05)

# ---- 계획: 경로 ----
CLEARANCE = 0.55           # 차량과 내 차 옆면 사이 횡방향 여유
CLEARANCE_MOTO_EXTRA = 0.6   # 오토바이는 흔들리고(0.55m 이하) 옆에 있을 때 차로를 바꿔 1~1.4m/s로 다가온다: 더 둔다.
                           # 192맵: 0.25 → 0.6에서 충돌 37 → 30, 깨끗한 완주 154 → 161, 랩 +4초(1.0은 오히려 나쁨)
TARGET_MARGIN = 1.3        # 목표는 경계보다 이만큼 안쪽(좁으면 빈 통로 가운데). 0.3/0.8/1.3 비교에서 1.3이 충돌·완주·시간 모두 최선(2026-12-12)
D_PREF = 0.0              # 차량이 없을 때 있을 자리 = 도로 중앙. 중앙선을 밟아도 감점이 없다(spec 9.3절)
RETURN_LENGTH = 15.0       # 차량을 지난 뒤 중앙으로 돌아가는 최소 거리
DETECTION_RANGE = 30.0     # 기억에 없는 이번 프레임 검출을 계획에 넣는 거리
CROSS_MAX = 1.0            # 이미 차량 옆인데 이보다 많이 옆으로 옮겨야 하면 가로지르지 않고 선다
LONG_MARGIN = 1.2          # 차량 앞뒤로 더 두는 거리
EDGE_MARGIN = 0.5          # 내 차 옆면과 도로 끝 사이 여유(네 바퀴가 도로 안에). 추정 오차로 잔디에 오래 머물던 것을 줄인다(0.35 → 0.5)
A_LAT_CHANGE = 12.0        # 차로 변경 경로의 횡가속도(코사인 모양). 192맵: 9 → 12에서 완주 187 → 189,
                           # 깨끗 161 → 164, 충돌 30 → 29, 랩 78.9 → 77.1초(v07). 늦게 피하면 오래 옆에 붙어 간다
CHANGE_MIN_LENGTH = 6.0

# ---- 계획: 속도 ----
V_MAX = 100.0 / 3.6
A_LAT_CURVE = 14.0         # 곡선 속도 √(a/κ). 정답 정보 실험은 30까지 됐다(evolution 5절)
A_BRAKE = 25.0             # 계획에 쓰는 감속도. 실제는 100→0km/h 0.4초(약 70m/s²)
V_NO_ROAD = 25.0 / 3.6     # 도로를 못 찾았을 때(실험: 10km/h는 128맵에서 차이 없음)
V_CREEP = 15.0 / 3.6       # 막혔을 때 앞차 뒤에서
STOPPED_SPEED = 0.3        # 이보다 느리면 서 있는 것으로 센다(실격 판정은 0.1m/s 미만 5초)
STOP_RESCUE_TIME = 3.5     # 이만큼 서 있으면 아주 천천히라도 움직인다
V_RESCUE = 2.0 / 3.6       # 방해 차량 최저 속도 3km/h보다 느리게
EMERGENCY_GAP = 2.5       # 경로 위 차량 바닥 접점 앞에서 남길 거리(앞 범퍼 기준). 큰 차는 뒤 오버행이 있다

# ---- 신호 ----
SIGNAL_PIXELS = 4          # 패널 색 픽셀이 이만큼 있으면 본 것으로 친다(약 110m)
STOP_LINE_PIXELS = 10
STOP_LINE_SHARE = 0.45     # 그 행 도로 픽셀 중 정지선 비율(도로를 가로지르는 띠)
STOP_LINE_RANGE = 26.0     # 이보다 먼 정지선은 믿지 않는다(행 해상도, vision 문서 평가 범위)
STOP_LINE_CONFIRM = 2      # 같은 자리(±1.5m)에서 연속 이만큼 보여야 정지선으로 인정
PANEL_TO_LINE_MAX = 18.0   # 정지선은 패널보다 12~18m 앞에 있다(전략 4.3절). 패널만 보일 때 가장 가까운 경우로 가정
STOP_HOLD = 1.5            # 정지선 앞 이 거리에 앞 범퍼를 세운다
RED_MEMORY = 1.5           # 빨간불을 이만큼 못 보면(패널을 놓쳤으면) 빨강 상태를 푼다
GREEN_CONFIRM = 3          # 빨강 없이 초록이 연속 이만큼 보여야 초록으로 바뀐 것으로 본다(초록 오토바이 오인 방지)
SIGNAL_ROW_MARGIN = 3      # 패널(높이 2.5~3.5m)은 카메라(1.5m)보다 높아 늘 지평선 위에 보인다. 그 아래 행은 세지 않는다
SIGNAL_TRIGGER_DISTANCE = 15.0  # 앞 범퍼가 정지선에서 이 안에 들면 신호가 3초 뒤 초록이 된다(spec 8절)
SIG_LAUNCH = 0             # 1: 초록 시각에 맞춰 미리 출발(정지선을 고속으로 통과)
SIGNAL_WAIT = 3.0          # 15m 진입 뒤 초록까지(spec 8절)
SIG_RETRO = 0              # 1: 15m 진입 시각을 최신 정지선 추정과 주행 기록으로 다시 계산
SIG_MARGIN = 0.1           # 초록 뒤 이만큼 늦게 정지선에 닿게
SIG_ACCEL = 55.0           # 출발 가속(m/s², 실측 약 46보다 크게 잡아 일찍 닿지 않게)
SIG_DECEL = 0.0            # >0: 신호 정지 감속도(m/s²). 15m 진입 전부터 이걸로(실제 제동 약 70)
SIG_PANEL_DECEL = 0.0      # >0: 패널로만 어림한 정지선 감속도
SIG_HOLD = 9.0             # 초록 시각을 알면 정지선 이만큼 앞에 선다(0→100km/h 거리 8.4m)
SIG_LINE_GAP = 0.3         # 정지선까지 이 여유
SIGNAL_GREEN_DELAY = 4.0   # 그 시각부터 이만큼(3초 + 여유) 지나기 전에는 패널이 안 보여도 빨강을 유지한다
RED_WAIT_CREEP = 3.5       # 빨간불에 이만큼 서 있었는데 정지선이 멀면 천천히 다가간다(5초 정지 종료 방지)
V_CREEP_SIGNAL = 4.0 / 3.6

# ---- 제어: Pure Pursuit (전략 4.6절) ----
LOOK_K = 0.30              # 주시 거리 = clip(k·v, min, max), 뒷바퀴 축 기준
LOOK_MIN, LOOK_MAX = 6.5, 15.0

# ---- 실행 ----
LOG_EVERY = 50             # 프레임마다 stderr 한 줄
FALLBACK_SPEED = 20.0      # 예외가 나면 이 속도(km/h) 이하로

# ---------- 실험 스위치 (2026-12-12 밤 루프). 모두 끈 상태 = v04 동작 ----------
# 도로 추정은 정확해졌지만(내 차 횡위치 오차 1m 넘는 프레임 5.7% → 0.3%, 차량 뒤 저속에서 28% → 2%) 128맵 합계는
# 나빠졌다: 모두 켬 완주 117/128·충돌 27 vs v04 124·24. 큰 차량 바로 뒤에서 도로를 잃고 벗어나는 실패가 늘었다.
# 하나씩 끈 결과(완주/충돌): 매끄러움 107/23, 중심점 117/38, 잃음 처리 115/26, 기억 처리 121/41, 회전 모형 121/31.
# 기억 처리만 v04에 더하면 119/29. 다시 쓰려면 큰 차량 가림에서 도로를 잃는 문제를 먼저 풀어야 한다.
SCAN_EDGE_NORMAL = False   # 도로 중심점: 양 끝 현의 가운데 / 한 끝 + 이전 중심선 법선 W (False: 원을 따라 각도)
SMOOTH_HIDDEN_REL = False  # 안 보이는 가까운 구간의 매끄러움을 이전 중심선 대비 보정량에 건다 (False: 마디 자체)
SCAN_GATE_LOST_OPEN = False  # 도로를 잃으면 기대 각도 제한 없이 다시 찾는다. v07에 이것만 켜면 128맵 충돌 13 → 18(안 씀)
TRACK_FOV_ROAD = False     # 기억 차량이 화각 안인지 도로 모델로 구한 차체 좌표로 판단 (False: s, d로)
TRACK_PIECE_FILTER = False # 기억 횡범위에서 1m 넘게 떨어진 조각은 합치지 않는다
TRACK_LATERAL_GATE = 0.0   # 전체가 보인 검출은 기억과 횡으로 이만큼 안이어야 같은 차량(0: 끔. 1.5는 119/34)
CURVE_PROFILE = False      # 곡선 속도: 보이는 구간 최대 곡률을 지금 바로(False) / 곡선까지 제동 거리를 더해(True)
                           # v07에 켜면 128맵 랩 77.8 → 69.1초지만 완주 127 → 119, 충돌 13 → 25(차량 뒤에서 도로를 잃음)
CURVE_DECEL = 15.0         # CURVE_PROFILE에서 곡선까지 쓰는 감속도(m/s²). 실제 제동은 약 70
CURVE_LEAD = 5.0           # 이 거리 안의 곡선은 제동 여유 없이
MOTO_STICKY = 0            # 오토바이로 이만큼 본 기억은 승용차로 바뀌어도 오토바이 여유를 둔다(0: 끔). 10은 64맵에서 나쁨. 가까이서 차로를
                           # 바꾸는 오토바이는 비스듬해 횡범위가 1.8m로 보여 승용차가 되고 여유가 빠졌다(seed 7000001, 7000009)

# 주행 파이프라인 선택: "v07"(이 파일과 world·planning·control) 또는 "v2"(autodrive/v2/, docs/assignment3_v2_design.md)
PIPELINE = "v07"

# ---- 멈칫 고치기 실험 (aiad-pass, 2026-12-13). 모두 0 = v07 그대로 ----
CHANGE_MODE = 0            # 1: 차로 변경 길이를 횡가속 대신 L = K(v)·√h (facts 5.6, 속도와 거의 무관). K는 CHANGE_K_LOW~CHANGE_K
CHANGE_K_LOW, CHANGE_K = 7.0, 10.0
PASS_EDGE = 0              # 1: 지나는 목표를 도로 중앙 대신 바깥 끝 쪽(해결안 2: 반대 차로 바깥에 붙어 지남)
REST_LANE = 0.0            # >0: 차량을 지난 뒤 도로 중앙 대신 방금 지난 차량의 차로 쪽 W·REST_LANE 로(다음 차는 반대 차로)
EGO_NEAR = 0.0             # >0: 이 거리 안에 지금 보이는 차량은 횡위치를 도로 모델 대신 내 차 기준(카메라 횡거리)으로 잰다.
                           # 느릴 때 내 차 근처 중심선이 1m 넘게 틀려, 옆 공간이 있는데도 '비켜야 한다'고 보고 6km/h로 기었다(seed 6000004)
CHANGE_BACKOFF = 0.0       # >0: 비킬 거리(window)가 이보다 짧으면 6km/h로 따라붙지 말고 3km/h로 떨어져 간격을 벌린다(6km/h 추종은 간격이 안 늘어 영영 못 비킨다)
ODO_FIX = 0                # 1: 내 차 움직임 모형 고침(2026-12-13 측정 2.2만 프레임): 회전 비 0.8 → ODO_GAIN,
                           # 차체 중심은 뒷바퀴 축을 중심으로 돌아 회전마다 옆으로 ODO_ARM·dψ 밀린다(옛 모형은 0, 옆 오차의 90%)
ODO_GAIN = 0.95
ODO_ARM = 1.5
PARTIAL_SHIFT = 0          # (aiad-pass) 화면 끝에 걸린 조각이 기억 횡범위와 1m 넘게 떨어져 연속 N번 오면 기억을 그쪽으로 옮긴다
PARTIAL_SHIFT_N = 3
LOST_REACT = 0             # (aiad-pass) 도로를 잃으면 화면의 도로 픽셀 쪽으로 조향(옛 중심선을 직선으로 믿고 풀밭으로 나가는 것 방지)
LOST_REACT_ROWS = (85, 160)
LOST_REACT_V = 12.0 / 3.6
LOST_REACT_GRASS = 0.0       # >0: 화면 가운데 1/3의 풀 비율이 이보다 클 때만(풀밭 쪽을 향할 때만) 반응
PARTIAL_EDGE = 0           # (aiad-pass) 화면 옆 끝에 걸린 조각의 안쪽(화면 가운데 쪽) 경계로 기억의 안쪽 경계를 고치고, 차종 폭보다 넓으면 바깥을 줄인다
LOST_REACT_FREE = 0        # 1: 반응 조향을 차량 없는 도로 열 구간 가운데로
ODO_GAIN_LOW, ODO_LOW_V = 0.0, 5.0   # >0: 이 속도(m/s) 아래에서 쓰는 요 비율(정답 자료: 저속·큰 조향에서 0.95~1.0)
MARK_CENTER = 0            # (aiad-pass) 원형 주사에서 양옆이 노면인 흰 표시(가운데 점선)를 중심점으로 더한다(옆 차가 도로 끝을 가릴 때 내 횡위치가 1~2m 틀리던 것)
MARK_W = 1.0
MARK_GATE = 0.6            # 이전 중심선에서 W의 이 배 안쪽만
OFFROAD_DROP = 0           # (aiad-pass) 횡범위 전체가 도로 밖(|d|>W-0.3)인 기억은 지운다(유령 큰 차가 옆에 붙어 다니며 28초 막음, seed 9000044)
# ---- (aiad-pass) 통로 계획기 planning2.py ----
PLANNER2 = 0
P2_EGO_HALF = 1.38         # 실제 충돌 반폭(facts 3.1)
P2_CLEAR = 0.35            # 차량과 내 차 옆면 사이 여유(통로 경계)
P2_CLEAR_MOTO = 0.8        # 오토바이 추가 여유(차로를 바꾸며 다가온다)
P2_LONG = 0.6              # 차량 앞뒤 여유
P2_SNAP = 1                # 자동차·큰 차 횡위치를 차로 중앙에, 폭은 차종 값
P2_SNAP_MIN = 0.2          # 중심이 W의 이 배보다 바깥이면 그쪽 차로로 본다
P2_SIDE_HYST = 0.5
P2_STEP = 0.5
P2_HORIZON = 60.0
P2_W1, P2_W2, P2_W3 = 0.0, 30.0, 60.0
P2_WREF = 0.02
P2_WHEAD = 50.0
P2_WBOUND = 1e5
P2_ITERS = 12
P2_A_PATH = 35.0           # 경로 곡률(d'')로 정하는 속도의 횡가속
P2_PATH_DECEL = 20.0
P2_PATH_LEAD = 3.0
P2_PASSES = 2
P2_SLOPE_CAP = 0.6
P2_CLEAR_MIN = 0.1
# 2차: 히트박스 분리·코너 라인
P2_SPLIT = 0               # 1: 도로 경계는 바퀴 중심 기준, 차량은 차체 기준
P2_WHEEL_HALF = 1.1        # 바퀴 중심 반폭(채점 기준, facts 3.1)
P2_EDGE_PERC = 0.35        # 내 횡위치 인식 오차 여유
P2_WHEEL_X = 1.6           # 앞뒤 바퀴의 차 중심에서 앞뒤 거리
P2_RACE = 0.0              # 1: 경로 곡률(도로 곡률 + d'')을 최소화해 코너를 편다
P2_KAPPA_BENT = 0.01       # 이보다 굽은 곳을 '곡선'으로 본다
# 3차: 곡선 여유·Pure Pursuit 안쪽 깎기 보정
P2_CURVE_EDGE = 0.0        # 곡선에서 도로 끝 여유를 이만큼 더
P2_CURVE_ROAD_ONLY = 0.0   # 0~1: 곡선 속도에서 경로 d'' 몫을 이만큼 뺀다(1: 도로 곡률만)
P2_A_CURVE_FREE = 0.0      # >0: P2_FREE_RANGE 안에 아는 차량이 없을 때의 곡선 횡가속
P2_FREE_RANGE = 40.0
P2_A_CURVE = 0.0           # >0: P2_RACE 곡선 속도에 A_LAT_CURVE 대신
PP_SAG = 0.0               # >0: Pure Pursuit 원호가 경로에서 이보다 벗어나면 주시 거리를 줄인다(m)
PP_LOOK_MIN = 4.0
# 4차: 월드 모델에 교통 규칙(facts 3·4절)
WM_PRIOR = 0               # 1: 차로 고정, 실제 길이, 같은 차로 중복 합치기
WM_LEN_CAR = 4.0           # 뒷바퀴(s_rear)에서 앞면까지. 뒤 오버행 0.8과 합쳐 4.8m
WM_LEN_BIG = 7.0           # 뒤 오버행 2.5와 합쳐 9.5m(버스 9m). 트레일러는 가까이서 본 길이로 늘린다
WM_LEN_NEAR = 15.0         # 이 거리 안에서 본 앞면만 길이에 쓴다
WM_LANE_MIN = 0.2          # 중심이 W의 이 배보다 바깥이면 그쪽 차로
WM_LANE_N = 4              # 연속 이만큼 같은 차로로 보이면 고정
WM_LANE_UNLOCK = 10        # 반대쪽으로 연속 이만큼 보이면 고정을 푼다(전체가 보인 관측만)
WM_DUP_GAP = 4.0           # 같은 차로에서 앞 차 앞면 + 이 거리 안의 기억은 같은 차량
WM_BULGE = 0               # 1: 곡선에서 차량 상자를 바깥쪽으로 넓힌다
WM_BULGE_MAX = 1.5
P2_HOLD_SIDE = 0           # 1: 옆 차량 경계를 이미 넘었으면 무시하는 대신 지금 위치에서 그 차 쪽으로 못 가게
# 5차: 칼만 필터 추적(WM_KF, WM_PRIOR와 같이)
WM_KF = 0
KF_Q_S = 0.05              # 뒷면 s 과정 잡음(m²/s). 자동차 속도는 6km/h로 일정
KF_Q_ODO = 0.03            # 내 주행 거리 오차(속도 비례, m/m)
KF_Q_C = 0.01              # 자동차 횡중심(m²/s): 차로를 안 바꾼다
KF_Q_C_MOTO = 0.6          # 오토바이 횡중심
KF_R_S0, KF_R_S1 = 0.3, 0.05   # 뒷면 관측 오차(m) = R0 + R1·거리
KF_R_C0, KF_R_C1 = 0.15, 0.02  # 횡중심 관측 오차
KF_R_PART = 0.5            # 화면 끝 조각으로 본 횡중심 오차
KF_RESET = 6               # 연속 이상치 이만큼이면 관측으로 다시 시작
KF_KIND_N = 6
KF_KIND_FLIP = 12
KF_LANE_PULL = 0.3         # 차로 고정 뒤 횡중심을 차로 중앙 쪽으로(0 = 중앙에 고정)
KF_LANE_DIST = 22.0        # 차로 판단에 쓰는 관측 거리 상한
KF_ROAD_CLAMP = 0.0        # >0: 자동차·큰 차 횡중심을 ±(W/2 + 이 값) 안으로
# 6차: 즉시 점프 요구 없애기, 속도는 따라갈 곡률로
P2_RAMP = 0.0              # >0: 앞 s m에서 경계를 지금 위치에서 P2_RAMP·s² 까지만 벌린다
P2_V_AVG = 0               # 1: 속도 규칙 곡률을 주시 거리 구간 평균으로
P2_V_SKIP = 0.0            # 이 거리 안의 곡률은 속도 규칙에서 뺀다(m)
P2_ALONG_HOLD = 0          # 1: 이미 옆인 차에 대해 지금 위치보다 더 벌어지라고 요구하지 않는다
# 7차: 오토바이 여유, 곡선 넓힘은 긴 차만, 최소 시간 근사
P2_MOTO_STEADY = -1.0      # >=0: 차로 중앙 근처 오토바이의 추가 여유(그 밖은 P2_CLEAR_MOTO)
P2_MOTO_LANE_TOL = 0.6
WM_BULGE_MINLEN = 0.0      # 이보다 긴 차만 차량 몫 넓힘
WM_BULGE_EGO = 1.0         # 내 차 앞 모서리 몫 배율
P2_MINT = 0                # 1: 최소 시간 근사(감속 안 걸리는 곡률은 공짜, 넘는 곡률에 벌점)
P2_MINT_FREE = 0.1
P2_MINT_W = 30.0
P2_MINT_ITERS = 3
# 8차: 경로 이어 쓰기
P2_STITCH = 0.0            # >0: 지난 프레임 경로에 끌리는 무게
P2_STITCH_SKIP = 1.0       # 지난 경로 중 이보다 앞(지금 위치 근처)은 기준으로 안 쓴다
# 인지: 헤어핀에서 앞 굽음이 반대로 뒤집히는 맞춤을 거른다
ROAD_FLIP_GUARD = 0.0      # >0: 이전·이번 곡률이 둘 다 이보다 크고 부호가 반대면 뒤집힘으로 본다
ROAD_FLIP_RANGE = (5.0, 12.0)
SCAN_SINGLE_NORMAL = False  # 한쪽 끝만 보일 때만 이전 중심선 법선 방향 W로 중심(양 끝이 보이면 원래대로). 헤어핀 안쪽 끝이 화면 밖일 때
WM_NEW_MAX = 0.0           # >0: 이 거리보다 멀거나 도로가 보인 거리 + 여유보다 먼 검출로는 새 기억을 만들지 않는다
WM_NEW_VIS_MARGIN = 3.0
# 곡선 안쪽 사각(P2_BLIND): 카메라 화각(±40°)에 한 번도 들어온 적 없는 곡선 안쪽 차로에는 차가 있다고 보고 바깥쪽으로 지난다.
# 급커브 안쪽 차로의 차량은 옆에 올 때까지 화면 밖이다(64맵 충돌 20건 중 9건)
P2_BLIND = 0              # 1: 켬
P2_BLIND_AHEAD = 15.0     # 내 차 앞 이 거리까지 사각을 본다
P2_BLIND_KAPPA = 0.04     # 이 곡률보다 굽은 곳의 안쪽만
P2_BLIND_AGE = 5.0        # 이 시간 안에 본 곳은 비었다고 믿는다
P2_BLIND_ANG = 36.0       # 이 각도 안이면 봤다(화각 반 40°)
P2_BLIND_OUTER = 0.0      # >0: 사각 구간 끝 + 이 거리 안 바깥 차로에 보이는 차가 있으면 사각을 쓰지 않는다
P2_BLIND_HALF = 1.0       # 숨은 차의 반폭(차로 중앙 기준)
P2_DEBOUNCE = 0            # >1: 곡선·경로 감속은 지난 N프레임 중 최댓값(N프레임 내내 낮을 때만 감속)
P2_DEBOUNCE_ROAD = 0       # 1: 미루기는 경로 휨 몫만(도로 곡률만으로 정한 상한은 즉시 적용)
PRIOR_HIDDEN_W = 1.0       # <1: 내 차 근처 안 보이는 구간(-PRIOR_HIDDEN_BACK ~ 가장 가까운 중심점)의 이전 중심선 무게 배율
PRIOR_HIDDEN_BACK = 5.0
ROAD_END_TRIM = 0.0        # >0: 앞 2~8m 굽음과 반대로 이만큼 넘게 휘는 먼 쪽은 끊고 직선으로(헤어핀 끝 휨)
PRIOR_HIDDEN_V = 1e9         # PRIOR_HIDDEN_W는 이 속도(m/s) 아래에서만
ONPATH_CREEP_V = 0.0       # >0(m/s): 경로 위 차량까지 간격이 ONPATH_CREEP_GAP보다 남았으면 이 속도까지는 기어간다(방해 차량은 3km/h 이상)
ONPATH_CREEP_GAP = 1.0
