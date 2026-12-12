"""v2 조정값(설계 docs/assignment3_v2_design.md). 단위: m, s, rad, m/s(이름에 KMH가 붙은 것만 km/h).

좌표: 도로 좌표 (s, d). s는 도로 중심선을 따라 잰 거리, d는 중심선에서 오른쪽(+)으로 잰 횡위치.
차로 폭 W = 도로 반폭(차로 중심은 ±W/2). 곡률 κ는 오른쪽으로 굽으면 +.
eval_drive/bench의 --set v2.NAME=값 으로 바꿀 수 있다.
"""
# ---- 차체 (facts 3.1, 5.4~5.5) ----
FRONT_X, REAR_X = 2.6, -2.4
HALF_WIDTH = 1.38          # 충돌 반폭(바퀴 바깥)
WHEEL_HALF = 1.1           # 도로 판정은 바퀴 중심(명세 9.3)
WHEELBASE = 3.24
REAR_AXLE_X = -1.64
STEER_LIMIT_RAD = 0.4      # 명령 ±30도 = 앞바퀴 ±0.4rad
STEER_COMMAND_MAX = 30.0
SPEED_COMMAND_MAX = 100.0
STEER_RATE = 112.5         # 조향이 따라가는 속도(명령 단위 도/초)
CURV_PER_DEG = 1.0 / 240.0 # 조향 1도당 경로 곡률(30도 → 8.1m 반경)
OBJ_SPEED = 6.0 / 3.6      # 방해 차량 진행 속도

# ---- 계획: 통로 (설계 4.1) ----
HORIZON = 60               # 경로 길이(1m 간격)
SPEEDS_KMH = (100.0, 85.0, 70.0, 55.0, 40.0, 25.0, 10.0)
PREDICT_T = 5.0            # 차량 예측을 보는 시간(초)
PREDICT_DT = 0.05
EDGE_MARGIN = 0.6          # 바퀴 중심과 도로 끝 사이 여유: |d| ≤ W − 1.1 − EDGE_MARGIN. 실제 인식 64맵: 0.25 → 0.6(+PREF_MARGIN 1.0)에서 완주 46 → 49, 충돌 67 → 56. 정답 실험대 단계 1은 0.25
MARGIN_CAR = 0.35          # 내 차 옆면(반폭 1.38)과 자동차 사이 횡 여유(추종 오차 0.2 + 인식 0.15)
MARGIN_MOTO = 0.35         # 오토바이(예측 범위는 따로 더한다)
MARGIN_STEER = 0.07        # 앞바퀴를 꺾으면 반폭이 커지는 몫(10도에서 +0.07)
MARGIN_LONG = 1.0          # 앞뒤 여유(옆에 있는 시간 창을 넓힌다)
MARGIN_TIGHT = 0.12        # 통로가 좁아 위 여유로는 안 될 때 쓰는 최소 횡 여유
EDGE_TIGHT = 0.05

# ---- 계획: 경로 (설계 4.2) ----
L_MIN_K = 10.0             # 옆 이동 h에 필요한 전이 길이 L_min = K·√h (100km/h). 13→10: 128맵 랩 47.5→43.0초, 충돌 10→5 (v2_log)
L_MIN_K_LOW = 7.0          # 정지 근처의 K. 코사인 전이 곡률 (h/2)(π/L)² ≤ 1/9.5(최소 회전 반경 8.1m + 여유)가 되는 값.
                           # K는 속도에 비례해 이 값에서 L_MIN_K까지 오른다(추종 오차는 조향 지연 몫이라 속도에 비례, facts 5.6)
L_PREF_FACTOR = 1.5        # 자리가 있으면 이만큼 길게(부드럽게) 옮긴다
L_MAX = 40.0
PREF_MARGIN = 1.0          # 통로 폭에 남는 자리가 있으면 경계에서 이만큼 안쪽을 목표로(단계 1은 0.4, 실제 인식은 내 차 d가 차량 반대쪽으로 0.5~1m 틀려 넓힘)
CENTER_PULL = 0.3          # 통로 안 목표를 통로 가운데 쪽으로 당기는 비율(설계 4.2 "여유가 남으면 가운데 쪽")
KAPPA_LIM = 0.115          # 도로 곡률 구간: 경로 곡률 κ/(1 − κd) 상한(조향 30° = 1/8m = 0.125에 여유)
KAPPA_BASE = 6.0          # 곡률: 방향각 차이를 보는 길이(m), 삼각 창 폭은 두 배
CURVE_EDGE_K = 6.0         # 곡선 바깥 도로 끝 여유 = K·(|κ| − CURVE_EDGE_FROM)
CURVE_EDGE_FROM = 0.02
ZONE_SOFT = 1              # 곡률 구간을 못 지키는 경로를 버리지 않고 벌점만(인식 곡률·횡위치 잡음에 계획이 통째로 막혔다)
W_ZONE = 5.0
ZONE_SPLIT = 8             # 곡률 구간을 이 길이(m)마다 나눈다
SLOPE_MAX = 0.1            # 첫 전이에 잇는 지금 기울기(tanψ) 상한
PATH_SLOPE_MAX = 0.0       # 전이 경로 기울기 상한(0: 끔). 인식은 차가 도로와 크게 틀어지면 방향을 놓친다
CONTINUITY = 1             # 1: 지난 계획의 지금 자리 값에서 다시 짠다(측정과 REANCHOR 넘게 벌어지면 측정값에서)
REANCHOR = 1.5          # 계획 연속을 끊고 측정값에서 다시 짜는 차이. 실제 인식은 내 차 근처 d가 느린 곡선에서 1m 틀려 0.5면 매번 다시 짜며 끝으로 밀렸다(6M 32맵 완주 15~19 → 21, v2_log 단계 2)
FIRST_BUFFER = 1.0         # 첫 전이는 옆 구간 시작보다 이만큼 앞에서 끝낸다
D_REST = 0.0               # 차량이 없으면 돌아갈 자리(도로 중앙)
ALONG_TOL = 0.05           # 이미 옆에 있는 차량: 지금 위치가 통로 밖으로 이만큼 넘어도 받아들인다
COMMIT_DIST = 20.0         # 차량이 이 거리 안이면 지날 쪽을 고정한다
HYSTERESIS = 0.3           # 지금 조합 가산점(옮기는 양 m 단위)
W_SLACK = 2.0              # 통로 여유가 GOOD_SLACK보다 적을 때 벌점 기울기
GOOD_SLACK = 0.4
MAX_BOXES = 4              # 조합을 다 볼 차량 수(그 너머는 넓은 쪽 고정)

# ---- 계획: 속도 (설계 4.3) ----
V_MAX = 100.0 / 3.6
VISIBLE_T = 0.3            # 보이는 거리 > v·VISIBLE_T + VISIBLE_MIN 이어야 한다
VISIBLE_MIN = 5.0
A_LAT_CURVE = 0.0          # 곡선 속도 제한 √(a/κ). 0이면 끔(설계 4.3: 비교용 스위치)
FOLLOW_GAP = 3.0           # 통로가 없을 때 앞 차량 뒷면과 내 앞 범퍼 사이 남길 거리
FOLLOW_MAX = 40 / 3.6       # 따라가기 속도 상한(경로가 10km/h 기준이라)
FOLLOW_STOP_GO = 0         # 1: 간격이 있으면 FOLLOW_MIN 이상, 없으면 선다. 64맵(6M·7M): 1은 완주 40·충돌 81, 0은 46·67이라 끔
FOLLOW_MIN = 12 / 3.6
FOLLOW_PREPOS = 1.0          # 0: 따라가며 미리 옮기지 않는다, 0.5: 옮기되 도로 끝에서 FOLLOW_PREPOS_EDGE 떼어, 1: 원래대로
FOLLOW_PREPOS_EDGE = 0.8
A_FOLLOW = 20.0            # 따라갈 때 쓰는 감속도
V_CREEP = 3.0 / 3.6        # 서지 않기 위한 최저 속도(5초 정지 종료 방지)
STOP_RESCUE_TIME = 3.0

# ---- 신호 (설계 4.4) ----
SIGNAL_ZONE = 15.0         # 앞 범퍼가 정지선 이 안에 들면 3초 뒤 초록(명세 8)
GREEN_WAIT = 3.0
HOLD = 9.5                 # 이 거리 앞에 선다(최대 제동 3.9m + 지연)
HOLD_NEAR = 1.5            # 먼 자리(HOLD)가 뒤에서 오는 차량과 겹치면 정지선 바로 앞에 선다(날아 출발 이득은 약 0.3초뿐)
SPOT_STEP = 0.25           # 신호 정지 횡위치 후보 간격(m)
A_STOP = 70.0              # 정지 계획 감속도(실제 약 90, 지연 포함 66~70)
ACCEL = 48.0               # 출발 가속(0→99km/h 0.6초·9.2m)
CMD_DELAY = 0.04           # 명령 지연(1~2스텝)
LAUNCH_MARGIN = 0.12       # 초록 이 시간 뒤에 정지선을 넘는다
SIGNAL_RANGE = 120.0

# ---- 제어 (설계 5.1) ----
LOOK_MODE = 4              # 0: 고정 LOOK_FIXED, 1: clip(LOOK_K·v, LOOK_MIN, LOOK_MAX), 2: 곡률 피드포워드 + 피드백(내 차 좌표), 3: 도로 좌표 추종
LOOK_FIXED = 6.5
LOOK_K = 0.30
LOOK_MIN, LOOK_MAX = 6.5, 15.0
DELAY_COMP = 0.03          # 지연 보상: 이만큼 앞으로 굴린 자리에서 조향을 계산한다
FF_K_D = 0.15              # 모드 2: 횡오차 이득(1/m²·m)
FF_K_PSI = 0.9             # 모드 2: 방향오차 이득
FF_PREVIEW = 0.12          # 모드 2: 곡률을 볼 미리보기 시간(초)
TR_LAMBDA = 0.25           # 모드 3(도로 좌표 추종): 횡오차가 줄어드는 공간 주파수(1/m). 이득 k_d = λ², k_ψ = 2ζλ
TR_ZETA = 0.9
TR_OMEGA = 3.0             # 모드 3: 시간 대역 상한(rad/s). λ = min(TR_LAMBDA, TR_OMEGA/v)
TR_DELAY = 0.05            # 모드 3: 명령 지연 + 조향 속도 제한을 보는 예측 시간(초)
TR_PREVIEW = 0.04          # 모드 3: 곡률 피드포워드를 이만큼 더 앞(초)에서 읽는다
TR_KBASE = 4.0             # 모드 3: 피드포워드 도로 곡률을 재는 길이(m, 가운데 창). 0이면 계획용(삼각 12m)
FF_GAIN = 1.0              # 모드 4: 경로 옆 이동 곡률 d'' 피드포워드 비율
FF_SPAN = 2.0              # 모드 4: d''를 재는 간격(m)
TRANS_K = 0.01             # 곡률 급변 추종 오차(m) = TRANS_K·Δκ·v²: 옆 구간을 그만큼 넓힌다(빠를수록 넓다 → 느린 후보가 뽑힌다)
TRANS_PRE = 12.0           # m, 옆 구간 앞 이만큼에서 시작한 곡률 변화까지 본다
TRANS_MIN_V = 30 / 3.6     # 이보다 느리면 무시
RATE_ENV = 0               # 조향 속도 한계를 미리 반영: 앞으로 필요한 조향에 제때 닿을 수 있는 범위로 명령을 묶는다
STEER_RATE = 112.5         # 명령 단위 도/초(시뮬레이터 1.5/s ÷ 0.4 × 30)
RATE_SHARE = 2.0           # 1이면 곡선 시작점에서 다 꺾고, 2면 전이의 절반을 앞당긴다(오차를 앞뒤로 나눈다)
RATE_DELAY = 0.04          # 초, 명령에서 바퀴까지 지연
RATE_SPAN = 0.5            # 초, 앞으로 볼 시간
RATE_TOL = 6.0             # 도, 필요 조향과 이만큼까지는 PP 되먹임에 맡긴다
RATE_KGRID = 0             # 0: 계획의 곡률 격자(삼각 창), 1: 제어용 상자 격자
FF_MIN_V = 60 / 3.6        # 모드 4: 이 속도 아래에서는 Pure Pursuit만(짧은 전이는 곧게 늘인 주시점이 놓친다)

# ---- 안전 검사 (설계 5.3) ----
SAFETY = 0                 # 0이면 끈다
# 조향 중 가속 제한: 가속하며 꺾으면 곡률이 0.6~0.8배로 준다(facts). 제동은 곡률을 줄이지 않는다.
ACC_STEER_FREE = 6.0       # 조향(도)이 이보다 작으면 제한 없음
ACC_STEER_FULL = 14.0      # 이보다 크면 가속 폭을 ACC_GAP_MIN으로
ACC_GAP_MIN = 1.0          # km/h, 목표−현재 속도 차(페달 = 차/15)
CHECK_T = 0.5
CHECK_DT = 0.05
A_BRAKE = 70.0
SAFETY_HALF = 1.38         # 굴려 볼 때 내 차 반폭

# ---- 실행 ----
LOG_EVERY = 50
FALLBACK_SPEED = 20.0

# ---- 상태 추정 (설계 3절). 값은 v07 world.py 설정에서 옮겨 왔다(v07 파일과 독립) ----
S_RATIO_MIN, S_RATIO_MAX = 0.7, 1.4
YAW_MODEL = 0              # 1: 장면 해석기에 줄 내 차 회전을 페달에 따른 비로(driver.ego_motion_pedal), 0: v07 ego_motion(비 0.8 고정)
YAW_HOLD = 0.95
# 내 차 근처(카메라가 못 보는 곳) 중심선: 보이는 첫 자리 s_r에서 기억한 곡률로 거꾸로 적분해 다시 만든다(v2_log 단계 2)
HIDDEN_FIX = 0             # 1: 아래 방식으로 다시 만든다. 기억 곡률이 틀려(모델 곡률이 직선으로 번짐) 6M 32맵 21 → 16, 끔
HIDDEN_S_MIN, HIDDEN_S_MAX = 5.0, 9.0   # s_r 범위(가장 가까운 중심점 + HIDDEN_PAD를 이 안으로)
HIDDEN_PAD = 0.5
HIDDEN_STEP = 0.5
HIDDEN_BACK = 8.0          # 내 차 뒤로 이만큼까지 다시 만든다(그 너머는 직선으로 늘인다)
KMEM_BINS = 128            # 곡률 기억 칸 수(1m 칸, 고리)
KMEM_OBS = (5.0, 15.0)     # 이 거리에서 본 곡률만 기억한다
KMEM_ALPHA = 0.3
KMEM_SMOOTH = 3          # 기억할 곡률: 마디 곡률을 이만큼 평균   # 도로 기준 적분 ds/(v·dt)의 범위(인식이 튈 때 막는다)
TRACK_GATE = 4.0           # 기억한 차량 구간과 이만큼 안에서 겹치면 같은 차량
TRACK_LOST_TIME = 0.5      # 화각 안에 있어야 하는데 이만큼 안 보이면 지운다
TAN_HALF_FOV = 0.8390996   # tan 40°
VEH_MAX_SPAN = 3.4
VEH_MIN_SPAN = 0.5
TRACK_JUMP = 3.0
TRACK_JUMP_ACCEPT = 10
HEIGHT_RANGE = (4.0, 35.0)
MOTO_SPAN = 1.3
CAR_SPAN = 2.15
CAR_HEIGHT = 2.6
# 차종별 뒷면~앞면 길이 상한(명세 7.1 × 1.05). 큰 차는 높이로 나눈다: 트럭 3.1·버스 3.2m(길이 ≤ 9.45) / 트레일러 3.8m(12.6)
LENGTH_MOTO, LENGTH_CAR, LENGTH_BIG, LENGTH_TRAILER = 2.3, 4.9, 9.5, 12.6
TRAILER_HEIGHT = 3.45      # 잰 높이가 이 이상이면 트레일러. 높이를 모르면 트레일러로 본다
LENGTH_FROM_BACK = 1       # 1: 앞면 = 뒷면 + 길이(뒷면 = 접점 − 오버행). 0: v07처럼 앞면 = 접점 + 길이
OVERHANG_MOTO, OVERHANG_CAR, OVERHANG_BIG = 0.3, 0.8, 2.5
WIDTH_MOTO, WIDTH_CAR, WIDTH_BIG = 0.85, 2.05, 2.65
LONG_MARGIN = 1.2          # 지울 때: 차량 앞면이 내 뒤 범퍼보다 이만큼 뒤로 가면
CAM_X = 1.2
STOPPED_SPEED = 0.3
# 오토바이 예측
MOTO_FIT_T = 1.0           # 횡속도: 최근 이만큼의 관측 횡중심을 직선 회귀
MOTO_FIT_MIN = 10          # 관측 수가 이보다 적으면 횡속도 0
MOTO_VD_DEAD = 0.4         # m/s, 이보다 작은 횡속도는 0(흔들림·잡음)
MOTO_VD_MAX = 2.7
MOTO_WOBBLE = 0.1          # 예측 횡범위에 더하는 몫(양쪽)
MOTO_GROW = 0.4            # 못 본 시간(age) 1초마다 양쪽으로 넓히는 양(m)
MOTO_GROW_MAX = 1.2
MOTO_SUDDEN = 0.2          # 반대 차로 쪽으로 1초에 이만큼(기습 변경 몫, 설계 3.2)
MOTO_SUDDEN_MAX = 0.6
MOTO_TARGET_PAD = 0.2      # 변경 목표 차로 중심을 넘어 이만큼까지만 간다고 본다
CAR_BULGE = 1              # 곡선에서 차체 끝 튀어나옴을 예측 횡범위에 더한다
# 신호 (v07 world.py)
STOP_WIDTH = 0.7           # 정지선 띠 폭: 인식은 가까운 끝, 위반 판정은 띠 가운데
STOP_LINE_CONFIRM = 2
PANEL_TO_LINE_MAX = 18.0
RED_MEMORY = 1.5
GREEN_CONFIRM = 3
SIGNAL_GREEN_DELAY = 4.0
V_NO_ROAD = 25 / 3.6       # 도로를 잃었을 때 속도 상한(v07과 같음)

# ---- 멈칫 고치기 (aiad-pass, 2026-12-13) ----
PH_FILTER = 1              # 1: 안쪽 끝이 도로 끝 PH_IN 안까지 못 들어온 검출·트랙은 버린다(차체 윗부분이 떠 보여 도로 밖으로 잡힌 유령)
PH_IN = 0.6                # 실제 차량 안쪽 끝은 |d| ≤ W − 0.9(바깥 끝 ≥ 0.2 안쪽, 폭 ≥ 0.71)
BIG_UNKNOWN_LEN = 0        # 1: 높이를 모르는 큰 차는 트레일러(12.6) 대신 버스·트럭 길이(트레일러는 0.8%뿐)
DECIDE_T = 0.0             # >0: 속도를 정할 때 실행 가능해야 하는 상자는 s_a < DECIDE_T·v + DECIDE_MIN 안의 것만(먼 차량은 나중에)
DECIDE_MIN = 12.0
REST_MODE = 0              # 0: 차량이 없으면 도로 중앙, 1: 마지막에 지난 차량의 차로 쪽(다음 차는 반대 차로라 미리 비킨다)
REST_FRAC = 0.5            # REST_MODE 1: 그 차로 쪽으로 W·REST_FRAC(차로 중앙 = 0.5)
PASS_EDGE = 0              # 1: 지날 때 목표를 차량에서 멀리(통로 바깥 끝 쪽, 차량 끝 + 반폭 + PASS_CLEAR까지)
PASS_CLEAR = 1.0
VD_RANGE = 0.0             # >0: 오토바이 횡속도는 이 거리(m) 안에서 본 관측으로만 잰다(멀면 횡위치 잡음이 커 ±2.7m/s 가짜 차로 변경)
VD_SPAN = 0.2              # 횡속도 회귀에 필요한 관측 시간 폭(초)
LOW_H = 0.0                # >0: 잰 높이(중앙값)가 이보다 낮은 트랙은 버린다(오토바이 최저 1.15m, 조각 오검출 0.2~0.3m)
LANE_SIDE = 0              # 1: 지날 쪽을 차로 규칙으로 정한다(차량 차로의 반대편). 그쪽 통로가 없을 때만 다른 쪽
FIRST_EARLY = 0            # 1: 첫 전이를 지금부터 시작해 옆 구간 앞까지 길게(미리 비킨다)
ACC_FLOOR = 0.0            # >0: 이 속도(km/h) 아래에서는 조향 중 가속 제한을 풀어 준다(느리게 기며 크게 꺾다 갇히는 고리)
