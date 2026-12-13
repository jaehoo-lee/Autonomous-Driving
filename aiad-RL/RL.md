# 과제3 학습 기반 주행 (aiad-RL)

카메라 한 대만 보고 달리는 과제3 컨트롤러를 **모방학습(DAgger)** 으로 만든 버전이다. 차선 이탈·충돌·신호 위반 없이 랩 타임을 줄이는 것이 목표다.

## 결과 (현재 제출 후보 v9)

| 항목 | 값 |
|---|---|
| 256맵 평균 랩 (시드 7000000·8000000부터 128맵씩) | 51.2초 |
| 최고 기록 (실시간, seed 6000005) | 39.8초, 충돌·위반 없음 |
| 256맵 중 깨끗한 맵 / 충돌 / 신호 위반 | 215 / 26 / 0 |

## 구조

```
카메라 → SegNet(분할 맵) → 학생 CNN(최근 분할 맵 + 속도·조향) → [steer, speed]
                                  ↓
                     안전 가드(guard.py)가 속도·조향을 덮어씀
```

- `assignment3/` : 제출용. 루트에 `launch.py`, `controller.py`, `rlpkg/`, `models/segnet.pt`, `models/student.pt`
  - `rlpkg/student.py` : 학생 CNN 추론 (여러 모델 평균 `EnsemblePolicy`도 있음)
  - `rlpkg/guard.py` : 카메라만 쓰는 안전장치
    - `Guard` : 신호 래치(빨간불 보면 정지선 앞에서 멈춤, 3초 규칙), 현재 조향 원호를 따라 앞차와 거리를 재서 속도 상한
    - `SteerGuard` : 조향 후보 22개를 1초 앞까지 굴려 차량 픽셀과 겹치면 피하는 조향으로 바꾸거나 정지, 2초 넘게 막히면 풀어 줌, 저속에서 도로 이탈 검사
- `rl/` : 학습 코드
  - `gtteacher.py` : 교사. 시뮬레이터 정답 상태를 보는 v2 플래너(`rl/gtplan`, drive-v2 6699d2e 스냅샷). `GT_SET="MARGIN_LONG=0.0"` 처럼 설정을 덮어쓸 수 있음
  - `dagger_v2.py` : DAgger. 학생이 가드를 켠 채 직접 달리고, 매 프레임 교사 명령을 라벨로 저장해 다시 학습
  - `eval_student.py` : 128맵 일괄 평가 (실시간 launch.py와 ±1초 이내로 일치)
  - `eval_gt.py`, `sweep_gt.sh` : 교사 설정 스윕
  - `ppo.py` 등 : 초기에 시도한 PPO(정답 상태 입력). 54초에서 멈춰 버림

## 진행 과정 요약

1. PPO 교사 → 54초 정체. 기존 v2 GT 플래너를 교사로 바꿈 (교사 평균 약 46초)
2. 학생 DAgger 반복 + 가드 보강(신호 래치, 막힘 해제, 저속 도로 검사, 조향 원호 앞차 거리) → 약 54초
3. 학생 여러 개 평균(앙상블) → 52.9초 (v8)
4. 교사 앞뒤 여유 `MARGIN_LONG` 1.0 → 0m (교사 256맵 46.4 → 43.5초, 충돌도 감소) 후 학생 재학습 → 51.2초 (v9)

## 남은 문제

- 교사가 핸들을 6° 넘게 꺾는 동안 가속을 막는 제한 때문에, 코너에서 앞차 뒤에 붙으면 10km/h로 오래 기어감 (seed 60000)
- 학생은 교사를 흉내 내므로 교사(43.5초)보다 빨라지기 어려움

## 실행

```powershell
cd aiad-RL\assignment3
..\..\assignment1\.venv\Scripts\python.exe launch.py --seed 6000005
```

학습: `GT_SET="MARGIN_LONG=0.0" python rl/dagger_v2.py --name g8 --rounds 6 --frames 120000 --workers 12 --guard 2 --betas 0 --init <시작 모델> --lr 1e-4 --epochs 2` (aiad-RL 폴더에서)
