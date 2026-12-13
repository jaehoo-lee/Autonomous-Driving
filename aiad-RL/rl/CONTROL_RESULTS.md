# DAgger 주행 제어 비교

기준 커밋은 rl-dagger의 f15a58b8a05986c22d4a51a807df42ab3c3cfa88이다. 모델 2개는 원본과 동일하다.
제출 코드에서는 RGB와 차량 상태만 사용한다. rl/ 아래 실험 파일은 제출 ZIP에서 제외한다.

## 실험 조건

bench_masks.py는 과제 물리 엔진에서 도로와 장애물 형상을 320×180 분할 맵으로 투영해 학생 CNN에 입력한다.
차량은 상자 형태로 근사하며 RGB, SegNet 오차, 날씨, 실시간 추론 지연은 재현하지 않는다.
과제 채점 서버나 팀의 실제 카메라 256맵 결과와 직접 비교할 수 없다.
15개 시드는 후보 선택에도 사용했다. 독립적인 최종 평가로 해석하지 않는다.

| 지표 | 원본 | 선택한 후보 | 여유 0.35m 실험 |
|---|---:|---:|---:|
| 완주 | 14/15 | 15/15 | 15/15 |
| 각 버전 완주 평균(초) | 56.25 | 53.71 | 60.72 |
| 충돌 | 2 | 1 | 0 |
| 신호 위반 | 0 | 0 | 0 |

원본과 선택한 후보가 모두 완주한 14개 맵의 평균은 56.25초에서 53.06초로 단축됐다.
10개 맵에서 빨라졌고 4개에서 느려졌다. 원본은 8000000에서 62.28초에 도로 이탈로 종료됐다.
선택한 후보는 9100015에서 충돌이 1회 남았다. 60000에서는 4.24초 느려졌다.
넓은 여유 후보는 SteerGuard의 margin_lat만 0.25에서 0.35로 조정했다.

## 재현

aiad-RL 폴더에서 실행한다. 모의 평가는 CPU PyTorch와 pygame-ce, 과제 물리 환경이 필요하다.
아래 첫 명령은 팀 저장소에 변경분을 적용했을 때 기준 파일을 꺼낸다.

```powershell
git show f15a58b8:aiad-RL/assignment3/rlpkg/guard.py | Set-Content -Encoding utf8 reference_guard.py
$seeds = 60000,6000005,7000000,8000000,8000001,8000002,8000003,7000001,7000002,9100010,9100011,9100012,9100013,9100014,9100015
python rl/test_guard_priority.py
python rl/bench_masks.py --baseline reference_guard.py $seeds
python rl/bench_masks.py $seeds
```

실제 카메라 검증은 원본 저장소에서 과제 의존성과 CUDA 환경을 갖추고 아래 명령을 실행한다.
기본 평가 옵션은 가드를 끄므로 세 가지를 모두 켠다.

```powershell
python rl/eval_student.py assignment3/models/student.pt --gsig 1 --gveh 1 --gst 1 --base 9100010 --n 6 --w 1
```
