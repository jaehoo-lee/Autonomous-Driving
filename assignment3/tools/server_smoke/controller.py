"""채점 서버 환경 점검용 제어 프로그램. 주행은 하지 않는다(몇 m만 전진하고 멈춘다).

`python tools/build_zip.py --smoke`가 이 파일을 ZIP 안의 controller.py로 넣는다.
저장소의 controller.py는 건드리지 않는다.

확인하는 것
1. requirements.txt의 torch가 서버에 설치되고 import되는가
2. CUDA(서버 GPU RTX 5070 Ti)를 쓸 수 있는가
3. SegNet 가중치(models/segnet.pt)를 읽어 GPU에서 추론하는가, 한 장에 몇 ms인가
4. 서버 카메라 영상에서도 SegNet이 노면을 제대로 보는가(서버 렌더링이 로컬과 같은가)

서버 로그(stderr)가 안 보이므로, 점검 결과를 차가 전진한 거리로 표시한다.
순위 사이트는 미완주(DNF)면 주행 시간을 보여 주지 않고, 차선 유지율(도로 위에서 진행한 비율)은 보여 준다
(2026-12-11 첫 점검 제출에서 확인). 차는 정한 거리만큼 전진하고 멈추며, 5초 정지로 stop_timeout이 되어 끝난다.
값은 트랙 길이(맵마다 다름)에 따라 조금 달라진다. 오른쪽 열은 2026-12-11 로컬 측정값이다.

| 차선 유지율 | 전진 | 뜻 | 로컬 측정 |
| --- | --- | --- | --- |
| 0.00% | 0 | 제어 프로그램이 첫 제어값을 내기 전에 죽었다(torch 설치·import, 가중치 로드 실패) | |
| 약 0.1% | 1m | GPU는 되지만 첫 영상에서 노면이 너무 적게 보인다(서버 렌더링 차이 의심) | 0.11% |
| 약 0.25% | 2.5m | torch는 되지만 CUDA를 못 써서(장치 없음, 드라이버·GPU 세대 불일치) CPU로 돈다 | 0.27% |
| 약 0.5% | 5m | 모두 정상 (GPU에서 SegNet이 돌고 노면도 제대로 본다) | 0.527~0.534% (seed 5개), 충돌 0 |

시속 12km로 짧게 전진해 약 6.6초에 끝낸다. 오래 서 있으면 안 된다:
출발 지점 약 16m 뒤에도 차량이 있고(차량은 약 32m 간격으로 트랙 전체에 있다) 시속 6km로 다가온다.
전진 6초 + 정지 5초로 시험했을 때 뒤차에 받혀 충돌 1회가 났다(2026-12-11 로컬 seed 320661876).
앞차는 출발 지점에서 12m 넘게 떨어져 있고 같은 방향으로 가므로 5m 전진은 안전하다.
첫 점검 제출(정상이면 전진 0)은 0.00%였는데, 그 판에서는 정상과 시작 전 종료가 구분되지 않았다.
"""
import base64
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CREEP_KMH = 12.0                                         # 표시용 전진 속도(3.33m/s). 가속·제동은 거의 즉시다
CREEP_SECONDS = {"ok": 1.5, "cpu": 0.75, "scene": 0.3}   # 점검 결과별 전진 시간: 5m, 2.5m, 1m
ROAD_CLASSES = (2, 3, 4, 5)                              # road, lane_marking, stop_line, start_line
ROAD_MIN = 0.20  # 첫 영상 아래쪽 절반의 노면류 비율 하한. 로컬 v1 test의 1% 분위가 0.23, 중앙값이 0.82다
LOG_EVERY = 250  # 프레임. 로그는 짧게 유지한다(로컬 로그 16MiB 제한)


def log(message):
    print(f"[smoke] {message}", file=sys.stderr, flush=True)


def load_model():
    """첫 제어값을 내기 전에 모델 로드와 워밍업을 끝낸다. 시뮬레이터는 첫 출력까지 기다린다(spec 5절)."""
    started = time.perf_counter()
    log(f"python {platform.python_version()}, {platform.platform()}, "
        f"ASSIGNMENT3_DEVICE={os.environ.get('ASSIGNMENT3_DEVICE')!r}")
    import torch
    log(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}, "
        f"cuda available {torch.cuda.is_available()}, device count {torch.cuda.device_count()}")
    sys.path.insert(0, str(HERE))
    from autodrive.perception.segnet import SegModel, pick_device
    device = pick_device()  # 실제로 커널을 돌려 보고 고른다. 안 되면 CPU
    if device == "cuda":
        log(f"gpu {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}")
    model = SegModel(HERE / "models" / "segnet.pt", device=device)
    log(f"segnet on {model.device}, cuda graph {'on' if model._graph is not None else 'off'}, "
        f"load+warmup {time.perf_counter() - started:.1f}s")
    return model, model.device.type == "cuda"


condition = threading.Condition()
latest = None
finished = False


def receive():
    """템플릿과 같은 수신 스레드: 최신 영상만 남긴다."""
    global latest, finished
    try:
        for line in sys.stdin:
            packet = json.loads(line)
            rgb = np.frombuffer(base64.b64decode(packet["rgb"]), dtype=np.uint8).reshape(180, 320, 3).copy()
            with condition:
                latest = (rgb, float(packet["speed_kmh"]), float(packet["steering_deg"]))
                condition.notify()
    finally:
        with condition:
            finished = True
            condition.notify()


def latency_text(values):
    array = np.asarray(values)
    return f"mean {array.mean():.2f}ms, p95 {np.percentile(array, 95):.2f}ms, max {array.max():.2f}ms"


def main():
    global latest
    threading.Thread(target=receive, daemon=True).start()
    model, on_gpu = load_model()
    mode, started, frames, window, all_ms = None, None, 0, [], []
    while True:
        with condition:
            condition.wait_for(lambda: latest is not None or finished)
            if latest is None:
                break
            rgb, speed_kmh, _ = latest
            latest = None
        tick = time.perf_counter()
        label = model.predict(rgb)
        elapsed_ms = (time.perf_counter() - tick) * 1000
        frames += 1
        window.append(elapsed_ms)
        all_ms.append(elapsed_ms)
        if mode is None:
            road = float(np.isin(label[90:], ROAD_CLASSES).mean())
            shares = np.bincount(label.ravel(), minlength=10) / label.size
            log(f"first frame: rgb mean {rgb.reshape(-1, 3).mean(0).round(1).tolist()}, "
                f"road share (lower half) {road:.3f}, class shares {shares.round(3).tolist()}")
            mode = "cpu" if not on_gpu else ("scene" if road < ROAD_MIN else "ok")
            log(f"result: {mode} (creep {CREEP_SECONDS[mode]:.2f}s at {CREEP_KMH:.0f}km/h, then stop)")
            started = time.perf_counter()
        command_kmh = CREEP_KMH if time.perf_counter() - started < CREEP_SECONDS[mode] else 0.0
        if frames % LOG_EVERY == 0:
            log(f"frames {frames}, speed {speed_kmh:.1f}km/h, segnet {latency_text(window)}")
            window = []
        print(json.dumps([0.0, command_kmh]), flush=True)
    if all_ms:
        log(f"end: frames {frames}, segnet {latency_text(all_ms)}")


if __name__ == "__main__":
    main()
