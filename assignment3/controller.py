"""제출 제어 프로그램: 카메라 영상과 차량 상태를 받아 [조향, 속도]를 낸다.

주행 판단은 autodrive/ 패키지가 한다(SegNet 인식 → 장면 해석 → world model → 계획 → 제어).
입출력 규약은 템플릿과 같다.
  입력 한 줄: {"rgb": Base64, "step": n, "time": 초, "speed_kmh": 속도, "steering_deg": 조향각}
  출력 한 줄: [조향 -30~30, 속도 0~100] (stdout은 제어값 전용, 로그는 stderr)
수신 스레드는 추론 중에도 영상을 읽고, 오래된 영상을 최신 영상으로 바꾼다.
"""
import base64
import json
import os
import sys
import threading
import time
from pathlib import Path

# numpy를 불러오기 전에: 도로 모델의 작은 행렬 계산이 다중 스레드 BLAS로 수백 배 느려진다(로컬 측정 6.8ms → 0.03ms)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

condition = threading.Condition()
latest = None
finished = False


def receive():
    global latest, finished
    try:
        for line in sys.stdin:
            packet = json.loads(line)
            rgb = np.frombuffer(base64.b64decode(packet["rgb"]), dtype=np.uint8).reshape(180, 320, 3).copy()
            metric_names = ("progress", "lane_reward", "collision_count", "traffic_violations")
            debug_metrics = ({name: packet[name] for name in metric_names}
                             if all(name in packet for name in metric_names) else None)
            with condition:
                latest = (rgb, float(packet["speed_kmh"]), float(packet["steering_deg"]),
                          float(packet.get("time", packet.get("step", 0) * 0.02)), debug_metrics)
                condition.notify()
    finally:
        with condition:
            finished = True
            condition.notify()


def main():
    global latest
    started = time.perf_counter()
    # 첫 제어값을 내기 전에 모델 로드와 워밍업을 끝낸다(시뮬레이터는 첫 출력까지 기다린다)
    from autodrive.driver import load_model, make_driver
    driver = make_driver(load_model())
    print(f"[controller] ready in {time.perf_counter() - started:.1f}s, segnet on {driver.model.device}",
          file=sys.stderr, flush=True)
    threading.Thread(target=receive, daemon=True).start()
    while True:
        with condition:
            condition.wait_for(lambda: latest is not None or finished)
            if latest is None:
                return
            rgb, speed_kmh, steering_deg, sim_time, debug_metrics = latest
            latest = None
        steer, speed = driver.step(rgb, speed_kmh, steering_deg, sim_time)
        if debug_metrics is not None and driver.frames % 500 == 0:
            print(f"[controller] local metrics {debug_metrics}", file=sys.stderr, flush=True)
        print(json.dumps([float(steer), float(speed)], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
