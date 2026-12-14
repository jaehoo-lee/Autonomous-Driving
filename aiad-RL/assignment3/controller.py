"""Submission controller: SegNet (camera -> class map) -> recurrent policy -> red-signal guard.

stdin : one JSON per frame {"rgb": Base64, "step", "time", "speed_kmh", "steering_deg", ...}
stdout: [steer -30..30, speed 0..100] only. Logs go to stderr. Local debug metrics in the packet are not read.
"""
import base64
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

condition = threading.Condition()
latest = None
finished = False


def receive():
    """Keep only the newest frame. The number of frames received drives the decision rate and the guard timers."""
    global latest, finished
    count = 0
    try:
        for line in sys.stdin:
            packet = json.loads(line)
            rgb = np.frombuffer(base64.b64decode(packet["rgb"]), dtype=np.uint8).reshape(180, 320, 3).copy()
            step = count  # own frame counter: only rgb, speed and steering are read from the packet
            count += 1
            with condition:
                latest = (rgb, float(packet["speed_kmh"]), float(packet["steering_deg"]), step)
                condition.notify()
    finally:
        with condition:
            finished = True
            condition.notify()


def emit(steer, speed):
    steer = float(steer) if math.isfinite(steer) else 0.0
    speed = float(speed) if math.isfinite(speed) else 0.0
    print(json.dumps([min(30.0, max(-30.0, steer)), min(100.0, max(0.0, speed))], allow_nan=False), flush=True)


def main():
    global latest
    t0 = time.perf_counter()
    from rlpkg.driver import Driver
    driver = Driver(HERE)
    print(f"[controller] ready in {time.perf_counter() - t0:.1f}s on {driver.seg.device}", file=sys.stderr, flush=True)
    threading.Thread(target=receive, daemon=True).start()
    spent, frames, errors = 0.0, 0, 0
    while True:
        with condition:
            condition.wait_for(lambda: latest is not None or finished)
            if latest is None:
                return
            rgb, speed_kmh, steering_deg, step = latest
            latest = None
        t = time.perf_counter()
        try:
            steer, speed = driver.act(rgb, speed_kmh, steering_deg, step)
        except Exception as error:  # never crash the run
            errors += 1
            if errors < 20:
                print(f"[controller] error {error!r}", file=sys.stderr, flush=True)
            steer, speed = 0.0, 10.0
        emit(steer, speed)
        spent += time.perf_counter() - t
        frames += 1
        if frames % 500 == 0:
            print(f"[controller] {frames} frames, mean {spent / frames * 1e3:.2f} ms", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
