"""RL submission controller: SegNet (camera -> class map) -> student policy distilled from an RL teacher.

stdin : one JSON per frame {"rgb": Base64, "step", "time", "speed_kmh", "steering_deg", ...}
stdout: [steer -30..30, speed 0..100] only. Logs go to stderr.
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


def emit(steer, speed):
    steer = float(steer) if math.isfinite(steer) else 0.0
    speed = float(speed) if math.isfinite(speed) else 0.0
    steer = min(30.0, max(-30.0, steer))
    speed = min(100.0, max(0.0, speed))
    print(json.dumps([steer, speed], allow_nan=False), flush=True)


def main():
    global latest
    t0 = time.perf_counter()
    from rlpkg.segnet import SegModel
    from rlpkg.student import StudentPolicy, EnsemblePolicy
    from rlpkg.guard import Guard, SteerGuard
    guard = Guard()
    sguard = SteerGuard()
    seg = SegModel(HERE / "models" / "segnet.pt")
    ens = sorted((HERE / "models").glob("student_e*.pt"))
    policy = EnsemblePolicy(ens, seg.device) if ens else StudentPolicy(HERE / "models" / "student.pt", seg.device)
    blank = np.zeros((180, 320, 3), np.uint8)
    for _ in range(10):
        policy.act(seg.predict(blank), 0.0, 0.0)
    policy.reset()
    print(f"[controller] ready in {time.perf_counter() - t0:.1f}s on {seg.device}", file=sys.stderr, flush=True)
    threading.Thread(target=receive, daemon=True).start()
    frames = 0
    while True:
        with condition:
            condition.wait_for(lambda: latest is not None or finished)
            if latest is None:
                return
            rgb, speed_kmh, steering_deg = latest
            latest = None
        try:
            m = seg.predict(rgb)
            steer, speed = policy.act(m, speed_kmh, steering_deg)
            speed = min(speed, guard.cap(m, speed_kmh, steering_deg)[0])
            steer, speed, _ = sguard.filter_cmd(m, speed_kmh, steering_deg, min(30.0, max(-30.0, float(steer))), speed)
        except Exception as error:  # never crash the run
            print(f"[controller] error {error!r}", file=sys.stderr, flush=True)
            steer, speed = 0.0, 10.0
        frames += 1
        emit(steer, speed)


if __name__ == "__main__":
    main()
