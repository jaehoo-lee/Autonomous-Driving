"""SegModel 추론 지연 측정(개발 도구, 제출 ZIP 제외).

주행 중처럼 계속 돌려 클럭이 오른 상태에서 잰다(시간 기준 예열).
예: python bench.py --weights ../../models/segnet.pt
"""
import argparse
import time

import numpy as np
import torch

from common import load_split  # noqa: F401  (경로 설정)
from autodrive.perception.segnet import SegModel


def measure(model, frames, seconds_warmup, repeats, sync):
    start = time.perf_counter()
    k = 0
    while time.perf_counter() - start < seconds_warmup:
        model.predict(frames[k % len(frames)])
        k += 1
    times = []
    for i in range(repeats):
        if sync:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(frames[i % len(frames)])
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return np.percentile(times, 50), np.percentile(times, 90), np.percentile(times, 99)


def stages(model, frame, repeats=300):
    """전처리(전송 포함) / 신경망 / 후처리(argmax·복사) 시간을 CUDA 이벤트로 나눠 잰다."""
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    parts = []
    with torch.inference_mode():
        for _ in range(repeats):
            events[0].record()
            x = model._tensor(frame)
            events[1].record()
            y = model.net(x)
            events[2].record()
            y.argmax(1).to(torch.uint8).cpu().numpy()
            events[3].record()
            torch.cuda.synchronize()
            parts.append([events[i].elapsed_time(events[i + 1]) for i in range(3)])
    return np.median(np.array(parts), axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--cpu-repeats", type=int, default=100)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, (8, 180, 320, 3), dtype=np.uint8)
    for fuse, graph in ((False, False), (True, False), (True, True)):
        model = SegModel(args.weights, device="cuda", fuse=fuse, cuda_graph=graph)
        p50, p90, p99 = measure(model, frames, 3.0, args.repeats, True)
        pre, net, post = stages(model, frames[0])
        print(f"GPU fp16 fuse={fuse} graph={model._graph is not None}: p50 {p50:.2f} ms, p90 {p90:.2f}, p99 {p99:.2f}"
              f" | eager stages pre {pre:.2f} / net {net:.2f} / post {post:.2f} ms", flush=True)
        del model
    for threads in (torch.get_num_threads(), 4):
        torch.set_num_threads(threads)
        model = SegModel(args.weights, device="cpu", fuse=True)
        p50, p90, p99 = measure(model, frames, 2.0, args.cpu_repeats, False)
        print(f"CPU fp32 fuse=True threads={threads}: p50 {p50:.1f} ms, p90 {p90:.1f}, p99 {p99:.1f}", flush=True)


if __name__ == "__main__":
    main()
