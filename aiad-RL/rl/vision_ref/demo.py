"""SegNet 시연 영상(개발 도구, 제출 ZIP 제외).

정답 기반 자동 운전(gen_drive.autopilot)으로 한 바퀴를 달리며, 모델이 매 프레임 무엇을 보는지 보여 준다.
모델은 운전하지 않는다(아직 controller.py에 연결하지 않았다). 정답(env 내부 값)은 운전, 장면 고르기, 오답 표시에만 쓴다.

화면: 카메라 | 모델 출력(+ 차량 상자·거리) | 오답 픽셀(빨강)
장면: 출발 직후, 신호 앞 80m~뒤 12m, 앞차 40m 안인 구간만 담는다(나머지는 건너뛴다).

예: python demo.py --show
    python demo.py --weathers night --max-signal 300 --show
"""
import argparse
import math
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from common import CLASSES, MODELS_DIR, PALETTE, RUNS_DIR, WEATHERS, colorize
import gen_data as G
from gen_drive import autopilot, project
from evaluate import ground_distance
from label_renderer import LabelRenderer, downsample_labels
from preview import save
from autodrive.perception.segnet import SegModel

DEMO_BASE = 5_000_000  # 주행 회귀용 범위(1천만 미만). 학습·평가 seed와 겹치지 않는다.
SCALE = 2
VEHICLE = CLASSES.index("vehicle")
STOP = CLASSES.index("stop_line")
RED, GREEN = CLASSES.index("signal_red"), CLASSES.index("signal_green")


def pick_seed(weather, base):
    seed = base
    while G.map_layout(seed)["weather"] != weather:
        seed += 1
    return seed


def vehicle_boxes(label, min_px=30):
    count, _, stats, _ = cv2.connectedComponentsWithStats((label == VEHICLE).astype(np.uint8), connectivity=8)
    return [tuple(stats[i, :4]) for i in range(1, count) if stats[i, 4] >= min_px]


def signal_state(label, min_px=6):
    red, green = int((label == RED).sum()), int((label == GREEN).sum())
    if max(red, green) < min_px:
        return "-"
    return "RED" if red >= green else "GREEN"


def stop_distance(label, min_px=20):
    rows = np.nonzero((label == STOP).any(axis=1))[0]
    if (label == STOP).sum() < min_px or len(rows) == 0:
        return None
    return ground_distance(int(rows.max()))


def text(image, message, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(image, message, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(image, message, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def legend(width):
    bar = np.zeros((26, width, 3), np.uint8)
    x = 8
    for name, color in zip(CLASSES, PALETTE):
        cv2.rectangle(bar, (x, 7), (x + 12, 19), tuple(int(c) for c in color), -1)
        text(bar, name, (x + 16, 18), 0.42)
        x += 22 + 9 * len(name)
    return bar


def compose(rgb, pred, truth, info):
    h, w = rgb.shape[:2]
    big = lambda image: cv2.resize(image, (w * SCALE, h * SCALE), interpolation=cv2.INTER_NEAREST)
    camera = big(rgb)
    seg = big(colorize(pred))
    for x, y, bw, bh in vehicle_boxes(pred):
        cv2.rectangle(seg, (x * SCALE, y * SCALE), ((x + bw) * SCALE, (y + bh) * SCALE), (255, 255, 0), 2)
        dist = ground_distance(y + bh - 1)
        if math.isfinite(dist):
            text(seg, f"{dist:.0f}m", (x * SCALE, max(14, y * SCALE - 4)), 0.5, (255, 255, 0))
    wrong = pred != truth
    gray = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB) // 2
    gray[wrong] = (255, 40, 40)
    errors = big(gray)
    text(camera, "camera (model input)", (8, 20))
    text(seg, "model output", (8, 20))
    text(errors, f"wrong pixels: {wrong.mean() * 100:.2f}%", (8, 20))
    row = np.concatenate([camera, seg, errors], axis=1)
    bar = np.zeros((58, row.shape[1], 3), np.uint8)
    stop = stop_distance(pred)
    line1 = (f"{info['weather']}  seed {info['seed']}  t={info['t']:.1f}s  {info['speed']:.0f} km/h  "
             f"model {info['ms']:.2f} ms")
    signal_ok = info["sig_pred"] == info["sig_true"]
    line2 = (f"signal: model {info['sig_pred']} / truth {info['sig_true']}   "
             f"vehicles: model {info['veh_pred']} / truth {info['veh_true']}   "
             f"stop line: {'-' if stop is None else f'{stop:.1f} m'}")
    text(bar, line1, (10, 22), 0.6)
    text(bar, line2, (10, 48), 0.6, (255, 255, 255) if signal_ok else (255, 80, 80))
    return np.concatenate([row, bar, legend(row.shape[1])], axis=0)


def title_card(shape, lines):
    card = np.zeros(shape, np.uint8)
    for i, line in enumerate(lines):
        text(card, line, (40, 120 + 50 * i), 1.1 if i == 0 else 0.75, thick=2 if i == 0 else 1)
    return card


def run_weather(model, env, label_cam, weather, seed, args, emit):
    env.reset(seed=seed)
    scenario = env.scenario
    geo = G.RoadGeometry(env.track, env.half_width)
    label_cam.build(env.track, env.road_poly, scenario)
    signal = scenario["signals"][0]
    rng = np.random.default_rng([seed, 7])
    state, s_car, hold = {}, 0.0, 0
    budget = {"signal": args.max_signal, "other": args.max_other}
    stats = dict(frames=0, ms=[], wrong=[], sig_frames=0, sig_ok=0, veh_true=0, veh_pred=0)
    termination = None
    for _ in range(args.steps):
        position = np.asarray(env.car.hull.position, float)
        s_car, d_car = project(geo, position, s_car)
        rgb, _, terminated, truncated, info = env.step(autopilot(env, geo, s_car, d_car, rng, state))
        if terminated or truncated:
            termination = info["termination_reason"]
            break
        step = env.step_count
        stop = G._wrap(signal["stop_s"] - (s_car + G.FRONT_BUMPER), geo.length)
        timeline = env._traffic_timeline
        travel = timeline.travel[min(step, timeline.steps)] % geo.length
        near_vehicle = any(-5 < G._wrap(t - s_car, geo.length) < 40 for t in travel)
        kind = "signal" if -12 < stop < 80 else ("other" if near_vehicle or step < 150 else None)
        hold = 25 if kind else max(hold - 1, 0)
        kind = kind or ("other" if hold else None)
        speed_kmh = env.vehicle_state()["speed_kmh"]
        every = args.every * (5 if speed_kmh < 1.0 else 1)  # 신호 대기 중에는 드물게 담는다
        if kind is None or budget[kind] <= 0 or step % every:
            if budget["signal"] <= 0 and budget["other"] <= 0:
                break
            continue
        budget[kind] -= 1
        started = time.perf_counter()
        pred = model.predict(rgb)
        ms = (time.perf_counter() - started) * 1000
        truth = downsample_labels(label_cam.render(env.car, step))
        sig_true = signal_state(truth) if (truth == RED).sum() + (truth == GREEN).sum() >= 6 else "-"
        frame_info = dict(weather=weather, seed=seed, t=step * G.FinalDrivingEnv.dt, ms=ms,
                          speed=speed_kmh, sig_pred=signal_state(pred), sig_true=sig_true,
                          veh_pred=len(vehicle_boxes(pred)), veh_true=len(vehicle_boxes(truth)))
        emit(compose(rgb, pred, truth, frame_info), frame_info)
        stats["frames"] += 1
        stats["ms"].append(ms)
        stats["wrong"].append(float((pred != truth).mean()))
        if sig_true != "-":
            stats["sig_frames"] += 1
            stats["sig_ok"] += frame_info["sig_pred"] == sig_true
        stats["veh_true"] += frame_info["veh_true"]
        stats["veh_pred"] += frame_info["veh_pred"]
    result = env.metrics.result()
    stats.update(progress=round(result["progress"], 1), collisions=result["collision_count"],
                 violations=result["traffic_violations"], termination=termination, steps=env.step_count)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weathers", default=",".join(WEATHERS))
    parser.add_argument("--seed-base", type=int, default=DEMO_BASE)
    parser.add_argument("--steps", type=int, default=7000)
    parser.add_argument("--every", type=int, default=2, help="몇 step마다 한 프레임(50Hz/2 = 25fps)")
    parser.add_argument("--max-signal", type=int, default=230)
    parser.add_argument("--max-other", type=int, default=200)
    parser.add_argument("--weights", default=str(MODELS_DIR / "segnet.pt"))
    parser.add_argument("--out", default=str(RUNS_DIR / "demo"))
    parser.add_argument("--show", action="store_true", help="돌리는 동안 창으로 보여 준다")
    args = parser.parse_args()

    model = SegModel(args.weights)
    env = G.FinalDrivingEnv(render_camera=True)
    label_cam = LabelRenderer()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # cv2.VideoWriter는 한글 경로를 못 쓰므로 임시 폴더에 쓰고 옮긴다.
    tmp_dir = Path(tempfile.mkdtemp(prefix="segdemo_"))
    blank = compose(np.zeros((180, 320, 3), np.uint8), np.zeros((180, 320), np.uint8), np.zeros((180, 320), np.uint8),
                    dict(weather="", seed=0, t=0, ms=0, speed=0, sig_pred="-", sig_true="-", veh_pred=0, veh_true=0))
    shape = blank.shape
    writer = None
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(tmp_dir / "demo.mp4"), cv2.VideoWriter_fourcc(*codec), 25, (shape[1], shape[0]))
        if writer.isOpened():
            print(f"video codec: {codec}", flush=True)
            break
    stills, show = [], args.show

    def emit(frame, info=None):
        nonlocal show
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        writer.write(bgr)
        if show:
            try:
                cv2.imshow("SegNet demo (q: close window)", bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    cv2.destroyAllWindows()
                    show = False
            except cv2.error as error:
                print(f"창을 띄울 수 없어 영상만 저장한다: {error}", flush=True)
                show = False

    summary = []
    for weather in args.weathers.split(","):
        seed = pick_seed(weather, args.seed_base)
        # 대표 장면: 신호가 보이는 마지막(가장 가까운) 프레임, 차량이 가장 많이 보이는 프레임
        best = {"signal": (-1, None), "vehicle": (-1, None)}

        def emit_and_keep(frame, info, best=best):
            emit(frame)
            panel = 0 if info["sig_true"] == "-" else 1 + info["t"] / 1000
            for key, score in (("signal", panel), ("vehicle", info["veh_true"])):
                if score > best[key][0]:
                    best[key] = (score, frame)

        for _ in range(25):
            emit(title_card(shape, [f"{weather}  (seed {seed})", "driven by ground-truth autopilot;",
                                    "the model only watches the camera"]))
        started = time.time()
        stats = run_weather(model, env, label_cam, weather, seed, args, emit_and_keep)
        stills.extend(frame for _, frame in best.values() if frame is not None)
        ms = np.array(stats["ms"])
        line = (f"{weather:7s} seed {seed}: frames {stats['frames']}, wrong px {np.mean(stats['wrong']) * 100:.2f}%, "
                f"signal state {stats['sig_ok']}/{stats['sig_frames']} frames, "
                f"vehicle boxes model {stats['veh_pred']} / truth {stats['veh_true']}, "
                f"model p50 {np.median(ms):.2f} ms p90 {np.percentile(ms, 90):.2f} ms | autopilot: progress "
                f"{stats['progress']}%, collisions {stats['collisions']}, end {stats['termination']} "
                f"({time.time() - started:.0f}s)")
        print(line, flush=True)
        summary.append(line)

    writer.release()
    cv2.destroyAllWindows()
    video = out_dir / "demo.mp4"
    shutil.move(str(tmp_dir / "demo.mp4"), video)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    sheet = save(np.concatenate(stills, axis=0), out_dir / "demo_stills.png")
    (out_dir / "demo_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"video  {video}\nstills {sheet}")


if __name__ == "__main__":
    main()
