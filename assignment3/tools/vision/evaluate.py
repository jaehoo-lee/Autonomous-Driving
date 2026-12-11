"""SegNet 성능 평가(개발 도구, 제출 ZIP 제외).

제출 코드의 추론 래퍼(autodrive.perception.segnet.SegModel)를 그대로 써서 test 분할을 평가하고,
목표값(TARGETS)과 비교해 PASS/FAIL을 낸다. 학습에는 test를 쓰지 않는다.
예: python evaluate.py --data v1 --weights ../../models/segnet.pt --tag r1
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from common import CLASSES, NUM_CLASSES, RUNS_DIR, WEATHERS, load_split, overlay
from autodrive.perception.segnet import CLASS_INDEX, SegModel
from preview import grid, save

C = CLASS_INDEX
HORIZON = 90 - 190.7 * math.tan(math.radians(8))  # 약 63.2행
CRITICAL = (C["lane_marking"], C["stop_line"], C["vehicle"], C["signal_red"], C["signal_green"])

# 목표값: 뒤 단계(차선 맞춤, 차량 거리, 신호 판단)가 믿고 쓸 수 있는 수준으로 정했다.
TARGETS = {
    "iou.sky": 0.98, "iou.grass": 0.98, "iou.road": 0.98, "iou.lane_marking": 0.88, "iou.stop_line": 0.85,
    "iou.start_line": 0.85, "iou.vehicle": 0.93, "iou.signal_red": 0.80, "iou.signal_green": 0.80,
    "iou.structure": 0.75,
    "weather_gap": 0.02,                  # 최악 날씨 mIoU가 전체보다 이만큼 이상 낮으면 FAIL
    "lane_iou.near": 0.93, "lane_iou.mid": 0.88,
    "vehicle.recall": 0.99, "vehicle.bottom_err_median_px": 1.0, "vehicle.bottom_err_p95_px": 2.0,
    "vehicle.fp_per_100": 1.0,
    "signal.state_acc": 0.995, "signal.fp_rate": 0.005,
    "stop.recall": 0.99, "stop.bottom_err_median_px": 1.0, "stop.fp_rate": 0.005,
    "latency.gpu_ms": 3.0,
}
LOWER_IS_BETTER = {"weather_gap", "vehicle.bottom_err_median_px", "vehicle.bottom_err_p95_px", "vehicle.fp_per_100",
                   "signal.fp_rate", "stop.bottom_err_median_px", "stop.fp_rate", "latency.gpu_ms"}


def ground_distance(row):
    """행 → 카메라 앞 지면 거리(m). 지평선 위면 inf."""
    yn = (row + 0.5 - 90) / 190.7
    theta = math.radians(8)
    den = math.sin(theta) + yn * math.cos(theta)
    return math.inf if den <= 0 else 1.5 * (math.cos(theta) - yn * math.sin(theta)) / den


def iou_from(matrix):
    tp = np.diag(matrix).astype(np.float64)
    denom = matrix.sum(0) + matrix.sum(1) - tp
    return np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)


def conf_matrix(gt, pred):
    return np.bincount(gt.reshape(-1).astype(np.int64) * NUM_CLASSES + pred.reshape(-1),
                       minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def band_iou(gt, pred, cls, rows):
    g, p = gt[:, rows] == cls, pred[:, rows] == cls
    inter, union = np.logical_and(g, p).sum(), np.logical_or(g, p).sum()
    return float(inter / union) if union else float("nan")


def vehicle_metrics(gt, pred, min_area=30):
    recalls, errors, fps, total_gt = [], [], 0, 0
    for g_frame, p_frame in zip(gt, pred):
        g_mask = (g_frame == C["vehicle"]).astype(np.uint8)
        p_mask = (p_frame == C["vehicle"]).astype(np.uint8)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(g_mask, connectivity=8)
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if area < min_area:
                continue
            total_gt += 1
            inside = comp == k
            covered = p_mask[inside].mean()
            recalls.append(covered >= 0.5)
            if covered >= 0.5:
                gt_bottom = y + h - 1
                x0, x1 = max(0, x - 2), min(320, x + w + 2)
                y0, y1 = max(0, y - 2), min(180, y + h + 4)
                rows = np.nonzero(p_mask[y0:y1, x0:x1].any(1))[0]
                errors.append(abs((y0 + rows.max()) - gt_bottom) if len(rows) else 99)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(p_mask, connectivity=8)
        for k in range(1, n):
            if stats[k][4] >= min_area and g_mask[comp == k].mean() < 0.2:
                fps += 1
    errors = np.array(errors, float)
    return {"vehicle.recall": float(np.mean(recalls)) if recalls else float("nan"),
            "vehicle.bottom_err_median_px": float(np.median(errors)) if len(errors) else float("nan"),
            "vehicle.bottom_err_p95_px": float(np.percentile(errors, 95)) if len(errors) else float("nan"),
            "vehicle.fp_per_100": 100.0 * fps / len(gt), "vehicle.count": total_gt}


def signal_metrics(gt, pred, min_gt=6, min_pred=3):
    correct, visible, fp, absent = 0, 0, 0, 0
    for g_frame, p_frame in zip(gt, pred):
        g_red, g_green = (g_frame == C["signal_red"]).sum(), (g_frame == C["signal_green"]).sum()
        p_red, p_green = (p_frame == C["signal_red"]).sum(), (p_frame == C["signal_green"]).sum()
        if g_red + g_green >= min_gt:
            visible += 1
            truth = "red" if g_red >= g_green else "green"
            guess = "none" if p_red + p_green < min_pred else ("red" if p_red >= p_green else "green")
            correct += guess == truth
        elif g_red + g_green == 0:
            absent += 1
            fp += (p_red + p_green) >= min_gt
    return {"signal.state_acc": correct / max(visible, 1), "signal.fp_rate": fp / max(absent, 1),
            "signal.visible_frames": visible}


NEAR_ROW = 75  # 이 행 아래(카메라 앞 약 24.5m 안). 정지선은 이 거리 안에서 정지 위치를 맞추는 데 쓴다.


def stop_metrics(gt, pred, min_gt=20, heading_ok=None):
    """정지선 검출. 목표는 '가까움(바닥 행 ≥ NEAR_ROW) + 차가 도로 방향을 보고 있음(|방향 오차| ≤ 35°)'에만 쓴다.
    정지선은 신호 접근 중 정지 위치를 맞추는 데만 쓰기 때문이다. 먼 정지선(패널로 판단)과
    옆·뒤를 보는 자세(복구 상태)는 참고값으로 따로 낸다."""
    if heading_ok is None:
        heading_ok = np.ones(len(gt), bool)
    hits = {"near": 0, "far": 0, "offpose": 0}
    visible = {"near": 0, "far": 0, "offpose": 0}
    errors, fp, absent = [], 0, 0
    for g_frame, p_frame, ok in zip(gt, pred, heading_ok):
        g_rows = np.nonzero((g_frame == C["stop_line"]).any(1))[0]
        p_mask = p_frame == C["stop_line"]
        g_count = (g_frame == C["stop_line"]).sum()
        if g_count >= min_gt:
            band = ("near" if ok else "offpose") if g_rows.max() >= NEAR_ROW else "far"
            visible[band] += 1
            p_rows = np.nonzero(p_mask.any(1))[0]
            if p_mask.sum() >= 10:
                hits[band] += 1
                if band == "near":
                    errors.append(abs(int(p_rows.max()) - int(g_rows.max())))
        elif g_count == 0:
            absent += 1
            fp += p_mask.sum() >= 30
    errors = np.array(errors, float)

    def rate(band):
        return hits[band] / visible[band] if visible[band] else float("nan")
    return {"stop.recall": rate("near"),
            "stop.recall_far": rate("far"),
            "stop.recall_offpose": rate("offpose"), "stop.visible_frames_offpose": visible["offpose"],
            "stop.bottom_err_median_px": float(np.median(errors)) if len(errors) else float("nan"),
            "stop.bottom_err_p95_px": float(np.percentile(errors, 95)) if len(errors) else float("nan"),
            "stop.fp_rate": fp / max(absent, 1), "stop.visible_frames": visible["near"],
            "stop.visible_frames_far": visible["far"]}


def abnormal_mask(data):
    """실주행 프레임 중 비정상 상태: 차량과 맞닿음, 방향 35° 넘게 돔, 도로 밖 2m 넘게."""
    lateral, psi = data["pose"][:, 1], data["pose"][:, 2]
    veh = data["vehicles"]
    contact = ((np.abs(veh[..., 0] - 0.1) < veh[..., 4] / 2 + 2.5 + 0.4)
               & (np.abs(veh[..., 1]) < veh[..., 3] / 2 + 1.25 + 0.4)).any(1)
    return contact | (np.abs(psi) > np.radians(35)) | (np.abs(lateral) > 7.0)


def latency(weights, device, repeats):
    """주행 중처럼 계속 돌려 클럭이 오른 상태에서 잰다(시간 기준 예열). 반환: (중앙값, 90%) ms."""
    model = SegModel(weights, device=device)
    frame = np.random.default_rng(0).integers(0, 255, (180, 320, 3), dtype=np.uint8)
    start = time.perf_counter()
    while time.perf_counter() - start < (3.0 if device == "cuda" else 1.0):
        model.predict(frame)
    times = []
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model.predict(frame)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times)), float(np.percentile(times, 90))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--cpu-repeats", type=int, default=30)
    args = parser.parse_args()
    out_dir = RUNS_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_split(args.data, args.split, with_meta=True)
    rgb, gt, weather = data["rgb"], data["label"], data["weather"]
    model = SegModel(args.weights, device="cuda")
    pred = np.concatenate([model.predict(rgb[i:i + 64]) for i in range(0, len(rgb), 64)])

    metrics = {}
    matrix = conf_matrix(gt, pred)
    iou = iou_from(matrix)
    for name, value in zip(CLASSES, iou):
        metrics[f"iou.{name}"] = float(value)
    metrics["miou"] = float(np.nanmean(iou))
    # 날씨별 mIoU: 그 날씨에서 픽셀이 MIN_SUPPORT 이상인 클래스만 평균한다.
    # 몇십 픽셀뿐인 클래스(예: 멀리 스친 출발선)의 IoU가 평균을 좌우하지 않게 하려는 것이다. 빠진 클래스는 기록한다.
    min_support = 2000
    weather_miou, excluded = {}, {}
    for w, name in enumerate(WEATHERS):
        mask = weather == w
        if not mask.any():
            continue
        cm = conf_matrix(gt[mask], pred[mask])
        values = iou_from(cm)
        support = cm.sum(1)
        weather_miou[name] = float(np.nanmean(np.where(support >= min_support, values, np.nan)))
        excluded[name] = {CLASSES[i]: int(support[i]) for i in range(NUM_CLASSES) if 0 < support[i] < min_support}
        for cls, value in zip(CLASSES, values):
            metrics[f"weather.{name}.iou.{cls}"] = float(value)
    full = float(np.nanmean(np.where(matrix.sum(1) >= min_support, iou, np.nan)))
    metrics.update({f"miou.{k}": v for k, v in weather_miou.items()})
    metrics["weather_gap"] = full - min(weather_miou.values())
    metrics["weather_excluded_classes"] = excluded
    if "vehicles" in data:
        abnormal = abnormal_mask(data)
        metrics["abnormal_frames"] = int(abnormal.sum())
        for part, mask in (("normal", ~abnormal), ("abnormal", abnormal)):
            if mask.any():
                metrics[f"{part}.miou"] = float(np.nanmean(iou_from(conf_matrix(gt[mask], pred[mask]))))
                part_stop = stop_metrics(gt[mask], pred[mask])
                metrics[f"{part}.stop.recall"] = part_stop["stop.recall"]
                metrics[f"{part}.stop.fp_rate"] = part_stop["stop.fp_rate"]
                metrics[f"{part}.iou.stop_line"] = float(iou_from(conf_matrix(gt[mask], pred[mask]))[C["stop_line"]])
    top = int(math.ceil(HORIZON))
    metrics["lane_iou.near"] = band_iou(gt, pred, C["lane_marking"], slice(90, 180))   # 약 10.7m 안
    metrics["lane_iou.mid"] = band_iou(gt, pred, C["lane_marking"], slice(75, 90))     # 약 10.7~24.5m
    metrics["lane_iou.far"] = band_iou(gt, pred, C["lane_marking"], slice(top, 75))    # 약 24.5m 밖
    metrics.update(vehicle_metrics(gt, pred))
    metrics.update(signal_metrics(gt, pred))
    heading_ok = np.abs(data["pose"][:, 2]) <= np.radians(35) if "pose" in data else None
    metrics.update(stop_metrics(gt, pred, heading_ok=heading_ok))
    metrics["latency.gpu_ms"], metrics["latency.gpu_p90_ms"] = latency(args.weights, "cuda", 1000)
    metrics["latency.cpu_ms"], metrics["latency.cpu_p90_ms"] = latency(args.weights, "cpu", args.cpu_repeats)
    support = {name: int(v) for name, v in zip(CLASSES, matrix.sum(1))}
    metrics["class_support_px"] = support

    # 실패 사례: 중요 클래스에서 틀린 픽셀이 많은 프레임
    critical_gt = np.isin(gt, CRITICAL)
    critical_pred = np.isin(pred, CRITICAL)
    wrong = ((gt != pred) & (critical_gt | critical_pred)).sum((1, 2))
    rows = []
    for i in np.argsort(-wrong)[:8]:
        error = np.zeros_like(rgb[i])
        error[(gt[i] != pred[i])] = (255, 0, 0)
        rows.append([rgb[i], overlay(rgb[i], gt[i]), overlay(rgb[i], pred[i]), error])
    gallery = save(grid(rows, 2), out_dir / f"worst_{args.split}.png")

    verdicts = {}
    for key, target in TARGETS.items():
        value = metrics.get(key, float("nan"))
        # 클래스 IoU는 그 분할에 그 클래스가 min_support 픽셀 이상 있을 때만 판정한다(날씨별 평균과 같은 기준).
        if key.startswith("iou.") and support[key[4:]] < min_support:
            verdicts[key] = "N/A"
            continue
        if value != value:  # NaN: 판정할 프레임이 없다(예: 정지선이 없는 분할)
            verdicts[key] = "N/A"
            continue
        if key == "weather_gap" or key in LOWER_IS_BETTER:
            ok = value <= target
        else:
            ok = value >= target
        verdicts[key] = "PASS" if ok else "FAIL"
    report = dict(data=args.data, split=args.split, weights=str(Path(args.weights).resolve()), metrics=metrics,
                  targets=TARGETS, verdicts=verdicts, frames=int(len(gt)), worst_frames_png=str(gallery))
    (out_dir / f"eval_{args.split}.json").write_text(json.dumps(report, indent=1))

    print(f"frames {len(gt)} | mIoU {metrics['miou']:.4f}")
    for key in TARGETS:
        note = ""
        if verdicts[key] == "N/A":
            note = f"  support {support[key[4:]]}px" if key.startswith("iou.") else "  no applicable frames"
        print(f"  {verdicts[key]:<4}  {key:<30} {metrics[key]:.4f}  (target {'<=' if key in LOWER_IS_BETTER else '>='} "
              f"{TARGETS[key]}){note}")
    print(f"  info  latency.gpu p90 {metrics['latency.gpu_p90_ms']:.2f}ms | cpu p90 {metrics['latency.cpu_p90_ms']:.1f}ms")
    print(f"  info  lane_iou.far {metrics['lane_iou.far']:.4f} | stop.bottom_err_p95 {metrics['stop.bottom_err_p95_px']:.1f}px"
          f" | stop.recall_far {metrics['stop.recall_far']:.4f} ({metrics['stop.visible_frames_far']} frames)"
          f" | stop.recall_offpose {metrics['stop.recall_offpose']:.4f} ({metrics['stop.visible_frames_offpose']} frames)"
          f" | latency.cpu_ms {metrics['latency.cpu_ms']:.1f} | vehicles {metrics['vehicle.count']}"
          f" | signal frames {metrics['signal.visible_frames']} | stop frames(near) {metrics['stop.visible_frames']}")
    print(f"  info  weather mIoU(support≥{min_support}px) " + " ".join(f"{k}={v:.4f}" for k, v in weather_miou.items())
          + f" | excluded {excluded}")
    if "abnormal_frames" in metrics:
        print("  info  " + " | ".join(f"{p}: mIoU {metrics.get(p + '.miou', float('nan')):.4f}, "
                                     f"stop IoU {metrics.get(p + '.iou.stop_line', float('nan')):.3f}, "
                                     f"stop recall {metrics.get(p + '.stop.recall', float('nan')):.3f}, "
                                     f"stop fp {metrics.get(p + '.stop.fp_rate', float('nan')):.4f}"
                                     for p in ("normal", "abnormal")) + f" (abnormal {metrics['abnormal_frames']} frames)")
    failed = [k for k, v in verdicts.items() if v == "FAIL"]
    print("RESULT:", "ALL PASS" if not failed else f"{len(failed)} FAIL → {failed}")
    print(f"gallery: {gallery}")


if __name__ == "__main__":
    main()
