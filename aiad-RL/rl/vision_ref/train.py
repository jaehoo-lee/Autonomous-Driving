"""SegNet 학습(개발 도구, 제출 ZIP 제외).

데이터는 gen_data.py가 만든 분할(train/val)을 쓴다. test는 evaluate.py에서만 쓴다.
예: python train.py --data v1 --run r1 --epochs 25 --export
    python train.py --data v1,v2hard --run r2 --epochs 25   (여러 데이터셋을 합친다)
"""
import argparse
import csv
import json
import math
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import CLASSES, MODELS_DIR, NUM_CLASSES, RUNS_DIR, WEATHERS, load_split
from autodrive.perception.segnet import build_model


def class_weights(labels, power, cap):
    counts = np.bincount(labels.reshape(-1)[::13], minlength=NUM_CLASSES).astype(np.float64) + 1.0
    freq = counts / counts.sum()
    weights = (1.0 / freq) ** power
    weights /= weights.min()
    return np.minimum(weights, cap), freq


def soft_dice_loss(logits, target):
    probability = logits.float().softmax(1)
    onehot = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).float()
    intersection = (probability * onehot).sum((0, 2, 3))
    denominator = probability.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    present = onehot.sum((0, 2, 3)) > 0
    dice = (2 * intersection + 1.0) / (denominator + 1.0)
    return (1 - dice[present]).mean()


def augment(x, strength):
    """GPU에서 가벼운 밝기·색 흔들기와 잡음. 카메라 위치는 고정이라 기하 변형은 하지 않는다."""
    if strength <= 0:
        return x
    b = x.shape[0]
    apply = (torch.rand(b, 1, 1, 1, device=x.device) < 0.7).float()
    gain = 1 + strength * (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1)
    channel = 1 + 0.3 * strength * (torch.rand(b, 3, 1, 1, device=x.device) * 2 - 1)
    bias = 0.1 * strength * (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1)
    noise = torch.randn_like(x) * (0.04 * strength * torch.rand(b, 1, 1, 1, device=x.device))
    jittered = (x * gain * channel + bias + noise).clamp(0, 1)
    return apply * jittered + (1 - apply) * x


@torch.no_grad()
def confusion(model, rgb, label, device, batch=64):
    model.eval()
    matrix = torch.zeros(NUM_CLASSES * NUM_CLASSES, dtype=torch.int64, device=device)
    for start in range(0, len(label), batch):
        x = torch.from_numpy(rgb[start:start + batch]).to(device).permute(0, 3, 1, 2).float().div_(255)
        x = x.contiguous(memory_format=torch.channels_last)
        y = torch.from_numpy(label[start:start + batch]).to(device).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x).argmax(1)
        matrix += torch.bincount((y * NUM_CLASSES + pred).reshape(-1), minlength=NUM_CLASSES ** 2)
    return matrix.reshape(NUM_CLASSES, NUM_CLASSES).cpu().numpy()


def iou_from(matrix):
    tp = np.diag(matrix).astype(np.float64)
    denom = matrix.sum(0) + matrix.sum(1) - tp
    return np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)


def save_checkpoint(path, model, arch, extra):
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save(dict(classes=list(CLASSES), arch=arch, state_dict=state, meta=extra), str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--widths", default="16,32,64,96,128")
    parser.add_argument("--weight-power", type=float, default=0.5)
    parser.add_argument("--weight-cap", type=float, default=30.0)
    parser.add_argument("--dice", type=float, default=0.5)
    parser.add_argument("--augment", type=float, default=0.15)
    parser.add_argument("--init", default="", help="이어서 학습할 체크포인트 경로")
    parser.add_argument("--export", action="store_true", help="끝나면 best를 models/segnet.pt로 복사")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    run_dir = RUNS_DIR / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=1))

    t0 = time.time()
    names = [n for n in args.data.split(",") if n]

    def merged(split):
        parts = [load_split(n, split) for n in names]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    train = merged("train")
    val = merged("val")
    print(f"loaded train {len(train['label'])} / val {len(val['label'])} frames in {time.time() - t0:.0f}s", flush=True)
    weights, freq = class_weights(train["label"], args.weight_power, args.weight_cap)
    print("class freq  :", " ".join(f"{c}={f:.4f}" for c, f in zip(CLASSES, freq)), flush=True)
    print("class weight:", " ".join(f"{c}={w:.1f}" for c, w in zip(CLASSES, weights)), flush=True)

    arch = dict(num_classes=NUM_CLASSES, widths=[int(v) for v in args.widths.split(",")])
    model = build_model(arch).to(device).to(memory_format=torch.channels_last)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True)["state_dict"])
    params = sum(p.numel() for p in model.parameters())
    print(f"params {params / 1e6:.2f}M", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = len(train["label"]) // args.batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                    pct_start=0.08)
    ce_weight = torch.tensor(weights, dtype=torch.float32, device=device)
    rgb_t = torch.from_numpy(train["rgb"])
    label_t = torch.from_numpy(train["label"])

    log_path = run_dir / "log.csv"
    with open(log_path, "w", newline="") as handle:
        csv.writer(handle).writerow(["epoch", "loss", "val_miou", *[f"iou_{c}" for c in CLASSES],
                                    *[f"miou_{w}" for w in WEATHERS], "seconds"])
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        order = torch.randperm(len(label_t))
        total, count = 0.0, 0
        for step in range(steps_per_epoch):
            index = order[step * args.batch:(step + 1) * args.batch]
            x = rgb_t[index].to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
            x = augment(x, args.augment).contiguous(memory_format=torch.channels_last)
            y = label_t[index].to(device, non_blocking=True).long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y, weight=ce_weight)
                if args.dice > 0:
                    loss = loss + args.dice * soft_dice_loss(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
            count += 1
        matrix = confusion(model, val["rgb"], val["label"], device)
        iou = iou_from(matrix)
        miou = float(np.nanmean(iou))
        per_weather = []
        for w in range(len(WEATHERS)):
            mask = val["weather"] == w
            per_weather.append(float(np.nanmean(iou_from(confusion(model, val["rgb"][mask], val["label"][mask], device)))))
        seconds = time.time() - started
        with open(log_path, "a", newline="") as handle:
            csv.writer(handle).writerow([epoch, f"{total / count:.4f}", f"{miou:.4f}", *[f"{v:.4f}" for v in iou],
                                        *[f"{v:.4f}" for v in per_weather], f"{seconds:.0f}"])
        print(f"ep {epoch:02d} loss {total / count:.4f} val mIoU {miou:.4f} | "
              + " ".join(f"{c[:6]}={v:.3f}" for c, v in zip(CLASSES, iou))
              + " | " + " ".join(f"{w}={v:.3f}" for w, v in zip(WEATHERS, per_weather))
              + f" | {seconds:.0f}s", flush=True)
        save_checkpoint(run_dir / "last.pt", model, arch, dict(epoch=epoch, val_miou=miou, data=args.data))
        if miou > best:
            best = miou
            save_checkpoint(run_dir / "best.pt", model, arch, dict(epoch=epoch, val_miou=miou, data=args.data))
    print(f"best val mIoU {best:.4f}", flush=True)
    if args.export:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run_dir / "best.pt", MODELS_DIR / "segnet.pt")
        print(f"exported → {MODELS_DIR / 'segnet.pt'}", flush=True)


if __name__ == "__main__":
    main()
