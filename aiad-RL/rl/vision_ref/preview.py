"""데이터·예측 미리보기 이미지(개발 도구, 제출 ZIP 제외).

예: python preview.py --name v1 --split train --count 8
    각 행: 원본 RGB | 라벨 겹침 | 라벨 색
"""
import argparse

import cv2
import numpy as np

from common import RUNS_DIR, colorize, overlay, split_files


def grid(rows, scale=2):
    image = np.concatenate([np.concatenate(row, axis=1) for row in rows], axis=0)
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def save(image, path):
    # cv2.imwrite는 한글 경로에서 조용히 실패하므로 메모리에서 인코딩해 직접 쓴다.
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG 인코딩 실패")
    path.write_bytes(encoded.tobytes())
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--scale", type=int, default=2)
    args = parser.parse_args()
    rows = []
    files = split_files(args.name, args.split)
    rng = np.random.default_rng(0)
    for path in rng.choice(files, size=min(args.count, len(files)), replace=False):
        with np.load(path) as data:
            i = int(rng.integers(len(data["label"])))
            rgb, label = data["rgb"][i], data["label"][i]
        rows.append([rgb, overlay(rgb, label), colorize(label)])
    out = save(grid(rows, args.scale), RUNS_DIR / "previews" / f"{args.name}_{args.split}.png")
    print(out)


if __name__ == "__main__":
    main()
