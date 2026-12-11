"""비전 도구 공통 설정(개발 도구, 제출 ZIP 제외).

경로, 분할별 seed 범위, 클래스 색, 데이터 불러오기를 모아 둔다.
env/ 접근은 use_env()를 부른 도구 스크립트에서만 한다. 제출 코드(autodrive/)는 이 파일을 import하지 않는다.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # env/ 아래에 캐시 파일도 만들지 않는다

TOOLS_DIR = Path(__file__).resolve().parent      # assignment3/tools/vision
A3_DIR = TOOLS_DIR.parents[1]                    # assignment3
ENV_DIR = A3_DIR / "env"
DATA_DIR = A3_DIR / "data" / "vision"            # .gitignore의 */data/* 로 제외된다
RUNS_DIR = A3_DIR / "data" / "vision_runs"
MODELS_DIR = A3_DIR / "models"                   # *.pt 는 .gitignore로 제외된다(ZIP에는 넣는다)

for _path in (str(A3_DIR), str(TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

from autodrive.perception.segnet import CLASSES, NUM_CLASSES  # noqa: E402

WEATHERS = ("clear", "cloudy", "sunset", "night")
# 분할마다 seed 범위를 따로 둔다(같은 트랙이 섞이지 않게). 주행 회귀 평가 seed는 1천만 미만에서 고른다.
SPLIT_BASE = {"train": 10_000_000, "val": 20_000_000, "test": 30_000_000}

PALETTE = np.array([
    (135, 190, 235),  # sky
    (40, 140, 40),    # grass
    (90, 90, 90),     # road
    (255, 255, 255),  # lane_marking
    (255, 0, 255),    # stop_line
    (255, 200, 0),    # start_line
    (0, 90, 255),     # vehicle
    (255, 0, 0),      # signal_red
    (0, 255, 0),      # signal_green
    (150, 75, 0),     # structure
], np.uint8)
assert len(PALETTE) == NUM_CLASSES


def use_env():
    """env/ 모듈을 import할 수 있게 한다. 도구 전용이며 env/ 파일은 읽기만 한다."""
    if str(ENV_DIR) not in sys.path:
        sys.path.insert(0, str(ENV_DIR))


def colorize(label):
    return PALETTE[np.asarray(label)]


def overlay(rgb, label, alpha=0.45):
    return (rgb.astype(np.float32) * (1 - alpha) + colorize(label).astype(np.float32) * alpha).astype(np.uint8)


def split_files(dataset, split):
    return sorted((DATA_DIR / dataset / split).glob("seed_*.npz"))


def load_split(dataset, split, with_meta=False, limit_files=None):
    """분할 하나를 메모리로 불러온다. rgb (N,180,320,3) uint8, label (N,180,320) uint8, weather (N,) int."""
    files = split_files(dataset, split)
    if limit_files:
        files = files[:limit_files]
    if not files:
        raise FileNotFoundError(f"데이터가 없습니다: {DATA_DIR / dataset / split}")
    counts = []
    for path in files:
        with np.load(path) as data:
            counts.append(int(data["label"].shape[0]))
    total = sum(counts)
    rgb = np.empty((total, 180, 320, 3), np.uint8)
    label = np.empty((total, 180, 320), np.uint8)
    weather = np.empty(total, np.int64)
    seed = np.empty(total, np.int64)
    meta = {}
    start = 0
    for path, count in zip(files, counts):
        with np.load(path, allow_pickle=False) as data:
            rgb[start:start + count] = data["rgb"]
            label[start:start + count] = data["label"]
            weather[start:start + count] = WEATHERS.index(str(data["weather"]))
            seed[start:start + count] = int(data["seed"])
            if with_meta:
                for key in data.files:
                    if key in ("rgb", "label", "weather", "seed", "half_width", "vehicle_kind"):
                        continue
                    meta.setdefault(key, []).append(data[key])
        start += count
    out = dict(rgb=rgb, label=label, weather=weather, seed=seed)
    if with_meta:
        out.update({key: np.concatenate(values) for key, values in meta.items()})
    return out
