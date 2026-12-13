"""정답 라벨 렌더러(개발 도구, 제출 ZIP 제외).

env의 CameraRenderer를 상속해 **같은 도형·같은 카메라**로 그리되, 색 대신 클래스 번호를 그린다.
- env/ 파일은 고치지 않는다. 이 프로세스 안에서 상속한 클래스만 다르게 동작한다.
- 조명·날씨·채도를 적용하지 않고, 클래스마다 고정된 빨강 채널 값(10 + 20×번호)으로 칠한다.
- 2배 해상도(640×360)로 그린 원본 클래스 지도를 돌려준다. 1배 축소는 downsample_labels()로 한다.
"""
import numpy as np

from common import use_env
from autodrive.perception.segnet import CLASS_INDEX, NUM_CLASSES

use_env()
from assignment3_camera import CameraRenderer  # noqa: E402

SKY = CLASS_INDEX["sky"]
GRASS = CLASS_INDEX["grass"]
ROAD = CLASS_INDEX["road"]
LANE = CLASS_INDEX["lane_marking"]
STOP = CLASS_INDEX["stop_line"]
START = CLASS_INDEX["start_line"]
VEHICLE = CLASS_INDEX["vehicle"]
SIGNAL_RED = CLASS_INDEX["signal_red"]
SIGNAL_GREEN = CLASS_INDEX["signal_green"]
STRUCTURE = CLASS_INDEX["structure"]

# 2×2 칸에서 표가 같을 때 이기는 순서(얇고 드문 클래스를 살린다).
TIE_PRIORITY = np.zeros(NUM_CLASSES)
for _rank, _cls in enumerate((SKY, GRASS, ROAD, STRUCTURE, START, VEHICLE, LANE, STOP, SIGNAL_RED)):
    TIE_PRIORITY[_cls] = _rank
TIE_PRIORITY[SIGNAL_GREEN] = TIE_PRIORITY[SIGNAL_RED]

STOP_COLOR = np.array((250, 250, 240), float)


def class_code(cid):
    return 10 + 20 * int(cid)


def _encode(ids):
    ids = np.asarray(ids)
    colors = np.zeros((len(ids), 3), float)
    colors[:, 0] = 10 + 20 * ids
    return colors


class LabelRenderer(CameraRenderer):
    """CameraRenderer와 같은 장면 그래프를 클래스 색으로 만든다."""

    def __init__(self):
        super().__init__()
        self.decode_error = 0

    # --- 메시 색을 클래스 색으로 바꾼다 ---
    def _class_colors(self, name, colors):
        count = len(colors)
        if name == "sky-dome":
            return _encode(np.full(count, SKY))
        if name == "grass-background":
            return _encode(np.full(count, GRASS))
        if name == "road-surface":
            return _encode(np.full(count, ROAD))
        if name == "lane-markings":
            return _encode(np.full(count, LANE))
        if name == "start-stop-markings":
            raw = np.asarray(colors, float)
            stop = np.all(np.abs(raw - STOP_COLOR) < 0.5, axis=1)
            return _encode(np.where(stop, STOP, START))
        if name.endswith("-lamp"):
            # 신호 패널: 빨강 채널 255로 두고, 그릴 때 color scale로 빨강/초록 클래스를 고른다.
            out = np.zeros((count, 3), float)
            out[:, 0] = 255.
            return out
        # 신호등 기둥·하우징("<id>-pole"), 가로등("streetlight-*")
        return _encode(np.full(count, STRUCTURE))

    def _buffer_mesh(self, name, buffer, parent=None, lit=True):
        positions, colors, triangles = buffer.arrays()
        return CameraRenderer._arrays_mesh(self, name, positions, self._class_colors(name, colors), triangles, parent)

    def _arrays_mesh(self, name, positions, colors, triangles, parent=None):
        # 이 경로로 직접 들어오는 메시는 update_obstacles의 차량뿐이다.
        return CameraRenderer._arrays_mesh(self, name, positions, _encode(np.full(len(positions), VEHICLE)),
                                           triangles, parent)

    def build(self, track, road_poly, scenario):
        super().build(track, road_poly, scenario)
        self._clear_color = (class_code(SKY) / 255., 0., 0., 1.)
        self.output.setClearColor(self._clear_color)

    def update_obstacles(self, eye=None, forward=None):
        super().update_obstacles(eye, forward)
        for node in self.obstacle_nodes:
            node.setColorScale(1., 1., 1., 1.)  # 조명 배율 제거

    # --- 프레임 읽기: 2배 해상도 클래스 지도 ---
    def _read_frame(self):
        for signal, node in self.signal_nodes:
            red = self._signal_colors.get(signal["id"], True)
            node.setColorScale(class_code(SIGNAL_RED if red else SIGNAL_GREEN) / 255., 1., 1., 1.)
        self.engine.renderFrame()
        self.engine.syncFrame()
        if not self._active():
            raise RuntimeError("label renderer stopped")
        data = self.texture.getRamImageAs("BGRA")
        if not data or len(data) != self._render_width * self._render_height * 4:
            raise RuntimeError("label renderer returned an incomplete frame")
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(self._render_height, self._render_width, 4)[::-1]
        red = pixels[..., 2].astype(np.int16)
        ids = np.clip(np.rint((red - 10) / 20.), 0, NUM_CLASSES - 1).astype(np.uint8)
        self.decode_error = int(np.abs(red - (10 + 20 * ids.astype(np.int16))).max())
        return ids


def downsample_labels(label2x):
    """2배 클래스 지도 → 1배. 2×2 칸 다수결, 동률이면 얇고 드문 클래스가 이긴다."""
    h, w = label2x.shape[0] // 2, label2x.shape[1] // 2
    blocks = label2x.reshape(h, 2, w, 2)
    best = np.full((h, w), -1.0)
    out = np.zeros((h, w), np.uint8)
    for cid in range(NUM_CLASSES):
        score = (blocks == cid).sum(axis=(1, 3)).astype(np.float64)
        score = np.where(score > 0, score * 16 + TIE_PRIORITY[cid], -1.0)
        better = score > best
        out[better] = cid
        best[better] = score[better]
    return out
