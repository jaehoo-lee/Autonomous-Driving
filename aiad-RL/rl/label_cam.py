"""Training-only camera that draws SegNet class ids directly (same geometry and lens as the RGB camera), 320x180."""
import numpy as np
from assignment3_camera import CameraRenderer
import assignment3_camera as AC

SKY, GRASS, ROAD, LANE, STOP, START, VEH, RED, GREEN, STRUCT = range(10)
STOP_COLOR = np.array((250, 250, 240), float)


def code(c): return 10 + 20 * int(c)


def enc(ids):
    out = np.zeros((len(ids), 3)); out[:, 0] = 10 + 20 * np.asarray(ids); return out


class LabelCamera(CameraRenderer):
    def __init__(self):
        w, h = AC.CAMERA_WIDTH, AC.CAMERA_HEIGHT
        super().__init__()
        self._close_output(); self._render_width, self._render_height = w, h
        from panda3d.core import GraphicsPipeSelection
        assert self._open(GraphicsPipeSelection.getGlobalPtr().makePipe("TinyOffscreenGraphicsPipe", "p3tinydisplay"))

    def _cc(self, name, colors):
        n = len(colors)
        for k, c in (("sky-dome", SKY), ("grass-background", GRASS), ("road-surface", ROAD), ("lane-markings", LANE)):
            if name == k: return enc(np.full(n, c))
        if name == "start-stop-markings":
            return enc(np.where(np.all(np.abs(np.asarray(colors, float) - STOP_COLOR) < .5, axis=1), STOP, START))
        if name.endswith("-lamp"):
            out = np.zeros((n, 3)); out[:, 0] = 255.; return out
        return enc(np.full(n, STRUCT))

    def _buffer_mesh(self, name, buffer, parent=None, lit=True):
        p, c, t = buffer.arrays()
        return CameraRenderer._arrays_mesh(self, name, p, self._cc(name, c), t, parent)

    def _arrays_mesh(self, name, p, c, t, parent=None):
        return CameraRenderer._arrays_mesh(self, name, p, enc(np.full(len(p), VEH)), t, parent)

    def _light(self, positions):
        return np.ones((len(positions), 3))

    def build(self, track, road_poly, scenario):
        super().build(track, road_poly, scenario)
        self._clear_color = (code(SKY) / 255., 0., 0., 1.); self.output.setClearColor(self._clear_color)

    def _read_frame(self):
        for s, node in self.signal_nodes:
            node.setColorScale(code(RED if self._signal_colors.get(s["id"], True) else GREEN) / 255., 1., 1., 1.)
        self.engine.renderFrame(); self.engine.syncFrame()
        px = np.frombuffer(self.texture.getRamImageAs("BGRA"), np.uint8).reshape(self._render_height, self._render_width, 4)[::-1]
        return ((px[..., 2].astype(np.int16) + 10) // 20 - 0).clip(1, 10).astype(np.uint8) - 1
