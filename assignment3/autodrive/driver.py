"""파이프라인 한 프레임: 영상 → SegNet → 장면 해석 → world model → 계획 → 제어 (전략 4.0절).

controller.py(실제 주행)와 tools/drive/(로컬 평가)가 같은 Driver를 쓴다.
"""
import math
import sys
import time
from pathlib import Path

from . import config as C
from .control import pursuit, safe_command
from .perception.scene import SceneParser
from .planning import plan
from .world import World

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "segnet.pt"


def load_model(device="auto"):
    from .perception.segnet import SegModel
    return SegModel(WEIGHTS, device=device)


def make_driver(model):
    """config.PIPELINE에 따라 v07 또는 v2 Driver를 만든다(둘 다 step(rgb, speed_kmh, steering_deg, t) → (조향, 속도))."""
    if C.PIPELINE == "v2":
        from .v2.driver import Driver as DriverV2
        return DriverV2(model)
    return Driver(model)


def ego_motion(speed, steering_deg, dt):
    """지난 프레임 이후 내 차 움직임 (앞 dx, 오른쪽 dy, 회전 dpsi 오른쪽 +). 자전거 모형에 부족 조향 보정."""
    delta = steering_deg / C.STEER_COMMAND_MAX * C.STEER_LIMIT_RAD
    if C.ODO_FIX:
        dpsi = C.ODO_GAIN * speed * math.tan(delta) / C.WHEELBASE * dt
        step = speed * dt
        return step * math.cos(dpsi / 2), step * math.sin(dpsi / 2) + C.ODO_ARM * dpsi, dpsi
    dpsi = C.YAW_GAIN * speed * math.tan(delta) / C.WHEELBASE / (1.0 + C.YAW_UNDERSTEER * speed * speed) * dt
    step = speed * dt
    return step * math.cos(dpsi / 2), step * math.sin(dpsi / 2), dpsi


class Driver:
    def __init__(self, model):
        self.model = model
        self.parser = SceneParser()
        self.world = World()
        self.frames = 0
        self.last_steer = 0.0
        self.last_t = None
        self.last = {}
        self._ms = []

    def step(self, rgb, speed_kmh, steering_deg, t):
        """한 프레임 처리. 반환: (조향 명령 도, 속도 명령 km/h). 예외가 나도 유효한 명령을 낸다(전략 4.7절)."""
        started = time.perf_counter()
        self.frames += 1
        try:
            labels = self.model.predict(rgb)
            speed = max(0.0, speed_kmh / 3.6)
            dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.2)
            self.last_t = t
            scene = self.parser.parse(labels, ego_motion(speed, steering_deg, dt), dt)
            self.world.update(t, speed, scene)
            result = plan(scene, self.world, speed)
            steer, aim = pursuit(scene.road, result, speed)
            command = safe_command(steer, result.speed * 3.6)
            self.last = dict(t=t, s=self.world.s, v=speed_kmh, cmd=command, reason=result.reason,
                             d=scene.road.offset, width=scene.road.width, road=scene.road.valid,
                             tracks=len(self.world.tracks), vehicles=len(scene.vehicles),
                             red=self.world.light_red, stop=self.world.stop_distance(), aim=aim,
                             knots=[tuple(round(x, 2) for x in k) for k in result.knots],
                             limits={k: round(v * 3.6) for k, v in result.limits.items()})
        except Exception as error:  # 어떤 경우에도 매 프레임 명령을 낸다
            print(f"driver error at frame {self.frames}: {error!r}", file=sys.stderr, flush=True)
            command = safe_command(self.last_steer, min(speed_kmh, C.FALLBACK_SPEED))
            self.last = dict(t=t, error=repr(error), cmd=command)
        self.last_steer = command[0]
        self._ms.append((time.perf_counter() - started) * 1000)
        if self.frames % C.LOG_EVERY == 0:
            self._log()
        return command

    def _log(self):
        info = self.last
        ms = sorted(self._ms)
        self._ms = []
        timing = f"{sum(ms) / len(ms):.1f}ms avg, {ms[int(0.95 * (len(ms) - 1))]:.1f}ms p95"
        if "error" in info:
            print(f"[drive] t={info['t']:.1f} ERROR {info['error']} ({timing})", file=sys.stderr, flush=True)
            return
        stop = "-" if info["stop"] is None else f"{info['stop']:.1f}"
        print(f"[drive] t={info['t']:.1f} s={info['s']:.0f} v={info['v']:.0f} cmd=({info['cmd'][0]:.1f},{info['cmd'][1]:.0f}) "
              f"by={info['reason']} d={info['d']:+.2f} W={info['width']:.2f} road={int(info['road'])} "
              f"tracks={info['tracks']} red={int(info['red'])} stop={stop} ({timing})", file=sys.stderr, flush=True)
