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
        gain = C.ODO_GAIN_LOW if (C.ODO_GAIN_LOW > 0 and speed < C.ODO_LOW_V) else C.ODO_GAIN
        dpsi = gain * speed * math.tan(delta) / C.WHEELBASE * dt
        step = speed * dt
        return step * math.cos(dpsi / 2), step * math.sin(dpsi / 2) + C.ODO_ARM * dpsi, dpsi
    dpsi = C.YAW_GAIN * speed * math.tan(delta) / C.WHEELBASE / (1.0 + C.YAW_UNDERSTEER * speed * speed) * dt
    step = speed * dt
    return step * math.cos(dpsi / 2), step * math.sin(dpsi / 2), dpsi


def road_pixel_steer(labels):
    """도로를 잃었을 때: 화면 아래쪽 도로 픽셀(차량은 빼고)의 가운데 방향으로 조향(도)."""
    import numpy as np
    r0, r1 = C.LOST_REACT_ROWS
    band = labels[r0:r1]
    road = np.isin(band, C.ROAD_LIKE)
    if road.mean() < 0.02:
        return None
    if C.LOST_REACT_GRASS > 0:
        w3 = band.shape[1] // 3
        if (band[:, w3:2 * w3] == C.C_GRASS).mean() < C.LOST_REACT_GRASS:
            return None
    w = band.shape[1]
    cols = np.arange(w)
    rows_w = road.sum(1)
    ok = rows_w > 3
    if not ok.any():
        return None
    centers = (road[ok] * cols).sum(1) / rows_w[ok]
    weight = np.arange(r0, r1)[ok] - r0 + 1.0          # 가까운(아래) 행을 더 믿는다
    u = float((centers * weight).sum() / weight.sum())
    if C.LOST_REACT_FREE:
        # 차량이 있는 열은 빼고, 도로만 보이는 가장 넓은 열 구간의 가운데로(차량 쪽으로 붙지 않게)
        free = (road.sum(0) > 3) & ((band == C.C_VEHICLE).sum(0) == 0)
        best, run, best_c = 0, 0, None
        for i, f in enumerate(free):
            run = run + 1 if f else 0
            if run > best:
                best, best_c = run, i - (run - 1) / 2
        if best_c is None or best < 8:
            return None
        u = float(best_c)
    ratio = (u - (w - 1) / 2) / ((w - 1) / 2) * C.TAN_HALF_FOV
    alpha = math.atan(ratio)
    distance = 8.0
    delta = math.atan(2 * C.WHEELBASE * math.sin(alpha) / distance)
    return delta / C.STEER_LIMIT_RAD * C.STEER_COMMAND_MAX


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
            self.last_scene = scene
            self.world.update(t, speed, scene)
            if C.PLANNER2:
                from .planning2 import plan2
                result = plan2(scene, self.world, speed)
            else:
                result = plan(scene, self.world, speed)
            self.last_plan = result
            steer, aim = pursuit(scene.road, result, speed)
            v_cmd = result.speed
            if C.LOST_REACT and not scene.road.valid:
                react = road_pixel_steer(labels)
                if react is not None:
                    steer = react
                    v_cmd = min(v_cmd, C.LOST_REACT_V)
                    result.reason = "react"
                elif C.LOST_REACT >= 2:          # 도로가 안 보인다: 조향은 계획대로, 천천히(급커브 꼭짓점에서 풀만 보일 때)
                    v_cmd = min(v_cmd, C.LOST_REACT_V)
                    result.reason = "lost_slow"
            command = safe_command(steer, v_cmd * 3.6)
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
