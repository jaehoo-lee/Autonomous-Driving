"""v2 파이프라인 한 프레임: 영상 → SegNet → 장면 해석(v07 그대로) → 상태 추정 v2 → 계획 v2 → 제어 v2.

v07 Driver와 같은 꼴이다: Driver(model).step(rgb, speed_kmh, steering_deg, t) → (조향 도, 속도 km/h).
eval_drive가 읽는 .last 키와 .world.s / .world.tracks(s_rear, s_front, d_min, d_max, kind)를 채운다.
"""
import sys
import time

from ..driver import ego_motion
from ..perception.scene import SceneParser
from . import config as C
from .control import limit_accel, pursuit, safe_command
from .plan import Planner
from .state import StateEstimator


class Driver:
    def __init__(self, model):
        self.model = model
        self.parser = SceneParser()
        self.world = StateEstimator()
        self.planner = Planner()
        self.frames = 0
        self.last_steer = 0.0
        self.last_t = None
        self.last = {}
        self._ms = []

    def step(self, rgb, speed_kmh, steering_deg, t):
        """한 프레임 처리. 어떤 예외에서도 유효한 명령을 낸다."""
        started = time.perf_counter()
        self.frames += 1
        try:
            labels = self.model.predict(rgb)
            speed = max(0.0, speed_kmh / 3.6)
            dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.2)
            self.last_t = t
            scene = self.parser.parse(labels, ego_motion(speed, steering_deg, dt), dt)
            ego, tracks, signal = self.world.update(t, speed, steering_deg, scene)
            road = self.world.road
            plan = self.planner.plan(ego, road, tracks, signal, t)
            v_plan = plan.speed
            reason = plan.reason
            if not road.valid and v_plan > C.V_NO_ROAD:
                v_plan, reason = C.V_NO_ROAD, reason + "+no_road"
            steer, aim_x, aim_y = pursuit(road, plan, speed, steering_deg, self.planner.kgrid)
            speed_cmd = limit_accel(v_plan * 3.6, speed_kmh, max(abs(steer), abs(steering_deg)))
            command = safe_command(steer, speed_cmd)
            stop = self.world.stop_distance()
            self.last = dict(t=t, s=self.world.s, v=speed_kmh, cmd=command, reason=reason,
                             d=ego.d, width=road.width, road=road.valid,
                             tracks=len(tracks), vehicles=len(scene.vehicles),
                             red=signal.red, stop=stop, aim=(aim_x, aim_y),
                             knots=[tuple(None if x is None else round(x, 2) for x in k) for k in plan.knots],
                             limits={k: round(v * 3.6) for k, v in plan.limits.items()},
                             psi=round(ego.psi, 3), d_raw=round(self.world.d_raw, 3), psi_raw=round(self.world.psi_raw, 3), kappa=round(ego.kappa, 3), ratio=round(self.world.ratio, 3),
                             trigger=signal.t_trigger)
        except Exception as error:  # 어떤 경우에도 매 프레임 명령을 낸다
            print(f"v2 driver error at frame {self.frames}: {error!r}", file=sys.stderr, flush=True)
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
            print(f"[drive v2] t={info['t']:.1f} ERROR {info['error']} ({timing})", file=sys.stderr, flush=True)
            return
        stop = "-" if info["stop"] is None else f"{info['stop']:.1f}"
        print(f"[drive v2] t={info['t']:.1f} s={info['s']:.0f} v={info['v']:.0f} cmd=({info['cmd'][0]:.1f},{info['cmd'][1]:.0f}) "
              f"by={info['reason']} d={info['d']:+.2f} W={info['width']:.2f} road={int(info['road'])} "
              f"tracks={info['tracks']} red={int(info['red'])} stop={stop} ({timing})", file=sys.stderr, flush=True)
