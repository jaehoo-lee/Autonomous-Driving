"""완주 맵의 랩 통계: python tools/pass/lapstats.py 이름a 이름b ... (data/pass/logs/<이름>.full)

평균 랩, 가장 빠른 랩(맵), 평균 속도(트랙 길이/랩), 최고 평균 속도. 같은 맵 집합끼리만 바로 비교된다.
"""
import json
import sys
from pathlib import Path

A3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A3 / "env"))
CACHE = A3 / "data" / "pass" / "track_len.json"


def track_len(seed, cache):
    key = str(seed)
    if key not in cache:
        from assignment3_sim import FinalDrivingEnv
        from assignment3_scene import RoadGeometry
        env = FinalDrivingEnv(render_camera=False)
        env.reset(seed=seed)
        cache[key] = float(RoadGeometry(env.track, env.half_width).length)
        env.close()
    return cache[key]


cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
laps = {}
for name in sys.argv[1:]:
    for line in (A3 / "data" / "pass" / "logs" / f"{name}.full").read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) > 6 and p[0].isdigit() and p[4] == "finished":
            laps[int(p[0])] = float(p[6])
speeds = {s: track_len(s, cache) / lap * 3.6 for s, lap in laps.items()}
CACHE.write_text(json.dumps(cache))
best = min(laps, key=laps.get)
fast = max(speeds, key=speeds.get)
print(f"완주 {len(laps)} 평균 랩 {sum(laps.values()) / len(laps):.1f}s 최단 랩 {laps[best]:.1f}s({best}) "
      f"평균 속도 {sum(speeds.values()) / len(speeds):.1f}km/h 최고 맵 평균 속도 {speeds[fast]:.1f}km/h({fast})")
