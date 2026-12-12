"""느린 프레임 원인 모으기: 신호가 아닌데 40km/h 아래인 프레임을 0.5초마다 표본으로,
속도 100에서 계획이 왜 안 되는지(조합별 why 중 가장 '멀리 간' 것)와 막은 상자의 트랙이 정답과 맞는지 기록한다.

예: python tools/pass/slowcause.py --seeds 6000000 6000001 --set PIPELINE=v2 ...
"""
import argparse
import collections
import itertools
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
A3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A3))
sys.path.insert(0, str(A3 / "env"))
sys.path.insert(0, str(A3 / "tools" / "drive"))
import eval_drive  # noqa: E402


def match(tr, rel_rear, truth_list):
    """트랙과 정답 차량 짝: 뒷면 s 4m, 횡 1m 안."""
    lo, hi = tr.box()
    best = None
    for a, b, c, d, kind in truth_list:
        if abs(a - rel_rear) < 4.0 and c < hi + 1.0 and d > lo - 1.0:
            best = (a, b, c, d, kind)
    return best


def run(seed):
    from autodrive.driver import make_driver
    from autodrive.v2 import config as C
    env, model = eval_drive._WORKER["env"], eval_drive._WORKER["model"]
    rgb, info = env.reset(seed=seed)
    driver = make_driver(model)
    step, rows, next_t = 0, [], 0.0
    while True:
        st = env.vehicle_state()
        t = step * 0.02
        cmd = driver.step(rgb, st["speed_kmh"], st["steering_deg"], t)
        reason = driver.last.get("reason", "error")
        if t > 2 and t >= next_t and not reason.startswith("signal") and st["speed_kmh"] < 40 and "error" not in driver.last:
            next_t = t + 0.5
            pl, w = driver.planner, driver.world
            ego = pl._dbg_ego
            lim = ego.width - C.WHEEL_HALF - C.EDGE_MARGIN
            preds = pl.predictions(w.tracks, ego, t)
            v = 100 / 3.6
            boxes = pl.boxes_const(preds, v, ego, t, C.MARGIN_CAR, C.MARGIN_MOTO)
            d_true, truth = eval_drive.truth(env, near=(-12.0, 70.0))
            whys = []
            ch = [pl.options(b, ego.d, lim) for b in boxes[:C.MAX_BOXES]]
            for combo in itertools.product(*ch):
                pl.why = None
                if pl.solve(boxes[:C.MAX_BOXES], combo, ego.d, lim, v, 0.0) is None:
                    whys.append(pl.why)
            if any(len(c) == 0 for c in ch):
                whys.append(("no_option",))
            trk = {tr.id: tr for tr in w.tracks}
            binfo = []
            for b in boxes:
                tr = trk.get(b.tid)
                m = match(tr, tr.s_back - w.s, truth) if tr else None
                binfo.append(dict(tid=b.tid, kind=tr.kind if tr else "?", s=[round(b.s_a, 1), round(b.s_b, 1)],
                                  d=[round(b.d_lo, 2), round(b.d_hi, 2)], vd=round(tr.vd, 2) if tr else 0,
                                  truth=m and [m[0], m[1], m[2] + 0, m[3], m[4]]))
            rows.append(dict(t=round(t, 2), v=round(st["speed_kmh"], 1), reason=reason, d=round(ego.d, 2), d_true=d_true,
                             W=round(ego.width, 2), lim=round(lim, 2), whys=[list(map(lambda x: round(x, 2) if isinstance(x, float) else x, y)) for y in whys if y][:6],
                             boxes=binfo, truth=truth[:5]))
        rgb, _, term, trunc, info = env.step(cmd)
        step += 1
        if term or trunc:
            break
    return dict(seed=seed, end=info["termination_reason"], lap=info["lap_time"], rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    with Pool(min(args.workers, len(args.seeds)), initializer=eval_drive._init, initargs=(args.set,)) as pool:
        res = pool.map(run, args.seeds, chunksize=1)
    out = A3 / "data" / "pass" / "runs" / f"slow_{args.name}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    cnt = collections.Counter()
    for r in res:
        for row in r["rows"]:
            cnt[row["reason"]] += 1
            kinds = set()
            for w_ in row["whys"]:
                kinds.add(w_[0] if w_ else "?")
            if not row["whys"]:
                kinds.add("feasible@100")
            for k in kinds:
                cnt["why:" + k] += 1
            if any(b["truth"] is None for b in row["boxes"]):
                cnt["has_untrue_box"] += 1
    print(len([1 for r in res for _ in r["rows"]]), "slow samples", dict(cnt))
    print("->", out)


if __name__ == "__main__":
    main()
