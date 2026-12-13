"""월드 모델 정확도: dbg_video jsonl(정답 차량 + 월드 모델 상자)을 비교한다.

정답 차량마다(내 차 중심 기준 뒷면 -6 ~ 30m) 가장 잘 겹치는 기억 상자를 찾는다.
  miss     : 맞는 상자가 없다(횡으로 1m 넘게 떨어지거나 앞뒤로 안 겹침)
  d_err    : 상자 횡중심 - 정답 횡중심 (내 차 횡위치 추정 오차는 정답으로 보정)
  w_err    : 상자 폭 - 정답 폭
  front_err: 상자 앞면 - 정답 앞면
  jump     : 같은 정답 차량의 상자가 한 프레임에 횡중심 0.3m 또는 폭 0.3m 또는 앞면 1.0m 넘게 바뀐 횟수(초당)
사용: python wm_eval.py a.jsonl b.jsonl ...
"""
import json
import sys

import numpy as np


def match(tr, models):
    x0, x1, lo, hi = tr[:4]
    best, score = None, -1e9
    for m in models:
        m0, m1, mlo, mhi = m[:4]
        if m1 < x0 - 1.0 or m0 > x1 + 1.0:
            continue
        lat = max(0.0, mlo - hi, lo - mhi)
        if lat > 1.0:
            continue
        sc = min(m1, x1) - max(m0, x0) - 3 * lat
        if sc > score:
            best, score = m, sc
    return best


def evaluate(paths):
    d_err, w_err, f_err = [], [], []
    miss = total = 0
    jumps = 0
    seconds = 0.0
    for p in paths:
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        prev = {}
        for k, r in enumerate(rows):
            if k:
                seconds += r["t"] - rows[k - 1]["t"]
            rel = r["d_true"] - r["d"]
            models = [(a, b, lo + rel, hi + rel) for a, b, lo, hi, *_ in r["model"]]
            cur = {}
            for tr in r["truth"]:
                x0, x1, lo, hi = tr[:4]
                if not (-6.0 < x0 < 30.0):
                    continue
                total += 1
                m = match(tr, models)
                key = round((lo + hi) / 2, 0), tr[4]
                if m is None:
                    miss += 1
                    continue
                c, w = (m[2] + m[3]) / 2, m[3] - m[2]
                d_err.append(c - (lo + hi) / 2)
                w_err.append(w - (hi - lo))
                f_err.append(m[1] - x1)
                # 같은 차량: 이전 프레임에서 정답 뒷면이 가장 가까운 것
                cur[(x0, tr[4])] = (c, w, m[1] - x1)
            for (x0, kind), v in cur.items():
                cand = [(abs(px - x0), pv) for (px, pk), pv in prev.items() if pk == kind and abs(px - x0) < 2.5]
                if cand:
                    pv = min(cand)[1]
                    if abs(v[0] - pv[0]) > 0.3 or abs(v[1] - pv[1]) > 0.3 or abs(v[2] - pv[2]) > 1.0:
                        jumps += 1
            prev = cur
    a = lambda x: np.abs(np.asarray(x))
    return dict(frames=total, miss=round(miss / max(total, 1), 3),
                d_err_med=round(float(np.median(a(d_err))), 2), d_err_p90=round(float(np.percentile(a(d_err), 90)), 2),
                w_err_med=round(float(np.median(w_err)), 2), front_err_med=round(float(np.median(f_err)), 2),
                front_err_p90=round(float(np.percentile(a(f_err), 90)), 2),
                jumps_per_s=round(jumps / max(seconds, 1e-6), 2))


if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1:]), ensure_ascii=False))
