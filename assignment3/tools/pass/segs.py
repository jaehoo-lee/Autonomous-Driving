"""dbg_video jsonl에서 change로 느린(40km/h 미만) 구간을 묶어 요약."""
import json, sys
L = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
seg = []
def flush():
    if len(seg) >= 4:
        a, m, b = seg[0], seg[len(seg) // 2], seg[-1]
        tr = [(round(x[0], 1), round(x[1], 1), x[2], x[3]) for x in m["truth"][:2]]
        md = [(x[0], x[1], x[2], x[3], x[4][0]) for x in m["model"][:3]]
        print(f"{a['t']:.1f}-{b['t']:.1f} v~{m['v']} {m['reason']} d={m['d']:+.2f}/{m['d_true']:+.2f} W? truth={tr} model={md} lim={ {k: v for k, v in (m['limits'] or {}).items() if v < 60} }")
    seg.clear()
for r in L:
    if (r["reason"] or "").startswith("change") and r["v"] < 40:
        seg.append(r)
    else:
        flush()
flush()
