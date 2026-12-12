"""eval_drive.py 결과 분석(개발 도구): 속도 제한 이유, 차량 추적 정확도(정답 대비), 사고 직전 상황.

예 (assignment3/에서)
    python tools/drive/analyze_run.py data/drive_runs/20261212-010234_minshift2.json
    python tools/drive/analyze_run.py RESULT.json --events 6000011      그 seed의 사고 직전 3초를 자세히
    python tools/drive/analyze_run.py RESULT.json --compare OTHER.json  두 결과를 seed별로 나란히
정답 정보는 분석에만 쓴다.
"""
import argparse
import collections
import json
import statistics as st
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summary(data):
    rows = data["results"]
    fin = [r for r in rows if r["end"] == "finished"]
    lap = st.mean([r["lap"] for r in fin]) if fin else float("nan")
    return (f"완주 {len(fin)}/{len(rows)}, 평균 랩 {lap:.1f}, 유지율 {st.mean([r['lane'] for r in rows]):.1f}, "
            f"충돌 {sum(r['collisions'] for r in rows)}, 위반 {sum(r['violations'] for r in rows)}")


def reasons(data):
    total, speed = collections.Counter(), collections.defaultdict(list)
    for r in data["results"]:
        for p in r["trace"]:
            key = "change" if p.get("reason", "").startswith("change") else p.get("reason", "error")
            total[key] += 1
            speed[key].append(p.get("v", 0))
    n = sum(total.values()) or 1
    return " ".join(f"{k} {100 * v / n:.0f}%(v{st.mean(speed[k]):.0f})" for k, v in total.most_common())


def match(row):
    """정답 차량마다 겹치는 기억 차량을 찾아 오차를 낸다. 반환 [(정답, 기억 or None)]."""
    pairs = []
    for x0, x1, d0, d1, kind in row.get("truth", []):
        if not (4.0 < x0 < 28.0):
            continue
        best = None
        for tr in row.get("track_list", []):
            s0, s1, e0, e1 = tr[:4]
            if s0 - 4.0 < x1 and x0 < s1 + 1.0 and min(e1, d1) - max(e0, d0) > -1.0:
                best = tr
                break
        pairs.append(((x0, x1, d0, d1, kind), best))
    return pairs


def track_accuracy(data):
    err_min, err_max, err_s, missed, total = [], [], [], 0, 0
    by_kind = collections.defaultdict(list)
    for r in data["results"]:
        for p in r["trace"]:
            for (x0, x1, d0, d1, kind), tr in match(p):
                total += 1
                if tr is None:
                    missed += 1
                    continue
                err_min.append(tr[2] - d0)
                err_max.append(tr[3] - d1)
                err_s.append(tr[0] - x0)
                by_kind[kind.split("_")[0]].append((tr[3] - tr[2]) - (d1 - d0))     # 기억한 폭 - 정답 폭
    if not total:
        return "정답 정보 없음(--trace로 다시 돌릴 것)"
    q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))] if xs else float("nan")
    lines = [f"정답 차량(앞 4~28m) {total}건, 기억 없음 {missed}건({100 * missed / total:.0f}%)",
             f"  d_min 오차(기억-정답) 중앙 {q(err_min, .5):+.2f} [10% {q(err_min, .1):+.2f}, 90% {q(err_min, .9):+.2f}]",
             f"  d_max 오차            중앙 {q(err_max, .5):+.2f} [10% {q(err_max, .1):+.2f}, 90% {q(err_max, .9):+.2f}]",
             f"  뒷면 s 오차(바닥 접점-정답 뒷면) 중앙 {q(err_s, .5):+.2f} [10% {q(err_s, .1):+.2f}, 90% {q(err_s, .9):+.2f}]"]
    for kind, xs in sorted(by_kind.items()):
        lines.append(f"  {kind:>10}: 폭 오차 중앙 {q(xs, .5):+.2f}, 90% {q(xs, .9):+.2f} ({len(xs)}건)")
    return "\n".join(lines)


def show_row(p):
    lim = sorted((p.get("limits") or {}).items(), key=lambda kv: kv[1])[:3]
    knots = " ".join(f"[{a:.0f}-{b:.0f}:{c:+.1f}>{d:+.1f}]" for a, b, c, d in p.get("knots", []))
    print(f"  t={p.get('t', 0):6.2f} v={p.get('v', 0):5.1f} {p.get('reason', ''):>15} d={p.get('d', 0):+.2f}(참 {p.get('d_true', 0):+.2f}) "
          f"W={p.get('width', 0):.2f} 제한={lim} 경로={knots}")
    for tr in p.get("track_list", []):
        print(f"      기억 s {tr[0]:6.1f}~{tr[1]:6.1f} d {tr[2]:+.2f}~{tr[3]:+.2f} {tr[4] if len(tr) > 4 else ''}")
    for x0, x1, d0, d1, kind in p.get("truth", []):
        if -8 < x1 and x0 < 35:
            print(f"      정답 x {x0:6.1f}~{x1:6.1f} d {d0:+.2f}~{d1:+.2f} {kind}")


def events(data, seed=None, rows=6):
    for r in data["results"]:
        if seed and r["seed"] != seed:
            continue
        for e in r["events"]:
            print(f"== {r['seed']} {e['kind']} t={e['time']} 진행 {e['progress']}%")
            for p in (e.get("history") or [])[-rows:]:
                show_row(p)
            show_row(e["driver"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result")
    parser.add_argument("--events", type=int, nargs="?", const=0, default=None, metavar="SEED")
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--compare")
    args = parser.parse_args()
    data = load(args.result)
    print(summary(data))
    print("속도 제한 이유:", reasons(data))
    print(track_accuracy(data))
    for r in data["results"]:
        lap = f"{r['lap']:.1f}" if r["lap"] else "-"
        print(f"  {r['seed']} {r['weather']:>6} {r['end']:>13} {lap:>6} 유지 {r['lane']:5.1f} 충돌 {r['collisions']} 위반 {r['violations']}"
              f"  {', '.join(f'{k} {v:.0%}' for k, v in list(r['speed_by'].items())[:3])}")
    if args.compare:
        other = {r["seed"]: r for r in load(args.compare)["results"]}
        print("비교:", summary(load(args.compare)))
        for r in data["results"]:
            o = other.get(r["seed"])
            if o:
                f = lambda x: f"{x['lap']:.1f}" if x["lap"] else x["end"][:6]
                print(f"  {r['seed']}: {f(o):>7} → {f(r):>7}  충돌 {o['collisions']} → {r['collisions']}")
    if args.events is not None:
        events(data, args.events or None, args.rows)


if __name__ == "__main__":
    main()
