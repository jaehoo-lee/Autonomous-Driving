"""eval_drive.py 결과의 실패·사고 한 줄 요약(개발 도구).

예: python tools/drive/events.py data/drive_runs/RESULT.json [OTHER.json ...]
"""
import json
import sys


def main():
    for path in sys.argv[1:]:
        data = json.load(open(path, encoding="utf-8"))
        print("==", path.split("/")[-1].split("\\")[-1])
        for r in data["results"]:
            if r["end"] != "finished":
                tail = [p for p in r["trace"]][-1] if r["trace"] else {}
                print(f"  {r['seed']} 실패 {r['end']} 진행 {r['progress']}% 마지막: {tail.get('reason')} v={tail.get('v', 0):.0f} "
                      f"d={tail.get('d', 0):+.2f}(참 {tail.get('d_true', 0):+.2f}) road={tail.get('road')}")
            for e in r["events"]:
                p = e["driver"]
                near = [t for t in p.get("truth", []) if -6 < t[1] and t[0] < 8]
                tracks = [(t[0], t[2], t[3], t[4] if len(t) > 4 else "") for t in p.get("track_list", []) if t[0] < 10][:2]
                print(f"  {r['seed']} {e['kind']} t={e['time']} v={p.get('v', 0):.0f} {p.get('reason')} "
                      f"d={p.get('d', 0):+.2f}(참 {p.get('d_true', 0):+.2f}) | 근처 {near} | 기억 {tracks}")


if __name__ == "__main__":
    main()
