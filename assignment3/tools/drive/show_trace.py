"""eval_drive.py --trace 결과에서 한 seed의 내부 상태를 시간 순으로 보여 준다(개발 도구).

예: python tools/drive/show_trace.py data/drive_runs/<파일>.json 6000011 --last 6
"""
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("seed", type=int)
    parser.add_argument("--last", type=float, default=0, help="끝에서 이 초만")
    parser.add_argument("--around", type=float, nargs="*", default=[], help="이 시각(초) 앞뒤 3초")
    args = parser.parse_args()
    data = json.load(open(args.file, encoding="utf-8"))
    run = next(r for r in data["results"] if r["seed"] == args.seed)
    print({k: run[k] for k in ("seed", "weather", "road_width", "end", "lap", "progress", "lane", "collisions", "violations")})
    for event in run["events"]:
        print("event", event)
    rows = run["trace"]
    end = rows[-1]["step"] * 0.02 if rows else 0
    for row in rows:
        t = row["step"] * 0.02
        if (args.last and t < end - args.last) and not any(abs(t - a) <= 3 for a in args.around):
            continue
        if not args.last and args.around and not any(abs(t - a) <= 3 for a in args.around):
            continue
        tracks = " ".join(f"[{a:.0f},{b:.0f}|{c:+.1f},{d:+.1f}]" for a, b, c, d in row.get("track_list", [])[:4])
        stop = row.get("stop")
        print(f"t={t:6.2f} lane={row['lane']:5.1f} v={row.get('v', 0):5.1f} cmd={row.get('cmd')} by={row.get('reason')} "
              f"d={row.get('d', 0):+.2f} W={row.get('width', 0):.2f} road={row.get('road')} red={row.get('red')} "
              f"stop={stop} {tracks}")


if __name__ == "__main__":
    main()
