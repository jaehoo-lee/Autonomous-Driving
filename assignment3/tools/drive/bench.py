"""여러 seed 묶음 비교 평가(개발 도구, 제출 ZIP 제외): eval_drive.py를 seed 묶음마다 돌리고 합계를 낸다.

한 맵의 결과는 작은 행동 차이에도 다른 차량과 얽히는 방식이 바뀌어 크게 달라진다(혼돈).
그래서 바꾼 것의 효과는 맵 수십~백여 개의 합계로만 판단한다. 기본: 4묶음 × 32맵 = 128맵(약 8분, 8 프로세스).
eval_drive.py는 SegNet을 결정적으로 돌리므로(cudnn benchmark 끔) 같은 코드·같은 맵이면 결과가 똑같다.

예 (assignment1 venv의 python으로, assignment3/에서)
    python tools/drive/bench.py base                                   지금 코드
    python tools/drive/bench.py nosmooth --set SMOOTH_HIDDEN_REL=0      설정 하나 바꿔서
    python tools/drive/bench.py v04 --code v04                         저장된 버전
    python tools/drive/bench.py --summary base nosmooth v04            이미 돌린 결과 합계만
결과: data/drive_runs/<시각>_<이름>_<seed 묶음>.json
"""
import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

A3 = Path(__file__).resolve().parents[2]
RUNS = A3 / "data" / "drive_runs"
SETS = (6000000, 7000000, 8000000, 9000000)


def summary(name, sets=SETS):
    results = []
    for base in sets:
        files = sorted(glob.glob(str(RUNS / f"*_{name}_{base}.json")))
        if files:
            results += json.loads(Path(files[-1]).read_text(encoding="utf-8"))["results"]
    if not results:
        return f"{name}: 결과 없음"
    done = [r for r in results if r["end"] == "finished"]
    clean = [r for r in done if r["collisions"] == 0 and r["violations"] == 0]
    fails = {}
    for r in results:
        if r["end"] != "finished":
            fails[r["end"]] = fails.get(r["end"], 0) + 1
    lap = statistics.mean(r["lap"] for r in done) if done else float("nan")
    return (f"{name:16s} 맵 {len(results)} 완주 {len(done)} 깨끗 {len(clean)} 평균 랩 {lap:.1f}초 "
            f"충돌 {sum(r['collisions'] for r in results)} 위반 {sum(r['violations'] for r in results)} "
            f"유지율 {statistics.mean(r['lane'] for r in results):.1f}% 실패 {fails}")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)   # --set(eval_drive로 넘김)을 --sets로 읽지 않게
    parser.add_argument("name", nargs="*")
    parser.add_argument("--sets", type=int, nargs="*", default=list(SETS), help="seed 묶음 시작값들")
    parser.add_argument("--per-weather", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summary", action="store_true", help="돌리지 않고 이미 있는 결과 합계만")
    args, extra = parser.parse_known_args()
    if not args.summary:
        if len(args.name) != 1:
            raise SystemExit("돌릴 때는 이름 하나만 준다")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        for base in args.sets:
            cmd = [sys.executable, str(A3 / "tools" / "drive" / "eval_drive.py"), "--per-weather", str(args.per_weather),
                   "--workers", str(args.workers), "--trace", "10", "--seed-base", str(base),
                   "--name", f"{args.name[0]}_{base}", *extra]
            subprocess.run(cmd, cwd=A3, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    for name in args.name:
        print(summary(name, args.sets))


if __name__ == "__main__":
    main()
