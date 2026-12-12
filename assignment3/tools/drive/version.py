"""주행 코드 버전 기록(개발 도구, 제출 ZIP 제외): 고칠 때마다 코드 사본과 평가 결과를 남기고, 언제든 되돌린다.

git 커밋과 별개로 assignment3/data/versions/ 에 쌓는다(git 제외 폴더). 기록 목록은 data/versions/LOG.md.
저장하는 파일: controller.py, requirements.txt, autodrive/ 아래 .py 전부.

예 (assignment1 venv의 python으로, assignment3/에서)
    python tools/drive/version.py save minshift --result data/drive_runs/20261212-010203_minshift.json --note "회피 목표를 최소 이동으로"
    python tools/drive/version.py list
    python tools/drive/version.py diff v01            지금 코드와 v01의 차이
    python tools/drive/version.py restore v00         v00으로 되돌린다(지금 코드는 먼저 자동 저장)
"""
import argparse
import difflib
import json
import shutil
import sys
import time
from pathlib import Path

A3 = Path(__file__).resolve().parents[2]
STORE = A3 / "data" / "versions"
LOG = STORE / "LOG.md"


def code_files():
    files = [A3 / "controller.py", A3 / "requirements.txt"]
    files += sorted(p for p in (A3 / "autodrive").rglob("*.py") if "__pycache__" not in p.parts)
    return files


def versions():
    return sorted(p for p in STORE.glob("v[0-9][0-9]*") if p.is_dir()) if STORE.exists() else []


def find(tag):
    for path in versions():
        if path.name == tag or path.name.split("_", 1)[0] == tag:
            return path
    raise SystemExit(f"버전 없음: {tag}. list로 확인")


def summarize(result_path):
    data = json.loads(Path(result_path).read_text(encoding="utf-8"))
    rows = data["results"]
    finished = [r for r in rows if r["end"] == "finished"]
    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
    return dict(maps=len(rows), finished=len(finished), lap=mean([r["lap"] for r in finished]),
                lane=mean([r["lane"] for r in rows]), collisions=sum(r["collisions"] for r in rows),
                violations=sum(r["violations"] for r in rows), overrides=data.get("overrides", []),
                fails={r["seed"]: r["end"] for r in rows if r["end"] != "finished"})


def save(name, note="", result=None):
    # 결과 파일을 먼저 읽는다. 잘못된 경로로 실패하면 폴더가 반쯤 만들어진 채 남지 않게 한다
    summary = summarize(result) if result else None
    STORE.mkdir(parents=True, exist_ok=True)
    number = len(versions())
    folder = STORE / f"v{number:02d}_{name}"
    for src in code_files():
        dst = folder / src.relative_to(A3)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    meta = dict(version=folder.name, saved=time.strftime("%Y-%m-%d %H:%M:%S"), note=note,
                result=str(Path(result).resolve().relative_to(A3)) if result else None,
                summary=summary)
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    if not LOG.exists():
        LOG.write_text("# 주행 코드 버전 기록\n\n되돌리기: `python tools/drive/version.py restore vNN`\n\n"
                       "| 버전 | 저장 시각 | 완주 | 평균 랩 | 유지율 | 충돌 | 위반 | 실패 | 메모 |\n"
                       "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n", encoding="utf-8")
    s = meta["summary"] or {}
    fails = ", ".join(f"{k} {v}" for k, v in (s.get("fails") or {}).items())
    line = (f"| {folder.name} | {meta['saved']} | {s.get('finished', '-')}/{s.get('maps', '-')} | {s.get('lap', '-')} | "
            f"{s.get('lane', '-')} | {s.get('collisions', '-')} | {s.get('violations', '-')} | {fails} | {note} |\n")
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line)
    print(f"저장: {folder}")
    print(line, end="")
    return folder


def restore(tag):
    folder = find(tag)
    save("before_restore_" + folder.name.split("_", 1)[0], note=f"{folder.name}로 되돌리기 전 자동 저장")
    saved = {p.relative_to(folder) for p in folder.rglob("*") if p.is_file() and p.name != "meta.json"}
    for rel in sorted(saved):
        shutil.copy2(folder / rel, A3 / rel)
    extra = [p.relative_to(A3) for p in code_files() if p.relative_to(A3) not in saved]
    for rel in extra:
        (A3 / rel).unlink()
    print(f"되돌림: {folder.name} (파일 {len(saved)}개" + (f", 그 버전에 없던 파일 {len(extra)}개 삭제)" if extra else ")"))


def diff(tag):
    folder = find(tag)
    for src in code_files():
        rel = src.relative_to(A3)
        old = (folder / rel).read_text(encoding="utf-8").splitlines() if (folder / rel).exists() else []
        new = src.read_text(encoding="utf-8").splitlines()
        sys.stdout.writelines(line + "\n" for line in difflib.unified_diff(old, new, f"{tag}/{rel}", f"now/{rel}", lineterm=""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("save")
    p.add_argument("name")
    p.add_argument("--note", default="")
    p.add_argument("--result", help="eval_drive.py 결과 JSON")
    sub.add_parser("list")
    sub.add_parser("restore").add_argument("tag")
    sub.add_parser("diff").add_argument("tag")
    args = parser.parse_args()
    if args.cmd == "save":
        save(args.name, args.note, args.result)
    elif args.cmd == "list":
        print(LOG.read_text(encoding="utf-8") if LOG.exists() else "기록 없음")
    elif args.cmd == "restore":
        restore(args.tag)
    else:
        diff(args.tag)


if __name__ == "__main__":
    main()
