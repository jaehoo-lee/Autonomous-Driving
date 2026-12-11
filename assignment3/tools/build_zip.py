"""제출 ZIP 생성기 (개발 도구, ZIP에는 들어가지 않는다).

넣을 것만 골라 담는다(허용 목록): launch.py, requirements.txt, controller.py, autodrive/의 .py, models/segnet.pt.
tools/, data/, env/, output/, debug_runs/, __pycache__ 는 넣지 않는다.
경로 구분자는 '/'로 기록한다(Compress-Archive 금지, spec 13.3절). launch.py는 ZIP 루트에 온다.

예 (assignment1 venv의 python으로, assignment3/에서)
    python tools/build_zip.py                      저장소의 controller.py로 제출 ZIP
    python tools/build_zip.py --smoke              서버 환경 점검용(tools/server_smoke/의 controller.py와 requirements.txt)
    python tools/build_zip.py --smoke --selftest   만든 ZIP을 임시 폴더에 풀어, 가짜 영상으로 제어 프로그램을 돌려 본다

결과: assignment3/dist/<종류>_<시각>.zip (git 제외)
"""
import argparse
import ast
import base64
import glob
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
A3 = Path(__file__).resolve().parents[1]
DIST = A3 / "dist"
SMOKE = A3 / "tools" / "server_smoke"
WEIGHTS = "models/segnet.pt"
FORBIDDEN = ("tools/", "data/", "env/", "output/", "debug_runs/", "dist/")
ZIP_LIMIT, UNZIPPED_LIMIT = 300 * 2**20, 500 * 2**20       # spec 13.3절
PIP_NAMES = {"cv2": "opencv", "PIL": "pillow", "sklearn": "scikit-learn", "yaml": "pyyaml"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def collect(controller, requirements):
    """ZIP 안 경로 → 원본 파일."""
    files = {"launch.py": A3 / "launch.py", "requirements.txt": requirements, "controller.py": controller}
    for path in sorted((A3 / "autodrive").rglob("*.py")):
        if "__pycache__" not in path.parts:
            files[path.relative_to(A3).as_posix()] = path
    files[WEIGHTS] = A3 / WEIGHTS
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise SystemExit(f"빠진 파일: {missing}")
    return files


def third_party_imports(files):
    names = set()
    for name, path in files.items():
        if not name.endswith(".py"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return sorted(n for n in names if n not in sys.stdlib_module_names and n not in ("autodrive", "__future__"))


def check_requirements(files):
    text = files["requirements.txt"].read_text(encoding="utf-8").lower()
    lines = [line.split("#", 1)[0].strip() for line in text.splitlines()]
    listed = " ".join(line for line in lines if line and not line.startswith("-"))
    missing = [n for n in third_party_imports(files) if PIP_NAMES.get(n, n).lower() not in listed]
    if missing:
        raise SystemExit(f"requirements.txt에 없는 라이브러리: {missing}")


def build(kind, files):
    DIST.mkdir(exist_ok=True)
    out = DIST / f"{kind}_{time.strftime('%Y%m%d-%H%M%S')}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.write(path, name)
    return out


def verify(out, files):
    """만든 ZIP을 다시 열어 규칙을 확인한다."""
    with zipfile.ZipFile(out) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        problems = []
        if "launch.py" not in names:
            problems.append("루트에 launch.py가 없다")
        problems += [f"역슬래시 경로: {n}" for n in names if "\\" in n]
        problems += [f"넣으면 안 되는 경로: {n}" for n in names
                     if n.startswith(FORBIDDEN) or "__pycache__" in n or n.endswith(".pyc")]
        for name, path in files.items():
            if sha256(archive.read(name)) != sha256(path.read_bytes()):
                problems.append(f"내용이 원본과 다르다: {name}")
        unzipped = sum(info.file_size for info in infos)
    size = out.stat().st_size
    if size > ZIP_LIMIT or unzipped > UNZIPPED_LIMIT:
        problems.append(f"용량 초과: ZIP {size / 2**20:.1f}MiB, 해제 {unzipped / 2**20:.1f}MiB")
    for info in infos:
        print(f"  {info.file_size:>10,d}  {info.filename}")
    print(f"ZIP {size / 2**20:.2f}MiB (한도 300), 해제 {unzipped / 2**20:.2f}MiB (한도 500)")
    print(f"가중치 {WEIGHTS} sha256 {sha256(files[WEIGHTS].read_bytes())[:16]}…")
    if problems:
        raise SystemExit("ZIP 점검 실패:\n  " + "\n  ".join(problems))
    print("ZIP 점검 통과: 루트 launch.py, '/' 경로, tools·data·env·output·캐시 없음, 원본과 같은 내용")


def test_frames(count):
    """가짜 입력 영상. 로컬 비전 데이터가 있으면 실제 카메라 영상을 쓴다."""
    sources = sorted(glob.glob(str(A3 / "data" / "vision" / "v1" / "test" / "*.npz")))
    if sources:
        import numpy as np
        rgb = np.load(sources[0])["rgb"]
        return [rgb[i % len(rgb)] for i in range(count)], f"{Path(sources[0]).name}의 실제 영상"
    import numpy as np
    return [np.full((180, 320, 3), 128, np.uint8)] * count, "회색 영상(비전 데이터 없음)"


def selftest(out, count=300):
    """ZIP을 풀고 서버처럼 제어 프로그램만 실행한다: 영상 한 장을 보내고 제어값 한 줄을 받는다.
    설치 단계는 건너뛴다(이 venv에 이미 있다). 풀린 폴더의 파일만으로 import가 되는지도 함께 본다."""
    frames, source = test_frames(count)
    folder = Path(tempfile.mkdtemp(prefix="a3zip_"))
    try:
        with zipfile.ZipFile(out) as archive:
            archive.extractall(folder)
        stderr_path = folder / "stderr.log"
        with open(stderr_path, "wb") as stderr:
            process = subprocess.Popen([sys.executable, "-u", "controller.py"], cwd=folder, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8")
            timer = threading.Timer(300, process.kill)
            timer.start()
            problems, commands, first_reply = [], [], None
            started = time.perf_counter()
            try:
                for step, rgb in enumerate(frames):
                    packet = {"rgb": base64.b64encode(rgb.tobytes()).decode(), "step": step, "time": step * 0.02,
                              "speed_kmh": 0.0, "steering_deg": 0.0}
                    process.stdin.write(json.dumps(packet) + "\n")
                    process.stdin.flush()
                    line = process.stdout.readline()
                    if first_reply is None:
                        first_reply = time.perf_counter() - started
                    if not line:
                        problems.append(f"{step}번째 영상에 응답 없이 종료됨")
                        break
                    try:
                        steer, speed = json.loads(line)
                        ok = math.isfinite(steer) and math.isfinite(speed) and -30 <= steer <= 30 and 0 <= speed <= 100
                    except (ValueError, TypeError):
                        ok = False
                    if not ok:
                        problems.append(f"잘못된 stdout 줄: {line.strip()[:80]!r}")
                        break
                    commands.append((steer, speed))
                process.stdin.close()
                leftover = process.stdout.read()
                if leftover.strip():
                    problems.append(f"stdout에 제어값 외 출력: {leftover.strip()[:80]!r}")
                process.wait(timeout=30)
            finally:
                timer.cancel()
                if process.poll() is None:
                    process.kill()
        log = stderr_path.read_text(encoding="utf-8", errors="replace").splitlines()
        print(f"\n자체 시험: {source} {len(frames)}장, 응답 {len(commands)}줄, 첫 응답까지 {first_reply or 0:.1f}초"
              f"(모델 로드 포함), 종료 코드 {process.returncode}")
        for line in log[-15:]:
            print(f"  stderr| {line}")
        if problems or len(commands) != len(frames):
            raise SystemExit("자체 시험 실패:\n  " + "\n  ".join(problems or ["응답 수가 영상 수와 다르다"]))
        print("자체 시험 통과: 풀린 폴더만으로 import·가중치 로드가 되고, 매 영상에 유효한 JSON 한 줄만 냈다")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="서버 환경 점검용 ZIP(tools/server_smoke/)")
    parser.add_argument("--selftest", action="store_true", help="만든 ZIP을 풀어 가짜 영상으로 실행해 본다")
    args = parser.parse_args()
    if args.smoke:
        kind, controller, requirements = "smoke", SMOKE / "controller.py", SMOKE / "requirements.txt"
    else:
        kind, controller, requirements = "submission", A3 / "controller.py", A3 / "requirements.txt"
    files = collect(controller, requirements)
    check_requirements(files)
    out = build(kind, files)
    print(f"{out}")
    verify(out, files)
    if args.selftest:
        selftest(out)


if __name__ == "__main__":
    main()
