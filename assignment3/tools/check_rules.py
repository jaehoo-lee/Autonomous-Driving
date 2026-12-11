"""과제 규칙 자체 점검(개발 도구, 제출 ZIP 제외).

python tools/check_rules.py  → 항목별 PASS / WARN / FAIL. FAIL이 하나라도 있으면 종료 코드 1.

점검 항목
 R1 env/ 를 고치지 않았다 (git 기준)
 R2 launch.py 는 CONTROLLER 줄(17행 이하)만 바뀔 수 있다
 R3 제출 코드(controller.py, autodrive/)는 env/·tools/ 를 import하거나 경로로 읽지 않는다
 R4 제출 코드는 stdout에 제어값 JSON 말고 아무것도 쓰지 않는다
 R5 실행 경로에서 쓰는 외부 라이브러리는 requirements.txt 에 있다
 R6 데이터·실행 결과·학습 체크포인트는 git에 올라가지 않는다(.gitignore). 최종 가중치 models/segnet.pt만 공유용으로 넣는다
 R7 모델 가중치와 코드의 클래스·구조가 맞는다
 R8 tools/ 는 제출 ZIP에서 빠진다(ZIP 빌더가 생기면 점검)
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
A3 = Path(__file__).resolve().parents[1]
REPO = A3.parent
FORBIDDEN_MODULES = {"assignment3_sim", "assignment3_scene", "assignment3_camera", "local", "local_controller",
                     "env", "tools", "common", "label_renderer", "gen_data", "train", "evaluate", "check_rules"}
PATH_PATTERN = re.compile(r"(^|[^\w])env[/\\]|tools[/\\]")
PIP_NAMES = {"cv2": "opencv-python", "PIL": "pillow", "sklearn": "scikit-learn", "yaml": "pyyaml"}
results = []


def report(rule, status, message):
    results.append((rule, status, message))


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8")


def submission_files():
    files = [A3 / "controller.py"]
    files += sorted((A3 / "autodrive").rglob("*.py")) if (A3 / "autodrive").exists() else []
    return files


def module_of(path):
    rel = path.relative_to(A3).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def imports_of(tree, module):
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = module.split(".")[: -node.level] if module else []
                name = ".".join(base + ([node.module] if node.module else []))
                found.append(name)
                found += [f"{name}.{alias.name}" for alias in node.names]
            elif node.module:
                found.append(node.module)
                found += [f"{node.module}.{alias.name}" for alias in node.names]
    return found


def check_env_untouched():
    status = git("status", "--porcelain", "--untracked-files=all", "--", "assignment3/env").stdout.strip()
    if status:
        report("R1", "FAIL", "env/ 변경 있음:\n" + status)
    else:
        report("R1", "PASS", "env/ 변경 없음")


def check_launch():
    diff = git("diff", "-U0", "HEAD", "--", "assignment3/launch.py").stdout
    changed = [int(m.group(1)) for m in re.finditer(r"^@@ -(\d+)", diff, re.M)]
    bad = [line for line in changed if line > 17]
    if bad:
        report("R2", "FAIL", f"launch.py 공통 실행 부분 수정됨(행 {bad})")
    else:
        report("R2", "PASS", "launch.py 공통 실행 부분 그대로" + (" (CONTROLLER 줄만 변경)" if changed else ""))


def check_submission_code():
    trees, problems, stdout_problems = {}, [], []
    for path in submission_files():
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, str(path))
        module = module_of(path)
        trees[module] = (path, tree)
        for name in imports_of(tree, module):
            if name.split(".")[0] in FORBIDDEN_MODULES:
                problems.append(f"{path.relative_to(A3)}: import {name}")
        # 설명 문자열(docstring, 단독 문자열 문)은 경로 사용이 아니므로 뺀다.
        prose = {id(node.value) for node in ast.walk(tree)
                 if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose
                    and PATH_PATTERN.search(node.value)):
                problems.append(f"{path.relative_to(A3)}:{node.lineno}: 경로 문자열 {node.value!r}")
            if isinstance(node, ast.Call):
                func = node.func
                is_print = isinstance(func, ast.Name) and func.id == "print"
                writes_stdout = (isinstance(func, ast.Attribute) and func.attr == "write"
                                 and isinstance(func.value, ast.Attribute) and func.value.attr == "stdout")
                if is_print and not any(k.arg == "file" for k in node.keywords):
                    text = ast.get_source_segment(source, node) or ""
                    if not (path.name == "controller.py" and "json.dumps" in text):
                        stdout_problems.append(f"{path.relative_to(A3)}:{node.lineno}: {text[:60]}")
                if writes_stdout and path.name != "controller.py":
                    stdout_problems.append(f"{path.relative_to(A3)}:{node.lineno}: sys.stdout.write")
    report("R3", "FAIL" if problems else "PASS",
           "\n".join(problems) if problems else f"제출 코드 {len(trees)}개 파일: env/·tools/ 참조 없음")
    report("R4", "FAIL" if stdout_problems else "PASS",
           "\n".join(stdout_problems) if stdout_problems else "stdout 출력은 controller.py의 JSON 한 줄뿐")
    return trees


def check_requirements(trees):
    lines = (A3 / "requirements.txt").read_text(encoding="utf-8-sig").splitlines()
    listed = {re.split(r"[<>=!~\[; ]", line.strip())[0].lower() for line in lines
              if line.strip() and not line.strip().startswith(("#", "-"))}
    local = {"autodrive", "controller"}
    stdlib = set(sys.stdlib_module_names)

    def third_party(module):
        path, tree = trees[module]
        names = set()
        for name in imports_of(tree, module):
            top = name.split(".")[0]
            if top and top not in stdlib and top not in local:
                names.add(top)
        return names

    # controller.py에서 실제로 닿는 모듈만 실행 경로로 본다.
    reachable, stack = set(), ["controller"]
    while stack:
        module = stack.pop()
        if module in reachable or module not in trees:
            continue
        reachable.add(module)
        path, tree = trees[module]
        for name in imports_of(tree, module):
            parts = name.split(".")
            for k in range(len(parts), 0, -1):
                candidate = ".".join(parts[:k])
                if candidate in trees:
                    stack.append(candidate)
                    break
    missing_runtime, missing_other = set(), set()
    for module in trees:
        for top in third_party(module):
            if PIP_NAMES.get(top, top).lower() not in listed:
                (missing_runtime if module in reachable else missing_other).add(PIP_NAMES.get(top, top))
    if missing_runtime:
        report("R5", "FAIL", f"실행 경로에서 쓰는데 requirements.txt에 없음: {sorted(missing_runtime)}")
    elif missing_other:
        report("R5", "WARN", f"아직 controller.py와 연결되지 않은 모듈이 씀: {sorted(missing_other)}. "
                             "연결하기 전에 requirements.txt에 넣고 서버 시험 제출로 설치를 확인한다")
    else:
        report("R5", "PASS", "실행 경로의 외부 라이브러리가 모두 requirements.txt에 있음")


SHARED_WEIGHTS = "assignment3/models/segnet.pt"  # 팀 공유를 위해 이 파일 하나만 git에 넣는다(2026-12-11 결정)


def check_gitignore():
    samples = ["assignment3/data/vision/v1/train/seed_1.npz", "assignment3/data/vision_runs/r/best.pt",
               "assignment3/models/other.pt", "docs/x.md"]
    not_ignored = [p for p in samples if git("check-ignore", "-q", p).returncode != 0]
    shared_ignored = git("check-ignore", "-q", SHARED_WEIGHTS).returncode == 0
    status = git("status", "--porcelain", "--untracked-files=all").stdout.splitlines()
    leaked = [line for line in status
              if re.search(r"\.(npz|npy|pt|pth|ckpt|onnx)$|data/|vision_runs", line) and SHARED_WEIGHTS not in line]
    if not_ignored or leaked:
        report("R6", "FAIL", f"git 제외 안 됨: {not_ignored} {leaked}")
    elif shared_ignored:
        report("R6", "WARN", f"{SHARED_WEIGHTS}가 .gitignore에 걸려 팀원에게 공유되지 않음")
    else:
        report("R6", "PASS", f"데이터·실행 결과·학습 체크포인트·docs는 git 제외, 최종 가중치 {SHARED_WEIGHTS}만 포함")


def check_weights():
    weights = A3 / "models" / "segnet.pt"
    if not weights.exists():
        report("R7", "WARN", "models/segnet.pt 없음(아직 학습 전)")
        return
    sys.path.insert(0, str(A3))
    import torch
    from autodrive.perception.segnet import CLASSES, build_model
    checkpoint = torch.load(str(weights), map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != CLASSES:
        report("R7", "FAIL", "가중치 클래스 순서가 코드와 다름")
        return
    build_model(checkpoint["arch"]).load_state_dict(checkpoint["state_dict"], strict=True)
    size = weights.stat().st_size / 2**20
    report("R7", "PASS", f"segnet.pt가 현재 코드 구조와 맞음({size:.1f}MiB, ZIP 한도 300MiB)")


def check_zip_builder():
    builder = A3 / "tools" / "build_zip.py"
    if not builder.exists():
        report("R8", "WARN", "ZIP 빌더 없음. 만들 때 tools/, data/, env/, debug_runs/ 를 빼고 models/segnet.pt 는 넣는다")
        return
    text = builder.read_text(encoding="utf-8")
    report("R8", "PASS" if "tools" in text else "FAIL", "build_zip.py의 tools/ 제외 여부")


def main():
    check_env_untouched()
    check_launch()
    trees = check_submission_code()
    check_requirements(trees)
    check_gitignore()
    check_weights()
    check_zip_builder()
    width = max(len(r[0]) for r in results)
    for rule, status, message in results:
        first, *rest = message.splitlines()
        print(f"{rule:<{width}}  {status:<4}  {first}")
        for line in rest:
            print(f"{'':<{width}}        {line}")
    return 1 if any(status == "FAIL" for _, status, _ in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
