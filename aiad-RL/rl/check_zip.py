"""Rule check of a submission ZIP: python rl/check_zip.py <zip> (run from aiad-RL, uses git for the originals)"""
import ast, base64, json, os, re, subprocess, sys, tempfile, zipfile
z = zipfile.ZipFile(sys.argv[1]); N = z.namelist(); ok = True
def rep(name, good, msg=''):
    global ok; ok &= bool(good); print('PASS' if good else 'FAIL', name, msg)
lf = lambda b: b.replace(b'\r\n', b'\n')
show = lambda p: subprocess.run(['git', 'show', p], capture_output=True).stdout
rep('launch.py at root, identical to origin/main', lf(z.read('launch.py')) == lf(show('origin/main:assignment3/launch.py')))
rep('no env/tools/output/cache/venv', not [n for n in N if re.search(r'(^|/)(env|tools|output|data|\.venv|__pycache__)/|\.pyc$', n)])
total = sum(i.file_size for i in z.infolist()); rep('size', os.path.getsize(sys.argv[1]) < 300 * 2**20 and total < 500 * 2**20, f'zip {os.path.getsize(sys.argv[1])/2**20:.1f} MiB, unpacked {total/2**20:.1f} MiB')
req = z.read('requirements.txt').decode().lower(); third, keys, prints = set(), set(), []
for n in N:
    if not n.endswith('.py') or n == 'launch.py': continue
    src = z.read(n).decode('utf-8'); t = ast.parse(src)
    for x in ast.walk(t):
        if isinstance(x, ast.Import): third |= {a.name.split('.')[0] for a in x.names}
        if isinstance(x, ast.ImportFrom) and x.level == 0: third.add(x.module.split('.')[0])
        if isinstance(x, ast.Call) and getattr(x.func, 'id', '') == 'print' and not any(k.arg == 'file' for k in x.keywords) and not (n == 'controller.py' and 'json.dumps' in ast.get_source_segment(src, x)): prints.append(f'{n}:{x.lineno}')
    if n == 'controller.py': keys = set(re.findall(r'packet(?:\[|\.get\()"(\w+)"', src))
third -= set(sys.stdlib_module_names) | {'rlpkg'}
rep('libraries in requirements.txt, no simulator import', all(re.search(rf'^{m}\b', req, re.M) for m in third), sorted(third))
rep('packet fields read', keys == {'rgb', 'speed_kmh', 'steering_deg'}, sorted(keys)); rep('stdout only carries commands', not prints, prints)
with tempfile.TemporaryDirectory() as d:
    z.extractall(d); rgb = base64.b64encode(bytes(320 * 180 * 3)).decode()
    inp = ''.join(json.dumps(dict(rgb=rgb, step=k, time=k / 50, speed_kmh=10., steering_deg=0.)) + '\n' for k in range(50))
    r = subprocess.run([sys.executable, 'launch.py', '--controller'], cwd=d, input=inp, capture_output=True, text=True, timeout=120)
    out = [json.loads(l) for l in r.stdout.splitlines()]
    rep('runs from the unpacked ZIP without env/ (server-style packets)', out and all(len(o) == 2 and abs(o[0]) <= 30 and 0 <= o[1] <= 100 for o in out) and 'error' not in r.stderr, f'{len(out)} commands; {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""}')
sys.exit(not ok)
