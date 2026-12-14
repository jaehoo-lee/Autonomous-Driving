"""Build a submission ZIP from a packaged folder: python rl/build_zip2.py <folder> <out.zip>  (launch.py at the root, no env/, no caches)"""
import os, sys, zipfile
src, out = sys.argv[1:]
names = []
for d, ds, fs in os.walk(src):
    ds[:] = sorted(x for x in ds if x not in ('__pycache__', 'env', 'output'))
    names += [os.path.relpath(os.path.join(d, f), src).replace(os.sep, '/') for f in sorted(fs) if not f.endswith('.pyc')]
assert 'launch.py' in names and 'controller.py' in names
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for n in names: z.write(os.path.join(src, n), n)
print(out, os.path.getsize(out), names)
