import sys, glob, os, random; sys.path.insert(0,'rl'); sys.path.insert(0,'assignment3')
from dagger import train
files = sorted(glob.glob('runs/g1/data/r*.npz'))
random.seed(0); random.shuffle(files)
keep, tot = [], 0
for f in files:
    n = int(os.path.getsize(f) / (90 * 160 + 16))
    if tot + n > int(sys.argv[2]): continue
    keep.append(f); tot += n
print(len(keep), tot, flush=True)
train(keep, sys.argv[1], epochs=int(sys.argv[3]), lr=float(sys.argv[4]), init=(sys.argv[5] if len(sys.argv) > 5 else None))
