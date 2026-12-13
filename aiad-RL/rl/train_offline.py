import sys, glob; sys.path.insert(0,'rl'); sys.path.insert(0,'assignment3')
from dagger import train
files = sorted(glob.glob(sys.argv[1]))
hist = tuple(int(x) for x in sys.argv[3].split(','))
train(files, sys.argv[2], epochs=int(sys.argv[4]), hist=hist, lr=float(sys.argv[5]) if len(sys.argv)>5 else 3e-4)
