import sys,time; sys.path.insert(0,'rl')
from dagger import collect, train
import glob
t=time.time()
print(collect((0,0,1.0,800,'runs/t1/last.pt',None,'runs/dtest',5)), time.time()-t)
f=glob.glob('runs/dtest/*.npz'); print(len(f))
train(f,'runs/dtest/s.pt',epochs=1,bs=32)
print(collect((0,1,0.0,300,'runs/t1/last.pt','runs/dtest/s.pt','runs/dtest',6)), time.time()-t)
