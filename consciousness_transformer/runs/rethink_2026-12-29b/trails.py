import sys,gzip,pickle,torch,numpy as np,time
sys.path[:0]=["src","scripts"]
import train_rethink as T
from naomi.rethink import *
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu",None,4000); P=T.Lessons(be,"cpu",A.space.near,4000)
print("ready"); net=Rethinker(729,52,32)
for nm,c in (("talks",A),("puzzles",P)):
    print(nm,"could be made out",round(float(c.goals["fine"].mean()),3))
    for k,(d,t) in c.tests.items(): print("  ",k,T.finds(net,c,d,128))
