# right after the question is taken over: how settled is what each leftover word is taught? and how much of a led talk goes by each
import sys,gzip,pickle,torch,numpy as np,collections
sys.path[:0]=["src","scripts"]
import train_rethink as T
from naomi.rethink import *
N=["-","LOOK","WRITE","NAME","TAKE","ADD","APART","DROP","OPEN","KEEP","CORRECT"]
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); pack.pop("beside")
c=T.Lessons(pack,"cpu"); torch.manual_seed(0)
C=collections.defaultdict(collections.Counter); reuse=0; tot=0; steps=[]
for _ in range(12):
    ids=c.some(64); b=T.heard(c.train,ids); goal={k:v[ids.numpy()] for k,v in c.goals.items()}; g=begin(b,c.space)
    for r in range(2):
        cb,ci=torch.nonzero(g.piece&~g.ended[:,None],as_tuple=True); L=T.lesson(g,c,goal,b.row,(cb,ci)); good,look,news,point,known,ready=L
        if r==1:
            cl=T.called(g,c,b.row)
            for k in range(len(cb)):
                w=int(cl[cb[k],ci[k]]); w="somebody" if w>=T.NOBODY else w
                a="keep" if not good[k].any() else "delete" if good[k,DROP] else "becomes another word"
                C[w][a]+=1
        else:
            dd,tt=T.taught_deed(good,look,news,0.0); g=act(g,cb,ci,dd,tt,c.point(point),ready)
n=sum(sum(x.values()) for x in C.values()); best=sum(max(x.values()) for x in C.values())
print("pieces",n,"best guess from the word alone",round(best/n,2)); al=collections.Counter()
for x in C.values(): al.update(x)
print(al)
for w,x in sorted(C.items(),key=lambda x:-sum(x[1].values()))[:14]: print(w,dict(x))
