import sys,gzip,pickle,torch,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T
from naomi.rethink import *
import naomi.rethink as R
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside")
A=T.Lessons(pack,"cpu"); P=T.Lessons(be,"cpu",A.space.near); net=T.load(sys.argv[1]); old=Rethinker.choose
def rule(c,draw=None,bias=0.0):
    lp=c.deed.clone(); lp[:,NOTHING]-=bias; deed=lp.argmax(-1)
    # a talk in which nobody moves: whoever wants to most does
    busy=torch.zeros(len(c.end),dtype=torch.bool); busy[c.b[deed!=NOTHING]]=True
    rest=lp.clone(); rest[:,NOTHING]=-1e9; w,d=rest.max(-1)
    for t in torch.nonzero(~busy)[:,0]:
        k=torch.nonzero(c.b==t)[:,0]
        if len(k): j=k[w[k].argmax()]; deed[j]=d[j]
    to=torch.where(deed==LOOK,c.look.argmax(-1),torch.where(deed==ADD,c.rel.argmax(-1),-1)); return deed,to,c.end.sigmoid()>.5
gen=torch.Generator().manual_seed(0)
for nm,f in (("as is",old),("drawn",lambda c,draw=None:old(c,gen)),("nobody moves: one does",rule),("bias 1",lambda c,draw=None:rule(c,bias=1.)),("bias 2",lambda c,draw=None:rule(c,bias=2.))):
    Rethinker.choose=staticmethod(f)
    for c in (A,P):
        for k,(d,t) in c.tests.items():
            if "opp" in k: continue
            r=T.score(net,d,t,c.space,limit=40,most=96)[0]; print(f"{nm:24s} {k:14s}",{x:r[x] for x in ("right","both","never ends","rounds")},flush=True)
