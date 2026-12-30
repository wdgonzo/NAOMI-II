# the right reply itself, handed in as if the net had said it: does the exam call it right? and with things exchanged, wrong?
import torch,pickle,gzip,sys
import train_clause as X
from naomi.clause import *
from clauses import CODES
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=X.Talks(pack,"cpu",None,200); P=X.Talks(be,"cpu",A.c.space.near,200)
class N(torch.nn.Module):
    def __init__(s): super().__init__(); s.turn=A.train.turn
    config={}
real=X.said
for blur in ("swap","ask"):
    for T in (A,P):
        for k,(D,talks) in T.tests.items():
            def fake(net,D,ids,mix,turns=2,**_):
                aim,_n=D.folded(2,ids,mix); aim=aim[:,:,:SLOTS]
                if blur=="swap": aim=aim.clone(); aim[:,:,[2,3]]=aim[:,:,[3,2]]
                elif blur=="ask":
                    q=X.reading(D,ids,mix)[0]; return [(q,torch.ones(len(ids),dtype=bool))]
                elif blur: 
                    e=torch.randn_like(aim); aim=aim+e/e.norm(dim=-1,keepdim=True)*blur*((aim**2).sum(-1,keepdim=True)>1e-6)
                return [(aim[:,j],D.start[ids,2]>j) for j in range(aim.shape[1])]
            X.said=fake; got,_r=X.score(N(),D,talks,most=100); print(blur,k,{a:b for a,b in got.items() if a!="by kind"},"can be said at all",round(float(D.fine.float().mean()),3),flush=True)
