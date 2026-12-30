# the exam as on the GPU: words kept in halves, all talks of every exam, replies near enough that every one is read out; what is held at once
import torch,pickle,gzip,time,resource
import train_clause as X
from naomi.clause import *; from torch.utils._python_dispatch import TorchDispatchMode
import weakref
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=X.Talks(pack,"cpu",None,300); P=X.Talks(be,"cpu",A.c.space.near,300)
near=A.c.space.near; near.big=near.big.half()
class Held(TorchDispatchMode):
    now=top=0
    def __torch_dispatch__(s,f,types,args=(),kw=None):
        out=f(*args,**(kw or {}))
        for x in out if isinstance(out,(tuple,list)) else [out]:
            if isinstance(x,torch.Tensor):
                st=x.untyped_storage(); k=st._cdata
                if k not in s.ids:
                    n=st.nbytes(); s.ids[k]=n; s.now+=n; s.top=max(s.top,s.now)
                    weakref.finalize(st,s.gone,k)
        return out
    def gone(s,k): s.now-=s.ids.pop(k,0)
    def __init__(s): super().__init__(); s.ids={}
class N(torch.nn.Module):
    def __init__(s): super().__init__(); s.turn=A.train.turn
def fake(net,D,ids,mix,turns=2,**_):
    aim,_n=D.folded(2,ids,mix); aim=aim[:,:,:SLOTS]; e=torch.randn_like(aim); aim=aim+e/e.norm(dim=-1,keepdim=True)*.3*((aim**2).sum(-1,keepdim=True)>1e-6)
    return [(aim[:,j],D.start[ids,2]>j) for j in range(aim.shape[1])]
X.said=fake
for T in (A,):
    for k,(D,talks) in T.tests.items():
        t=time.time(); h=Held()
        with h: got,_=X.score(N(),D,talks,most=100)
        print(k,got["right"],"most held at once",round(h.top/1e9,2),"GB",round(time.time()-t),"s",flush=True)
