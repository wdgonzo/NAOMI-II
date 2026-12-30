import torch,pickle,gzip,time
import train_clause as X; from naomi.clause import *; from clauses import CODES
from torch.utils.flop_counter import FlopCounterMode
from torch.utils._python_dispatch import TorchDispatchMode
class Ops(TorchDispatchMode):
    n=0
    def __torch_dispatch__(s,f,t,a=(),k=None): s.n+=1; return f(*a,**(k or {}))
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=X.Talks(pack,"cpu",None,6000); P=X.Talks(be,"cpu",A.c.space.near,6000)
net=ClauseNet(729); print("practice words to tell apart",len(A.c.said),len(P.c.said))
def m(name,f):
    t=time.time()
    with FlopCounterMode(display=False) as c, Ops() as o: r=f()
    print(f"  {name}: {c.get_total_flops()/1e9:.1f} Gflop, {o.n} ops, {time.time()-t:.2f}s cpu",flush=True); return r
torch.manual_seed(0)
for T in (A,P):
    ids=T.some(192); mix=torch.randperm(CODES); D=T.train; print("clauses of the kept", X.reading(D,ids,mix)[1].shape[1], "sentences", int(D.start[ids,2].max()))
    aim=m("fold replies",lambda:D.folded(2,ids,mix)[0][:,:,:SLOTS]); q=m("fold what is read",lambda:X.reading(D,ids,mix)); s=m("read",lambda:X.read(net,*q)); r=m("say",lambda:net.say(s,(aim[:,0,:,0]**2).sum(-1)>1e-6)); L=m("loss",lambda:X.loss_of(r,aim[:,0],D.start[ids,2]>0,D.start[ids,2]==1,T.c,aim[...,1,:].flatten(0,2)[:1500])); m("back",lambda:sum(L.values()).backward())
