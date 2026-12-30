import torch,pickle,gzip
import train_clause as X; from naomi.clause import ClauseNet
import torch.nn.functional as F
C=X.ready(pickle.load(gzip.open("/tmp/ready3.gz","rb")),"cpu"); A=C[0]; net=X.load("runs/clause_2026-12-30b/clause_best.pt")
class Pick(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,h):
        z=s.m(h); from naomi.clause import SLOTS,PARTS; q=z.view(len(z),SLOTS,PARTS,-1); return torch.where(q==q.max(-1,keepdim=True).values,0.,-1e4).view_as(z)
class PickKeep(Pick): pass
D,talks=A.tests["new words"]; D2,t2=A.tests["new wording"]
plain=net.choose
for nm in ("as it is","picks one source"):
    net.choose=plain if nm=="as it is" else Pick(plain)
    for k,(d,t) in {"new words":(D,talks),"new wording":(D2,t2)}.items():
        torch.manual_seed(0); r=X.score(net,d,t,400)[0]; print(nm,k,{q:r[q] for q in ("right","both","things","what hangs there, at least")},flush=True)
