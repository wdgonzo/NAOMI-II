import torch,pickle,gzip,collections
import train_clause as X; from naomi.clause import *; from naomi.folding import *; from naomi.mind import RELATIONS; from clauses import CODES
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=X.Talks(pack,"cpu",None,600); P=X.Talks(be,"cpu",A.c.space.near,600)
W=pack["plain"]["words"]; print(str(W["senses"][:3])[:200],str(W["small senses"][:5])[:200])
net=X.load("runs/clause_2026-12-29/clause_best.pt"); near=A.c.space.near; words=(near.big.float(),near.forms.float(),near.small.float()); O=[e for e in torch.eye(0)]
def item(w): return str(W["senses"][w[1]]) if w[0]==0 else "/form%d"%w[1] if w[0]==1 else str(W["small senses"][w[1]]) if w[0]==2 else "<who%d>"%w[1]
def read(c,s,t):
    out=[]
    for r in range(SLOTS):
        if (c[r,0]**2).sum()<1e-6: continue
        h=unfold(c[r,0]@net.turn[1],net.turn,s,6); h=[item(w) for p,w in h if p==(1,)]
        z=unfold(c[r,1],net.turn,s,8) if (c[r,1]**2).sum()>.05 else []
        out.append((RELATIONS[r-1] if r else "SAYS")[:9]+": "+"+".join(h)+(" ["+", ".join(item(w) for p,w in sorted(z))+"]" if z else ""))
    return " | ".join(out)
torch.manual_seed(5)
for T in (A,P):
  for name,(D,talks) in T.tests.items():
    if "nobody" in name: n=[0,1]
    else: n=torch.randperm(500)[:9].tolist()
    ids=torch.tensor(n); mix=torch.randperm(CODES); aim=D.folded(2,ids,mix)[0][:,:,:SLOTS]; got=X.said(net,D,ids,mix); print("\n#####",name)
    for i,t in enumerate(n):
        s=X.sayable(D,t,mix,words); print(talks[t][0],"|",*[str(x)[-260:] for x in talks[t][2:]],sep="\n   "); print("   RIGHT",read(aim[i,0],s,t)); print("   NET  ",read(got[0][0][i],s,t),flush=True)
