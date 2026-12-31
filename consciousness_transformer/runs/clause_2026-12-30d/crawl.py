import torch,pickle,gzip,collections,numpy as np
import train_clause as X; from clauses import CODES; from naomi.clause import *
R=pickle.load(gzip.open("/tmp/ready4.gz","rb")); C=X.ready(R,"cpu"); near=C[0].c.space.near; S=R["facts"]["senses"]; know=X.Known(R["facts"],near,C[0].c.space.basic,"cpu"); net=X.load("runs/clause_2026-12-30d/clause_best.pt"); 
for T in C:
    for D in (T.train,*(d for d,_ in T.tests.values())): D.says=near.big[R["says"]].float()
A=C[0]; 
for name in ("new words","opposites nobody said"):
    D,talks=A.tests[name]; c=collections.Counter(); ex=[]
    for lo in range(0,len(talks),300):
        ids=torch.arange(lo,min(lo+300,len(talks))); mix=torch.randperm(CODES)
        with torch.no_grad(): s=X.read(net,*X.reading(D,ids,mix,drop=torch.ones(len(ids),dtype=bool))); w=net.follow.go(s.mind,s.asked[:,:,0,net.basic:].float(),D.stand[ids],know.links,know.points)
        for i,t in enumerate(ids.tolist()):
            want=[tuple(x) for x in D.way[t].tolist() if x[0]>=0]; got=[tuple(x) for x in w[i].tolist() if x[0]>=0]
            if not want: continue
            k="same way" if got==want else "right place, other way" if got and got[-1][2]==want[-1][2] else "went nowhere" if not got else "stopped too early" if len(got)<len(want) and got==want[:len(got)] else "went too far" if want==got[:len(want)] else "elsewhere"; c[len(want),k]+=1
            if k not in("same way","right place, other way") and len(ex)<9: ex.append((talks[t][3],k,"should: "+" > ".join([str(S[want[0][0]])]+[str(S[x[2]]) for x in want]),"went: "+" > ".join(([str(S[got[0][0]])] if got else [])+[str(S[x[2]]) for x in got])))
    print("##",name,dict(sorted(c.items()))); print(*ex,sep="\n   ")

# short "who is it": how long are the phrases, and is the right one read back at all?
P=C[-1]; D,talks=P.tests["1 to 3 steps"]; ids=torch.tensor([i for i,t in enumerate(talks[:900]) if t[0]=="who is it"][:24]); mix=torch.randperm(CODES); aim=D.folded(2,ids,mix)[0][:,0,:SLOTS]; got=X.said(net,D,ids,mix)[0][0]; W=(near.big.float(),near.forms.float(),near.small.float())
from naomi.folding import unfold,same
for i,t in enumerate(ids[:10].tolist()):
    st=X.sayable(D,t,mix,W); e=[round(float(((got[i,r]-aim[i,r])**2).sum()),3) for r in range(SLOTS) if float((aim[i,r]**2).sum())>1e-6]; n=int((D.rows[2][D.at[2][t]:D.at[2][t+1]][:,3]>0).sum()); print(talks[t][3],"|",talks[t][4] if isinstance(talks[t][4],str) else "", "things hanging",n,"off by",e,flush=True)
