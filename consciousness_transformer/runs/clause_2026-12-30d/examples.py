import torch,pickle,gzip,collections
import train_clause as X; from naomi.clause import *; from naomi.folding import *; from naomi.mind import RELATIONS; from clauses import CODES
R=pickle.load(gzip.open("/tmp/ready4.gz","rb")); p=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); W=p["plain"]["words"]; del p; C=X.ready(R,"cpu"); A=C[0]
net=X.load("runs/clause_2026-12-30d/clause_best.pt"); near=A.c.space.near; words=(near.big.float(),near.forms.float(),near.small.float())
def item(w): return str(W["senses"][w[1]]) if w[0]==0 else "/form%d"%w[1] if w[0]==1 else str(W["small senses"][w[1]] or "small%d"%w[1]).replace("fn.en.","") if w[0]==2 else "<who%d>"%w[1]
def head(v,s): return "+".join(item(w) for q,w in unfold(v@net.turn[1],net.turn,s,6) if q==(1,)) or "(blend)"
def rest(v,s): return "["+", ".join(".".join(map(str,q))+" "+item(w) for q,w in sorted(unfold(v,net.turn,s,8)))+"]"
D,talks=A.tests["new wording"]; torch.manual_seed(0)
for kind in ("two_facts","time","nobody_said","known"):
    ids=torch.tensor([i for i,t in enumerate(talks) if t[0]==kind][:24]); mix=torch.randperm(CODES); aim=D.folded(2,ids,mix)[0][:,:,:SLOTS]; got=X.said(net,D,ids,mix); why=collections.Counter(); shown=0; right=0
    for i,t in enumerate(ids.tolist()):
        s=X.sayable(D,t,mix,words); y,a=got[0][0][i],aim[i,0]; faults=[]
        n=int(D.start[t,2]); m=sum(int(g[1][i]) for g in got)
        if n!=m: faults.append(("sentences",f"{m} not {n}"))
        for r in range(SLOTS):
            u,v=float((y[r,0]**2).sum())>1e-6,float((a[r,0]**2).sum())>1e-6; nm=RELATIONS[r-1] if r else "SAYS"
            if u!=v: faults.append((nm,"extra" if u else "missing")); continue
            if not u: continue
            z=X.called(torch.stack([y[r,0],a[r,0]]),near,{0:s},torch.zeros(2,dtype=torch.long))
            if z[0]!=z[1]: faults.append((nm,"thing",head(y[r,0],s)+" | right "+head(a[r,0],s)))
            if float(((y[r,1]-a[r,1])**2).sum())>.02 and same(unfold(y[r,1],net.turn,s))!=same(unfold(a[r,1],net.turn,s)): faults.append((nm,"hangs",rest(y[r,1],s)+" | right "+rest(a[r,1],s)))
        for k2 in range(1,n):
            if k2<len(got):
                y2,a2=got[k2][0][i],aim[i,k2]
                for r in range(SLOTS):
                    u,v=float((y2[r,0]**2).sum())>1e-6,float((a2[r,0]**2).sum())>1e-6; nm='2nd '+(RELATIONS[r-1] if r else 'SAYS')
                    if u!=v: faults.append((nm,'extra' if u else 'missing')); continue
                    if not u: continue
                    z=X.called(torch.stack([y2[r,0],a2[r,0]]),near,{0:s},torch.zeros(2,dtype=torch.long))
                    if z[0]!=z[1]: faults.append((nm,'thing',head(y2[r,0],s)+' | right '+head(a2[r,0],s)))
                    if float(((y2[r,1]-a2[r,1])**2).sum())>.02 and same(unfold(y2[r,1],net.turn,s))!=same(unfold(a2[r,1],net.turn,s)): faults.append((nm,'hangs',rest(y2[r,1],s)+' | right '+rest(a2[r,1],s)))
        right+=not faults
        for f in faults: why[f[:2]]+=1
        if (faults or i%7==0) and shown<3: shown+=1; print("  ",talks[t][2][-170:],"|",talks[t][3],"|",talks[t][4],"\n        ",faults[:3])
    print("##",kind,"right",right,"of",len(ids),dict(why.most_common(8)),"\n",flush=True)
