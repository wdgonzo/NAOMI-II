# the word that decides: is it a slot in the statement AND a slot in the question, or inside a phrase in either?  and how long would the reading be if every phrase were a small clause of its own
import torch,pickle,gzip,collections
import train_clause as X; from naomi.clause import *; from clauses import CODES
R=pickle.load(gzip.open("/tmp/ready.gz","rb")); C=X.ready(R,"cpu"); A=C[0]; near=A.c.space.near; net=X.load("runs/clause_2026-12-30/clause_best.pt")
W=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb"))["plain"]["words"]["senses"]; Y,N=near.big[W.index("yes.n.01")].float(),near.big[W.index("no.a.01")].float(); P=torch.linalg.pinv(torch.stack([Y,N],1)).T
for name in ("new words","new wording"):
    D,talks=A.tests[name]; c=collections.defaultdict(collections.Counter)
    hold=lambda t:{int(p):[(int(x[3])==0,(int(x[4]) if x[5]<0 else -int(x[5])-1)) for x in D.rows[p][D.at[p][t]:D.at[p][t+1]] if p==0 or x[7]==1] for p in (0,1)}
    for lo in range(0,len(talks),128):
        ids=torch.arange(lo,min(lo+128,len(talks))); mix=torch.randperm(CODES); aim=D.folded(2,ids,mix)[0][:,0,:SLOTS,0,52:]
        with torch.no_grad(): s=net.say(X.read(net,*X.reading(D,ids,mix))).clause[:,:,0,52:]@P; t=aim@P
        for i in range(0,len(ids),2):
            m=(t[i].max(-1).values>.8)&(t[i+1].max(-1).values>.8)
            if not m.any(): continue
            k=int(m.nonzero()[0])
            if int(t[i,k].argmax())==int(t[i+1,k].argmax()): continue
            a,b=hold(int(ids[i])),hold(int(ids[i+1])); top=lambda h,p:{w for f,w in h[p] if f}; al=lambda h,p:{w for f,w in h[p]}
            diff=(al(a,1)^al(b,1)); q_all,q_top=al(a,0),top(a,0); shared=diff&q_all
            key="the word that differs is not in the question" if not shared else "in a slot of both" if any(w in q_top and (w in top(a,1) or w in top(b,1)) for w in shared) else "inside a phrase of one or both"
            if not diff: key="same words, other places"
            for j in (i,i+1): c[key]["decided" if (s[j,k,0]-s[j,k,1]).abs()>.3 else "undecided"]+=1
    print("##",name,{k:(dict(v),"undecided",round(v["undecided"]/sum(v.values()),2)) for k,v in c.items()},flush=True)
