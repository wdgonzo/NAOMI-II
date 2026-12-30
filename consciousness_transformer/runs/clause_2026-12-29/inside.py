import torch,pickle,gzip,collections
import train_clause as X, repair; from naomi.clause import *; from clauses import CODES
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=X.Talks(pack,"cpu",None,600); P=X.Talks(be,"cpu",A.c.space.near,600)
net=X.load("runs/clause_2026-12-29/clause_best.pt"); near=A.c.space.near; F,V=len(near.forms),len(near.big); words=(near.big.float(),near.forms.float(),near.small.float())
for T in (A,P):
  for name,(D,talks) in T.tests.items():
    ids=torch.nonzero(D.fine)[:,0][:400]; mix=torch.randperm(CODES); aim=D.folded(2,ids,mix)[0][:,:,:SLOTS]; got=X.said(net,D,ids,mix); q=X.reading(D,ids,mix); y,a=got[0][0],aim[:,0]
    b,r=torch.nonzero(((a[...,0,:]**2).sum(-1)>1e-6)&((a[...,0,52:]**2).sum(-1)>1e-6),as_tuple=True); w={t:X.sayable(D,int(ids[t]),mix,words) for t in b.unique().tolist()}
    ok=X.called(y[b,r,0],near,w,b)==X.called(a[b,r,0],near,w,b); c=collections.defaultdict(list)
    for i in range(len(b)):
        t=int(ids[b[i]]); v=a[b[i],r[i],0]; heads=q[1][b[i],:,:,0]
        if (((heads-v)**2).sum(-1)<1e-3).any(): k="is a slot of what it read"
        elif (((heads[...,52:]-v[52:])**2).sum(-1)<1e-2).any(): k="the same meaning in another form"
        else:
            pts=[]
            for p in (0,1):
                R=D.rows[p][D.at[p][t]:D.at[p][t+1]]; R=R[(R[:,7]==1)|(p==0)]; pts.append(T.c.lies[R[:,4]].float()+D.somebody(R[:,5],mix)); 
            pts=torch.cat(pts); d=((pts-v)**2).sum(1).min(); d2=((pts[:,52:]-v[52:])**2).sum(1).min()
            k="inside a phrase that it read" if d<1e-3 or d2<1e-2 else "nowhere in what it read"
        c[k].append(bool(ok[i]))
    print("##",name,{k:(round(sum(v)/len(v),2),len(v)) for k,v in sorted(c.items())},flush=True)
