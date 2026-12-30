import torch,pickle,gzip,collections,numpy as np
import train_clause as X; from naomi.clause import *; from clauses import CODES
R=pickle.load(gzip.open("/tmp/ready.gz","rb")); C=X.ready(R,"cpu"); A=C[0]
net=X.load("runs/clause_2026-12-30/clause_best.pt"); near=A.c.space.near
W=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb"))["plain"]["words"]["senses"]; Y,N=near.big[W.index("yes.n.01")].float(),near.big[W.index("no.a.01")].float()
real=X.said
for name in ("new words",):
    D,talks=A.tests[name]; both={}
    for fix in (True,):
        c=collections.Counter(); per=collections.defaultdict(collections.Counter); hold=[]
        def said(net,D,ids,mix,turns=2,**k):
            out=real(net,D,ids,mix,turns,**k); aim=D.folded(2,ids,mix)[0][:,0,:SLOTS,0,52:]; y,g=out[0]; z=y[:,:,0,52:]
            q=(lambda v,w:(v@w)/(w@w)); ay,an=q(aim,Y),q(aim,N); m=(torch.maximum(ay,an)>.8); m&=((aim@Y)-(aim@N)).abs()>.3
            dy=((z-z*0)@torch.linalg.pinv(torch.stack([Y,N],1)).T) # shares of yes and of no
            for b,s in m.nonzero().tolist():
                a=dy[b,s]; want=int(an[b,s]>ay[b,s]); k_=talks[int(ids[b])][0]
                st="right" if a[want]>.5 and a[1-want]<.5 and a[want]-a[1-want]>.3 else "wrong" if a[1-want]-a[want]>.3 else "undecided"
                c[st]+=1; per[k_][st]+=1
                if fix: y[b,s,0,52:]+=((1 if want==0 else 0)-a[0])*Y+((1 if want==1 else 0)-a[1])*N
            return out
        X.said=said; torch.manual_seed(0); res,r=X.score(net,D,talks); both[fix]=(res["right"],res["both"])
        if not fix: print("##",name,"yes or no:",dict(c),{k:dict(v) for k,v in per.items()})
    print("   as it is (right, both)","0.567 0.464","| if yes and no were always right",both[True],flush=True)
