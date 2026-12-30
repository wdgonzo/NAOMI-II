import torch,pickle,gzip,collections
import train_clause as X; from naomi.clause import *; from naomi.folding import *; from naomi.objects import apart; from clauses import CODES
R=pickle.load(gzip.open("/tmp/ready3.gz","rb")); pk=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); W=pk["plain"]["words"]; print("words keys",list(W)); print("forms",[ (i,str(x)[:120]) for i,x in enumerate(W.get("forms",[])) ]); del pk
C=X.ready(R,"cpu"); A=C[0]; near=A.c.space.near; words=(near.big.float(),near.forms.float(),near.small.float()); F=words[1]; print("forms apart:",[[round(float((F[i]-F[j]).norm()),2) for j in (8,9,10)] for i in (8,9,10)]); SM=words[2]; nm=[str(x) for x in W["small senses"]]
d=torch.cdist(SM,SM)+torch.eye(len(SM))*9; pr=(d<.35).nonzero(); print("small words closer than .35:",[(nm[i].replace("fn.en.","") or i,nm[j].replace("fn.en.","") or j,round(float(d[i,j]),2)) for i,j in pr.tolist() if i<j][:40])
net=X.load("runs/clause_2026-12-30c/clause_best.pt"); W_=near.big[R["says"]].float()
for name in ("new words","new wording"):
    D,talks=A.tests[name]; tot=collections.Counter(); only=collections.Counter(); wrong=0; torch.manual_seed(0); gen=torch.randperm(len(talks))[:420]
    for lo in range(0,len(gen),140):
        ids=gen[lo:lo+140]; mix=torch.randperm(CODES); aim=D.folded(2,ids,mix)[0][:,:,:SLOTS]; got=X.said(net,D,ids,mix); long_=sum(g.long() for _y,g in got)
        for i,t in enumerate(ids.tolist()):
            if not D.fine[t]: continue
            s=X.sayable(D,t,mix,words); fs=set(); n=int(D.start[t,2])
            if int(long_[i])!=n: fs.add("how many sentences")
            for k in range(min(n,len(got))):
                y,a=got[k][0][i],aim[i,k]
                for r in range(SLOTS):
                    u,v=float((y[r,0]**2).sum())>1e-6,float((a[r,0]**2).sum())>1e-6
                    if u!=v: fs.add("a slot too many or few"); continue
                    if not u: continue
                    z=X.called(torch.stack([y[r,0],a[r,0]]),near,{0:s},torch.zeros(2,dtype=torch.long))
                    if z[0]!=z[1]:
                        q=torch.linalg.pinv(W_)[:, :2]; e=(y[r,0,52:]@q-a[r,0,52:]@q).abs().max()>.35; (pu,fu),(pv,fv)=apart(y[r,0][None],near),apart(a[r,0][None],near)
                        big=(a[r,0,52:]**2).sum()>.1
                        fs.add("yes and no mixed" if e else "only the form of the word" if big and torch.equal(pu,pv) else "another small word" if not big else "another thing, or a blend")
                    if float(((y[r,1]-a[r,1])**2).sum())>.02:
                        gu,ga=unfold(y[r,1],net.turn,s),unfold(a[r,1],net.turn,s)
                        if same(gu)!=same(ga): fs.add("a clause inside the clause" if any(len(p)>1 and p[0]==6 and p[1] in(2,3) for p,_w in ga) else "what hangs on a thing")
            if fs:
                wrong+=1
                for f in fs: tot[f]+=1
                if len(fs)==1: only[next(iter(fs))]+=1
    print("##",name,"wrong",wrong,"of",len(gen)); [print("   ",f"{k}: in {v}; alone to blame in {only[k]}") for k,v in tot.most_common()]
