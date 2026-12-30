import sys,gzip,pickle,torch,time,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T, repair
from clauses import *; from naomi.folding import *; from naomi.objects import apart
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu",None,3000); P=T.Lessons(be,"cpu",A.space.near,1500)
for nm,c in (("talks",A),("puzzles",P)):
    t0=time.time(); D=Clauses(c,c.goals,c.train,"cpu"); print("==",nm,"fine",int(D.fine.sum()),"of",len(D.fine),"paths",len(D.paths),round(time.time()-t0,1),"s; most clauses",D.start.amax(0).tolist())
    near=c.space.near; F,V=len(near.forms),len(near.big); names=[p for p in D.paths]; torch.manual_seed(0); mix=torch.randperm(CODES)
    ids=torch.nonzero(D.fine)[:,0]; ids=ids[torch.randperm(len(ids))[:60]]
    for part,wn in ((2,"replies"),(1,"told")):
        ok=n=no=0; X,note=D.folded(part,ids,mix); bad=[]
        for j,t in enumerate(ids.tolist()):
            r=D.rows[part][D.at[part][t]:D.at[part][t+1]]; whos=torch.arange(32); somebody=torch.zeros(32,c.space.at.shape[1])
            for x in torch.cat([D.rows[p][D.at[p][t]:D.at[p][t+1]] for p in range(3)]).tolist():
                if x[5]>=0: somebody[x[5]%32]=c.space.at[x[4]]+D.code[mix[x[5]]]
            S=Sayable(near.big.float(),near.forms,near.small,somebody)
            for k,slot in {(a[1],a[2]) for a in r.tolist() if a[3]>0}:
                want=[]
                for x in r.tolist():
                    if (x[1],x[2])!=(k,slot) or x[3]==0: continue
                    p=names[x[3]]
                    if x[5]>=0: want.append((p,(3,x[5]%32))); continue
                    w=x[8] if part==2 else int(c.word[x[4]])
                    if w>=repair.BLEND: ms,f=c.things[w]; want+=[(p,(0,m)) for m in ms]+[(p,(1,f))]*(f!=c.bare)
                    elif w>=V*F: want.append((p,(2,w-V*F)))
                    else: want.append((p,(0,w//F))); want+= [(p,(1,w%F))]*(w%F!=c.bare)
                got=unfold(X[j,k,slot,1],D.turn,S); n+=1; g=same(got)==same(want); ok+=g; no+=len(want)
                if not g and len(bad)<3: bad.append((sorted(want),sorted(got)))
            if n>=120: break
        print(wn,"what hangs in a slot, read back as it was:",round(ok/n,3),"of",n,"slots, things in one on average",round(no/n,1)); [print("   ",b) for b in bad]
