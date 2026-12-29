import sys,gzip,pickle,torch,numpy as np,collections
sys.path[:0]=["src","scripts"]
import train_rethink as T
from naomi.maker import tree
from naomi.rethink import *
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside")
A=T.Lessons(pack,"cpu"); P=T.Lessons(be,"cpu",A.space.near)
for nm,c in (("talks",A),("puzzles",P)):
  torch.manual_seed(0); C=collections.defaultdict(collections.Counter); S=collections.defaultdict(collections.Counter); R=[]; ok=[]
  for _ in range(8):
    ids=c.some(64); b=T.heard(c.train,ids); goal={k:v[ids.numpy()] for k,v in c.goals.items()}; g=begin(b,c.space); n=torch.zeros(64)
    for r in range(60):
        cb,ci=torch.nonzero(g.piece&~g.ended[:,None],as_tuple=True)
        if not len(cb): break
        good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(cb,ci)); cl=T.called(g,c,b.row); n+=~g.ended
        for k in range(len(cb)):
            t,i=int(cb[k]),int(ci[k]); w=lambda x:-9 if x<0 else -8 if cl[t,x]>=T.NOBODY else int(cl[t,x])
            up=int(g.up[t,i]); a="".join("x" if z else "." for z in good[k].tolist())
            if known[k]:
                key=(w(i),int(g.rel[t,i]),w(int(g.at[t,i])),w(up) if up>=0 else -9,tuple(sorted((int(g.rel[t,q]),w(q) if g.how[t,q] else -7) for q in torch.nonzero((g.up[t]==i)&(g.layer[t]==DRAFT))[:,0].tolist())))
                S[key][a]+=1
                if r==1: C[(w(i),int(g.rel[t,i]))]["keep" if good[k,NOTHING] or good[k,ADD] else "delete" if good[k,DROP] else "becomes"]+=1
        dd,tt=T.taught_deed(good,look,news,0.0); g=act(g,cb,ci,dd,tt,c.point(point),ready)
    want=T.goal_of(T.b_memory(b,c.space),c.space,c.train,ids); ok.append(((tree(draft(g),c.space.near)==want).all(1)&g.ended).float().mean().item()); R+=n.tolist()
  f=lambda D:round(sum(max(x.values()) for x in D.values())/max(1,sum(sum(x.values()) for x in D.values())),3)
  loss=collections.Counter(); tot=collections.Counter()
  N=["NOTHING","LOOK","WRITE","NAME","TAKE","ADD","APART","DROP","OPEN","KEEP","CORRECT"]; nn=lambda a:"/".join(N[j] for j,z in enumerate(a) if z=="x")
  for x in S.values():
    m=max(x,key=x.get)
    for a,v in x.items():
      tot[nn(a)]+=v
      if a!=m: loss[(nn(a),"guessed",nn(m))]+=v
  print("  unsettled:",loss.most_common(7)); print("  taught:",dict(tot))
  al=collections.Counter(); [al.update(x) for x in C.values()]
  print(nm,"right reply",np.mean(ok),"rounds",np.mean(R),np.percentile(R,[50,90,99]),"leftovers: best guess from word+role",f(C),dict(al),"| all rounds, best guess from what it says/role/sees/hangs on",f(S))
