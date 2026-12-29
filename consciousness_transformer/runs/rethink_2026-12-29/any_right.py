# whoever always does something that is right, whichever it is, has to arrive
import sys,gzip,pickle,torch,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T
from naomi.maker import tree
from naomi.rethink import *
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside")
A=T.Lessons(pack,"cpu"); P=T.Lessons(be,"cpu",A.space.near)
for nm,c in (("talks",A),("puzzles",P)):
  for how in ("best","any","least"):
    torch.manual_seed(0); ok=[]; R=[]
    for q in range(4):
        ids=c.some(64); b=T.heard(c.train,ids); goal={k:v[ids.numpy()] for k,v in c.goals.items()}; g=begin(b,c.space); n=torch.zeros(64)
        if q%2:
            g=T.right_one(b,c,goal)
            for _ in range(2): g=T.damage(g,c,torch.rand(64)**2)
        for r in range(80):
            cb,ci=torch.nonzero(g.piece&~g.ended[:,None],as_tuple=True)
            if not len(cb): break
            good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(cb,ci)); n+=~g.ended
            dd,tt=T.taught_deed(good,look,news,0.0)
            if how!="best":
                w=torch.rand(good.shape) if how=="any" else torch.tensor([0,1,2,2,2,2,2,2,9,0,0]).float()
                dd=(good*(1+w)).argmax(1); rel=(news*torch.rand(news.shape)).argmax(1); tt=torch.where(dd==LOOK,look,torch.where(dd==ADD,rel,-1))
            g=act(g,cb,ci,dd,tt,c.point(point),ready)
        want=T.goal_of(T.b_memory(b,c.space),c.space,c.train,ids); ok.append(((tree(draft(g),c.space.near)==want).all(1)&g.ended).float().mean().item()); R+=n.tolist()
    print(nm,how,"arrives",round(np.mean(ok),3),"rounds",round(np.mean(R),1),flush=True)
