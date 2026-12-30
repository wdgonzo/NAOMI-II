# does whoever does what is right arrive, with objects and only the needed statements in sight; judged by what the decoder takes out
import sys,gzip,pickle,torch,numpy as np,time,collections
sys.path[:0]=["src","scripts"]
import train_rethink as T, repair
from naomi.rethink import *
from naomi.objects import meant
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); few=6000; A=T.Lessons(pack,"cpu",None,few); P=T.Lessons(be,"cpu",A.space.near,few); s=A.space
print("could be made out",float(A.goals["fine"].mean()),float(P.goals["fine"].mean()),"objects of more than one meaning",len(A.things),len(P.things))
for nm,c in (("talks",A),("puzzles",P)):
    G=c.goals; print(nm,"replies with such an object",round(float(((G["say"]>=repair.BLEND)&(G["say"]<repair.HOLE)).any(1).mean()),3),"statements hidden",round(1-float((c.goals["lit"].sum()/(c.train["turn"]>=0).sum())),2))
    for how in ("best","any","least"):
        torch.manual_seed(0); ok=[]; R=[]; un=collections.Counter()
        for q in range(4):
            ids=c.some(64); full=T.heard(c.train,ids); b=T.before(full,G["lit"][ids]); goal={k:v[ids.numpy()] for k,v in G.items() if k!="lit"}; g=begin(b,c.space); n=torch.zeros(64)
            if q%2:
                g=T.right_one(b,c,goal)
                if how=="best" and q==1: print("   the right reply read back:",round(float((meant(draft(g),s.near,s.basic)==T.goal_tree(c.train,ids,c.space)).all(1).float().mean()),3))
                for _ in range(2): g=T.damage(g,c,torch.rand(64)**2)
            for r in range(80):
                cb,ci=torch.nonzero(g.piece&~g.ended[:,None],as_tuple=True)
                if not len(cb): break
                good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(cb,ci)); n+=~g.ended; dd,tt=T.taught_deed(good,look,news,0.0)
                if how!="best":
                    w=torch.rand(good.shape) if how=="any" else torch.tensor([0,1,2,2,2,2,2,2,9,0,0]).float()
                    dd=(good*(1+w)).argmax(1); rel=(news*torch.rand(news.shape)).argmax(1); tt=torch.where(dd==LOOK,look,torch.where(dd==ADD,rel,-1))
                g=act(g,cb,ci,dd,tt,c.point(point),ready)
            ok.append(float(((meant(draft(g),s.near,s.basic)==T.goal_tree(c.train,ids,c.space)).all(1)&g.ended).float().mean())); R+=n.tolist(); un["not ended"]+=int((~g.ended).sum())
        print("  ",how,"arrives",round(np.mean(ok),3),"rounds",round(np.mean(R),1),dict(un),flush=True)
