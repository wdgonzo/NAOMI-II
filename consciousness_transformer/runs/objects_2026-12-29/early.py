import sys,gzip,pickle,torch,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T, repair
from naomi.rethink import *
N=["NOTHING","LOOK","WRITE","NAME","TAKE","ADD","APART","DROP","OPEN","KEEP","CORRECT"]
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu",None,600); P=T.Lessons(be,"cpu",A.space.near,600); net=T.load(sys.argv[1])
for nm,c in (("talks",A),("puzzles",P)):
  for mode in ("led","alone"):
    torch.manual_seed(0); ids=c.some(64); b=T.before(T.heard(c.train,ids),c.goals["lit"][ids]); goal={k:v[ids.numpy()] for k,v in c.goals.items() if k!="lit"}; g=begin(b,c.space); C=collections.defaultdict(lambda:[0,0]); wr=[0,0]; con=collections.Counter()
    for r in range(14):
        if g.ended.all(): break
        with torch.no_grad(): ch=net.look(g,c.space)
        good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(ch.b,ch.i)); deed,to,end=net.choose(ch); on=~g.ended
        if r<7: print(nm,mode,"round",r,"still going",int(on.sum()),"ready",int((ready&on).sum()),"says ready",int((end&on).sum()),"sure of ready: where it is",round(float(ch.end[on&ready].sigmoid().mean()),2) if (on&ready).any() else "-","where not",round(float(ch.end[on&~ready].sigmoid().mean()),2) if (on&~ready).any() else "-","pieces",round(float(g.piece[on].sum(1).float().mean()),1))
        ok=good.gather(1,deed[:,None])[:,0]&~((deed==LOOK)&(to!=look))
        for k in range(len(ch.b)):
            if known[k]: w="/".join(N[x] for x in torch.nonzero(good[k])[:,0].tolist()); C[w][0]+=1; C[w][1]+=int(ok[k]); con[(w,N[int(deed[k])])]+=int(not ok[k])
        w=torch.nonzero(known&good[:,WRITE])[:,0]
        if len(w): wr[0]+=len(w); wr[1]+=int((T.repair.number(*T.apart(ch.made[w],c.space.near),c.space.near)==point[w]).sum())
        if mode=="led": dd,tt=T.taught_deed(good,look,news,0.0); g=act(g,ch.b,ch.i,dd,tt,c.point(point),ready,ch.note)
        else: g=act(g,ch.b,ch.i,deed,to,ch.made,end,ch.note)
    print("  ",{k:f"{v[1]/v[0]:.2f} of {v[0]}" for k,v in sorted(C.items(),key=lambda x:-x[1][0])[:8]},"right word",wr); print("   mistakes",con.most_common(5))
