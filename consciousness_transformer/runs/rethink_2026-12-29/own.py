# along its own way: is what it does right, by deed; how it ends up
import sys,gzip,pickle,torch,numpy as np,collections
sys.path[:0]=["src","scripts"]
import train_rethink as T, repair
from naomi.rethink import *
N=["NOTHING","LOOK","WRITE","NAME","TAKE","ADD","APART","DROP","OPEN","KEEP","CORRECT"]
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside")
A=T.Lessons(pack,"cpu"); P=T.Lessons(be,"cpu",A.space.near)
net=T.load(sys.argv[1]); torch.manual_seed(0)
for nm,c in (("talks",A),("puzzles",P)):
  ids=c.some(48); b=T.heard(c.train,ids); goal={k:v[ids.numpy()] for k,v in c.goals.items()}
  for mode in ("led","alone"):
    g=begin(b,c.space); ct=collections.defaultdict(lambda:[0,0,0]); J=collections.Counter(); conf=collections.Counter(); size=[]; miss=collections.Counter()
    for r in range(30):
        if g.ended.all(): break
        with torch.no_grad(): ch=net.look(g,c.space)
        good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(ch.b,ch.i))
        deed,to,end=net.choose(ch)
        near=c.space.near(ch.made)[0]
        for k in range(len(ch.b)):
            if not known[k]: conf["unknown"]+=1; continue
            d=int(deed[k]); ok=bool(good[k,d])
            if d==LOOK: ok=ok and int(to[k])==int(look[k])
            if d==ADD: ok=ok and bool(news[k,int(to[k])])
            if d==WRITE and ok: ok=int(near[k])==int(point[k]) ; conf["write right word" if ok else "write wrong word"]+=1
            w="/".join(N[x] for x in torch.nonzero(good[k])[:,0].tolist()) or "NOTHING*"
            ct[w][0]+=1; ct[w][1]+=ok
            if not ok: miss[(w,N[d])]+=1
        for t in range(len(end)):
            if not g.ended[t]: J[(bool(ready[t]),bool(end[t]))]+=1
        if mode=="led":
            dd,tt=T.taught_deed(good,look,news,0.0); g=act(g,ch.b,ch.i,dd,tt,c.point(point),ready,ch.note)
        else: g=act(g,ch.b,ch.i,deed,to,ch.made,end,ch.note)
        size.append(float((g.piece).sum(1).float().mean()))
    print("==",nm,mode,"ended",float(g.ended.float().mean()),"pieces",[round(x,1) for x in size[::4]],dict(conf)); print(" judge (ready,said ready):",dict(J))
    for w,(n,ok,_) in sorted(ct.items(),key=lambda x:-x[1][0])[:8]: print(f"   {w:28s} {n:6d} right {ok/n:.2f}")
    print("   mistakes",miss.most_common(8))
