import sys,gzip,pickle,torch,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T, repair
from naomi.rethink import *
from naomi.thinker import ASKED
N=["NOTHING","LOOK","WRITE","NAME","TAKE","ADD","APART","DROP","OPEN","KEEP","CORRECT"]
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu",None,1500); P=T.Lessons(be,"cpu",A.space.near,1500); net=T.load(sys.argv[1])
for nm,c in (("talks",A),("puzzles",P)):
    torch.manual_seed(0); ch_=collections.Counter(); p=collections.defaultdict(list); W=collections.Counter(); val=collections.Counter(); r1=collections.Counter()
    for q in range(4):
        ids=c.some(64); b=T.before(T.heard(c.train,ids),c.goals["lit"][ids]); goal={k:v[ids.numpy()] for k,v in c.goals.items() if k!="lit"}; g=begin(b,c.space)
        for r in range(30):
            if g.ended.all(): break
            with torch.no_grad(): ch=net.look(g,c.space)
            good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(ch.b,ch.i)); deed,to,end=net.choose(ch); th=T.things(g,c,T.called(g,c,b.row))[0]
            w=torch.nonzero(known&good[:,WRITE])[:,0]; near=repair.number(*T.apart(ch.made[w],c.space.near),c.space.near) if len(w) else w
            for j,k in enumerate(w.tolist()):
                t,i=int(ch.b[k]),int(ch.i[k]); a=int(g.at[t,i]); x=int(point[k]); kind="an object of several, as it stands there" if int(th[t,a])==x else "an object put together" if x>=repair.BLEND else "a word of its own, by the question" if g.layer[t,a]==ASKED else "a word of its own, by a statement"
                W[kind]+=1; W[kind+", right vector"]+=int(near[j])==x; ch_[(kind,N[int(deed[k])])]+=1; p[kind].append(ch.deed[k].exp()); val[x if x<repair.BLEND else -1]+=1
                if kind.startswith("an object of several"): r1["and TAKE is right too" if good[k,TAKE] else "TAKE not allowed: something hangs on it" if bool(((g.up[t]==i)&g.piece[t]).any()) else "TAKE not said"]+=1
            dd,tt=T.taught_deed(good,look,news,0.0); g=act(g,ch.b,ch.i,dd,tt,c.point(point),ready,ch.note)
    print(nm,dict(W)); print("  does",ch_.most_common(9)); print("  ",dict(r1)); print("  how sure of WRITE",{k:round(float(torch.stack(v).mean(0)[WRITE]),3) for k,v in p.items()}); print("  words of its own",val.most_common(8))
