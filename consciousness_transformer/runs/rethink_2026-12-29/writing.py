# where a word is to be written: how good is the point, by where the word comes from
import sys,gzip,pickle,torch,collections
sys.path[:0]=["src","scripts"]
import train_rethink as T
from train_maker import written
from naomi.rethink import *
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); pack.pop("beside"); c=T.Lessons(pack,"cpu"); net=T.load(sys.argv[1]); torch.manual_seed(0)
R=collections.defaultdict(list)
for k in range(3):
    ids=c.some(64); b=T.heard(c.train,ids); goal={k:v[ids.numpy()] for k,v in c.goals.items()}; g=begin(b,c.space)
    for r in range(30):
        if g.ended.all(): break
        with torch.no_grad(): ch=net.look(g,c.space)
        good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(ch.b,ch.i)); w=torch.nonzero(known&good[:,WRITE])[:,0]
        if len(w):
            l=written(ch.made[w],c.point(point[w]),c.space,c.said); near=c.space.near(ch.made[w])[0]; cl=T.called(g,c,b.row)
            for j,q in enumerate(w.tolist()):
                a=int(g.at[ch.b[q],ch.i[q]]); same=int(cl[ch.b[q],a])==int(point[q]); R["copy of what it sees" if same else "its own word"].append((float(l[j]),float(near[j]==point[q]),float(ch.deed[q,WRITE].exp()),int(point[q]),int(near[j])))
        dd,tt=T.taught_deed(good,look,news,0.0); g=act(g,ch.b,ch.i,dd,tt,c.point(point),ready,ch.note)
for k,v in R.items():
    n=len(v); print(k,n,"loss",round(sum(x[0] for x in v)/n,2),"right word",round(sum(x[1] for x in v)/n,2),"wants to write",round(sum(x[2] for x in v)/n,2)); print("   wrong:",collections.Counter((x[3],x[4]) for x in v if not x[1]).most_common(6))
