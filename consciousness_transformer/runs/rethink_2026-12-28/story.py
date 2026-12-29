import sys,gzip,pickle,torch,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T, repair
from naomi.rethink import *
N=["-","LOOK","WRITE","NAME","TAKE","ADD","APART","DROP","OPEN","KEEP","CORRECT"]
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); pack.pop("beside")
c=T.Lessons(pack,"cpu"); net=T.load(sys.argv[1]); torch.manual_seed(int(sys.argv[2]))
lem=pack.get("lemmas") or pack["plain"].get("lemmas") or pack["plain"].get("words")
def w(k): 
    k=int(k)
    if k<0: return "?" if k==repair.HOLE else "."
    if k>=T.NOBODY: return f"#{k-T.NOBODY}"
    try: return str(lem[k])
    except Exception: return str(k)
ids=c.some(4); b=T.heard(c.train,ids); goal={k:v[ids.numpy()] for k,v in c.goals.items()}; g=begin(b,c.space)
S=[[] for _ in range(4)]
for r in range(14):
    if g.ended.all(): break
    with torch.no_grad(): ch=net.look(g,c.space)
    good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(ch.b,ch.i)); deed,to,end=net.choose(ch); cl=T.called(g,c,b.row); near=c.space.near(ch.made)[0]
    for t in range(4):
        if g.ended[t]: continue
        s=[]
        for k in torch.nonzero(ch.b==t)[:,0].tolist():
            i=int(ch.i[k]); d=int(deed[k]); a=int(g.at[t,i]); up=int(g.up[t,i])
            x=N[d]+(":"+w(cl[t,to[k]])+f"@{int(to[k])}" if d==LOOK else ":"+RELATIONS[int(to[k])-1] if d==ADD else ":"+w(near[k]) if d==WRITE else "")
            v="/".join(N[q]+(":"+w(cl[t,look[k]])+f"@{int(look[k])}" if q==LOOK else ":"+w(point[k]) if q==WRITE else "") for q in torch.nonzero(good[k])[:,0].tolist()) or "-"
            s.append(f"    {i}<{up} {w(cl[t,i]) if g.how[t,i]==FULL else '?'} sees {w(cl[t,a]) if a>=0 else '.'}@{a}: {x}   [right: {v}] p={float(ch.deed[k].max().exp()):.2f}")
        S[t].append(f"  round {r} end {float(ch.end[t].sigmoid()):.2f} ready {bool(ready[t])}\n"+"\n".join(s))
    g=act(g,ch.b,ch.i,deed,to,ch.made,end)
for t in range(4):
    here=b.turn[t]>=0; cl=T.called(begin(b,c.space),c,b.row)
    print("#### goal",[(w(x),int(u)) for x,u in zip(goal["say"][t],goal["up"][t]) if x!=-1]); print("heard",[(i,w(cl[t,i]),int(b.up[t,i]),int(b.turn[t,i]),int(b.source[t,i])) for i in range(len(here)) if here[i]][-26:])
    print("\n".join(S[t][:7]))
