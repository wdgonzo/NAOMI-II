# those that do not end: what do they do in rounds 20 to 30, against what is right?
import sys,gzip,pickle,torch,collections
sys.path[:0]=["src","scripts"]
import train_rethink as T
from naomi.rethink import *
N=["NOTHING","LOOK","WRITE","NAME","TAKE","ADD","APART","DROP","OPEN","KEEP","CORRECT"]
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu"); P=T.Lessons(be,"cpu",A.space.near); net=T.load(sys.argv[1])
for nm,c in (("talks",A),("puzzles",P)):
  torch.manual_seed(0); C=collections.Counter(); per=collections.Counter(); n=0; short=[]
  for q in range(3):
    ids=c.some(64); b=T.heard(c.train,ids); goal={k:v[ids.numpy()] for k,v in c.goals.items()}; g=begin(b,c.space); H=[[] for _ in range(64)]; W=[collections.Counter() for _ in range(64)]
    for r in range(30):
        if g.ended.all(): break
        with torch.no_grad(): ch=net.look(g,c.space)
        good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(ch.b,ch.i)); deed,to,e=net.choose(ch); cl=T.called(g,c,b.row)
        for t in range(64):
            if g.ended[t]: continue
            H[t].append(tuple(sorted((int(g.up[t,i]),int(g.rel[t,i]),int(cl[t,i]),int(g.at[t,i])) for i in torch.nonzero(g.piece[t])[:,0].tolist())))
            if r>=20:
                for k in torch.nonzero(ch.b==t)[:,0].tolist():
                    if good[k,NOTHING] and deed[k]==0: continue
                    W[t][("/".join(N[x] for x in torch.nonzero(good[k])[:,0].tolist())+("" if known[k] else " (not taught)"),N[int(deed[k])]+(" elsewhere" if deed[k]==LOOK and int(to[k])!=int(look[k]) and good[k,LOOK] else ""))]+=1
        g=act(g,ch.b,ch.i,deed,to,ch.made,e,ch.note)
    for t in range(64):
        if not g.ended[t]:
            n+=1; h=H[t]; p=next((p for p in range(1,9) if h[-1]==h[-1-p]),0); per[p]+=1; C[W[t].most_common(1)[0][0] if W[t] else "all still"]+=1
  print(nm,"not ended",n,"comes back to the same state after so many rounds (0: not within 8):",dict(per))
  for k,v in C.most_common(12): print("  ",v,"mostly: right",k[0],"| does",k[1]) if isinstance(k,tuple) else print("  ",v,k)
