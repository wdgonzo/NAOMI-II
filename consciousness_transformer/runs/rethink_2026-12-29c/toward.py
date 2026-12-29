# a look that is not the one taught: is it wrong, or another way there? and what is before the eyes of a piece that misses
import sys,gzip,pickle,torch,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T, repair
from naomi.rethink import *
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu",None,300); P=T.Lessons(be,"cpu",A.space.near,300); net=T.load(sys.argv[1]); torch.manual_seed(0)
def dist(far,z):
    G=len(far); d=np.full(G,10**6); d[z]=0; done=np.zeros(G,bool)
    while True:
        o=np.where(done,10**7,d); y=int(o.argmin())
        if o[y]>=10**6: return d
        done[y]=True; w=np.where(far[:,y]>0,far[:,y]+d[y],10**6); d=np.minimum(d,w)
for nm,c,k_ in (("talks","","new words"),("puzzles","","1 to 3 steps")):
    c=A if nm=="talks" else P; d,talks=c.tests[k_]; d={k:v[:168] for k,v in d.items()}; G=c.goals_of({k:v.numpy() for k,v in d.items()},d); M=collections.Counter(); H=collections.defaultdict(lambda:[0,0]); N=collections.defaultdict(lambda:[0,0]); L=collections.defaultdict(lambda:[0,0])
    for lo in range(0,168,56):
        ids=torch.arange(lo,lo+56); b=T.heard(d,ids); goal={k:v[ids.numpy()] for k,v in G.items()}; g=begin(b,c.space)
        for r in range(60):
            if g.ended.all(): break
            with torch.no_grad(): ch=net.look(g,c.space)
            good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(ch.b,ch.i)); far=linked(g).numpy(); cl=T.called(g,c,b.row)
            for k in torch.nonzero(known&good[:,LOOK])[:,0].tolist():
                t,i,z=int(ch.b[k]),int(ch.i[k]),int(look[k]); a=int(g.at[t,i]); p=int(ch.look[k].argmax()); ok=p==z
                H["blank" if g.how[t,i]==BLANK else "says something wrong"][0]+=1; H["blank" if g.how[t,i]==BLANK else "says something wrong"][1]+=ok
                sib=int(((g.up[t]==g.up[t,i])&(g.rel[t]==g.rel[t,i])&(g.layer[t]==DRAFT)&(g.how[t]==BLANK)).sum()); N[f"{min(sib,3)} blanks alike"][0]+=1; N[f"{min(sib,3)} blanks alike"][1]+=ok
                ways=[set(w[:n].tolist()) for w,n,s in zip(goal["way"][t],goal["long"][t],goal["say"][t]) if s>=0]; ends={int(w[n-1]) for w,n,s in zip(goal["way"][t],goal["long"][t],goal["say"][t]) if s>=0 and n}
                nn=max([len(w) for w in ways]); 
                if not ok:
                    dz=dist(far[t],z)
                    M["another place of the same word" if cl[t,p]==cl[t,z] else "a place some piece of the reply needs" if p in ends else "on the way of some piece of the reply" if any(p in w for w in ways) else "nothing to do with the reply"]+=1
            dd,tt=T.taught_deed(good,look,news,0.0); g=act(g,ch.b,ch.i,dd,tt,c.point(point),ready,ch.note)
    f=lambda D:{k:f"{v[1]/v[0]:.2f} of {v[0]}" for k,v in sorted(D.items(),key=lambda x:-x[1][0])}
    lens=[int(n) for n,s in zip(G["long"].flatten(),G["say"].flatten()) if s>=0]; print(nm,f(H),f(N)); print("   instead it went to:",{k:round(v/sum(M.values()),2) for k,v in M.most_common()}); print("   steps to a piece of the reply: mean",round(np.mean(lens),1),"most",max(lens))
