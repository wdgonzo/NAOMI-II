# in talks new to it, led by what is right: which looks go wrong
import sys,gzip,pickle,torch,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T, repair
from naomi.rethink import *
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); pack.pop("beside"); full=pack; A=T.Lessons(pack,"cpu",None,300); net=T.load(sys.argv[1]); torch.manual_seed(0)
d,talks=A.tests["new words"]; d={k:v[:280] for k,v in d.items()}; raw={k:np.asarray(v) for k,v in ((k,v.numpy()) for k,v in d.items())}
plain=repair.goals(raw,A.word.numpy()); G=A.goals_of(raw,d)
C=collections.defaultdict(lambda:[0,0]); K=collections.defaultdict(lambda:[0,0]); F=collections.defaultdict(lambda:[0,0]); R=collections.Counter(); rank=collections.Counter(); early=[0,0]; W=[0,0]; Q=collections.defaultdict(lambda:[0,0])
for lo in range(0,280,56):
    ids=torch.arange(lo,min(lo+56,280)); b=T.heard(d,ids); goal={k:v[ids.numpy()] for k,v in G.items()}; g=begin(b,A.space)
    for r in range(60):
        if g.ended.all(): break
        with torch.no_grad(): ch=net.look(g,A.space)
        good,look,news,point,known,ready=T.lesson(g,A,goal,b.row,(ch.b,ch.i)); far=linked(g); same=(g.who[:,:,None]==g.who[:,None])&(g.who>=0)[:,:,None]; cl=T.called(g,A,b.row)
        for k in torch.nonzero(known&good[:,LOOK])[:,0].tolist():
            t,i,z=int(ch.b[k]),int(ch.i[k]),int(look[k]); a=int(g.at[t,i]); p=int(ch.look[k].argmax()); ok=p==z; T_=int(ids[t])
            kind=lambda y:"up" if g.up[t,a]==y else "down" if g.up[t,y]==a else "the same elsewhere" if cl[t,a]==cl[t,y] else "back to the question" if g.layer[t,y]==T.ASKED and g.up[t,y]<0 and far[t,a,y]==6 and int(g.turn[t,a])!=int(g.turn[t,y])-0 and abs(int(g.turn[t,a])-int(g.turn[t,y]))!=1 else "before or after"
            C[kind(z)][0]+=1; C[kind(z)][1]+=ok
            wp=set(plain["way"][T_][plain["say"][T_]>=0].flatten().tolist()); Q["a place that was written down" if z in wp else "filled in between"][0]+=1; Q["a place that was written down" if z in wp else "filled in between"][1]+=ok
            K[talks[T_][0]][0]+=1; K[talks[T_][0]][1]+=ok; n=int((far[t,a]>0).sum()); F["1" if n==1 else "2-3" if n<4 else "4-7" if n<8 else "8 or more"][0]+=1; F["1" if n==1 else "2-3" if n<4 else "4-7" if n<8 else "8 or more"][1]+=ok
            if not ok: R[(kind(z),"went "+kind(p))]+=1; rank[int((ch.look[k]>ch.look[k,z]).sum())+1]+=1
        dd,tt=T.taught_deed(good,look,news,0.0); g=act(g,ch.b,ch.i,dd,tt,A.point(point),ready,ch.note)
s=lambda D:{k:f"{v[1]/v[0]:.2f} of {v[0]}" for k,v in sorted(D.items(),key=lambda x:-x[1][0])}
print("by link",s(C)); print("by origin",s(Q)); print("by ways to go",s(F)); print("by kind of talk",s(K)); print("misses",R.most_common(9)); print("the right one was choice no.",sorted(rank.items())[:6])
