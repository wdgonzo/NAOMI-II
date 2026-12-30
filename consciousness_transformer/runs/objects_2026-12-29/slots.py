# in talks, led: what is it that it does not know? by what the piece is there for, and by where that comes from; and is what it should do settled at all by what stands in the draft
import sys,gzip,pickle,torch,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T, repair
from naomi.rethink import *
from naomi.mind import RELATIONS
from naomi.thinker import ASKED
N=["NOTHING","LOOK","WRITE","NAME","TAKE","ADD","APART","DROP","OPEN","KEEP","CORRECT"]
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); pack.pop("beside"); c=T.Lessons(pack,"cpu",None,1500); net=T.load(sys.argv[1]); torch.manual_seed(0)
D=collections.defaultdict(lambda:[0,0]); E=collections.defaultdict(lambda:[0,0]); F=collections.defaultdict(lambda:[0,0]); K=collections.defaultdict(lambda:[0,0]); S=collections.defaultdict(lambda:[0,0]); miss=collections.Counter()
for q in range(4):
    ids=c.some(64); b=T.before(T.heard(c.train,ids),c.goals["lit"][ids]); goal={k:v[ids.numpy()] for k,v in c.goals.items() if k!="lit"}; g=begin(b,c.space)
    for r in range(30):
        if g.ended.all(): break
        with torch.no_grad(): ch=net.look(g,c.space)
        good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(ch.b,ch.i)); deed,to,end=net.choose(ch); cl=T.called(g,c,b.row)
        dd,tt=T.taught_deed(good,look,news,0.0)
        for k in range(len(ch.b)):
            if not known[k] or good[k,NOTHING]: continue
            t,i=int(ch.b[k]),int(ch.i[k]); what=N[int(dd[k])]; ok=bool(good[k,deed[k]]) and not(deed[k]==LOOK and to[k]!=look[k]) and not(deed[k]==ADD and not news[k,to[k]])
            say=goal["say"][t]; src="?"
            K[c.kinds[c.pack["train kinds"][ids[t]]]][0]+=1; K[c.kinds[c.pack["train kinds"][ids[t]]]][1]+=ok
            D[what][0]+=1; D[what][1]+=ok
            rel=RELATIONS[int(g.rel[t,i])-1] if g.rel[t,i] else "-"
            if what=="LOOK":
                a=int(g.at[t,i]); z=int(look[k]); where=("question" if g.layer[t,a]==ASKED else "statement" if a<b.row.shape[1] else "draft")+">"+("question" if g.layer[t,z]==ASKED else "statement"); E[where][0]+=1; E[where][1]+=ok
                p=int(ch.look[k].argmax()); F[rel][0]+=1; F[rel][1]+=p==z
                # which node of the right statement: is another equal choice there?
                if p!=z: miss[(where,"went to "+("question" if g.layer[t,p]==ASKED else "statement" if p<b.row.shape[1] else "draft"),"same word" if cl[t,p]==cl[t,z] else "")]+=1
        g=act(g,ch.b,ch.i,dd,tt,c.point(point),ready,ch.note)
f=lambda D:{k:f"{v[1]/v[0]:.2f} of {v[0]}" for k,v in sorted(D.items(),key=lambda x:-x[1][0])}
print("by deed",f(D)); print("looks, from>to",f(E)); print("looks, by what the piece is",f(F)); print("by kind",f(K)); print("missed looks",miss.most_common(10))
