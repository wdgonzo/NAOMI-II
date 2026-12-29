# before anything is learned: which statements are needed, can links lead there, what do rules without any learning get
import sys,gzip,pickle,torch,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T, repair
from naomi.rethink import *
from train_maker import heard
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu",None,300); P=T.Lessons(be,"cpu",A.space.near,300)
for c in (A,P):
    for k,(d,talks) in c.tests.items():
        raw={a:v.numpy() for a,v in d.items()}; g0=repair.goals(raw,c.word.numpy()); top,need,alike=repair.needed(raw,c.word.numpy(),g0); fine=g0["fine"]
        C=collections.Counter(); R=collections.Counter(); ok=collections.Counter(); n=0; by=collections.defaultdict(collections.Counter); B=len(top)
        N=top.shape[1]; far=np.zeros((B,N,N),np.int64)
        for lo in range(0,B,64):
            x=linked(begin(heard(d,torch.arange(lo,min(lo+64,B))),c.space,1)).numpy()[:,:N,:N]; w=x.shape[1]-1 if x.shape[1]<=N else N; far[lo:lo+64,:w,:w]=x[:,:w,:w]
        for t in np.nonzero(fine)[0]:
            q=set(np.nonzero((raw["source"][t]==T.ASKED)&(raw["turn"][t]>=0))[0].tolist()); st=[i for i in range(top.shape[1]) if alike[t,i]==i]; nd=set(np.nonzero(need[t])[0].tolist()); n+=1; C[min(len(nd),5)]+=1
            nodes={s:[i for i in range(top.shape[1]) if top[t,i]>=0 and alike[t,top[t,i]]==s] for s in st}
            lit=set(q); left=set(nd); steps=0
            while True:
                r={s for s in left if any(far[t,x,y]>0 for x in lit for y in nodes[s])}
                if not r: break
                steps+=1; s=r.pop(); left-={s}; lit|=set(nodes[s])
            R["reached" if not left else "not reached"]+=1
            if st:
                last=max(st,key=lambda s:max(raw["turn"][t,i] for i in nodes[s])); share=lambda s:sum(any(far[t,x,y]>0 and raw["up"][t,x]!=y and raw["up"][t,y]!=x and not(y==s and x in q and raw["up"][t,x]<0) for x in q) for y in nodes[s])
                most=max(st,key=lambda s:(share(s),s)); ok["newest alone"]+=nd=={last}; ok["most in common alone"]+=nd=={most}; ok["all of them"]+=nd==set(st); by[talks[t][0]]["n"]+=1; by[talks[t][0]]["most"]+=nd=={most}
            ok["none"]+=not nd
        print(k,"talks",n,"of",B,"| needed",{a:round(b/n,2) for a,b in sorted(C.items())},"| links",dict(R),"| rules, exactly right:",{a:round(b/n,2) for a,b in ok.items()}); print("     by kind, most in common:",{a:round(v["most"]/v["n"],2) for a,v in by.items()})
