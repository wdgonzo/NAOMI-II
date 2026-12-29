# on how many statements does a reply rest, apart from the question; and how many of their words does it use
import sys,gzip,pickle,torch,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu",None,6000); P=T.Lessons(be,"cpu",A.space.near,6000)
for nm,c in (("talks",A),("puzzles",P)):
    G=c.goals; tr=c.train; up=tr["up"].numpy(); src=tr["source"].numpy(); turn=tr["turn"].numpy(); S=collections.Counter(); told=[]; W=collections.Counter(); n=0; by=collections.defaultdict(collections.Counter); kinds=c.pack["train kinds"]
    for t in np.nonzero(G["fine"])[0]:
        def top(x):
            while up[t,x]>=0: x=up[t,x]
            return int(x)
        st=set(); n+=1
        for y in np.nonzero(G["say"][t]>=0)[0]:
            L=G["long"][t,y]; e=int(G["way"][t,y,L-1]) if L else -1
            w="made up" if G["free"][t,y] else "from the question" if e>=0 and src[t,e]==T.ASKED else "from a statement"; W[w]+=1
            if e>=0 and src[t,e]!=T.ASKED: st.add(top(e))
        S[min(len(st),4)]+=1; by[c.kinds[kinds[t]] if nm=="talks" and kinds[t]<len(c.kinds) else int(kinds[t])][min(len(st),4)]+=1
        told.append(len({int(x) for x in np.nonzero((turn[t]>=0)&(up[t]<0)&(src[t]!=T.ASKED))[0]}))
    print(nm,"replies resting on so many statements",{k:round(v/n,2) for k,v in sorted(S.items())},"statements to choose from",round(float(np.mean(told)),1)); print("   words of the reply",{k:round(v/sum(W.values()),2) for k,v in W.items()})
    print("   by kind",{k:{a:round(b/sum(v.values()),2) for a,b in sorted(v.items())} for k,v in by.items()})
