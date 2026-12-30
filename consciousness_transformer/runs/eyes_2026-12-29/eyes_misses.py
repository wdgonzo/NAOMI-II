import sys,gzip,pickle,torch,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_eyes as E, repair
from naomi.thinker import ASKED
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=E.Statements(pack,"cpu",None,600); P=E.Statements(be,"cpu",A.space.near,600); net=E.load(sys.argv[1])
shown=0
for c,k in ((A,"new words"),(A,"new wording"),(P,"1 to 3 steps"),(P,"4 to 6 steps")):
    d,talks=c.tests[k]; n=min(len(talks),600); raw={a:v[:n].numpy() for a,v in d.items()}; goals=c.goals_of(raw,None); g0=repair.goals(raw,c.word.numpy()); W=collections.Counter(); tot=0; conf=[]; two=collections.Counter(); ex=[]
    for lo in range(0,n,100):
        ids=torch.arange(lo,min(lo+100,n)); g=E.begin(E.heard(d,ids),c.space,1); G=g.up.shape[1]; need,al=E.fitted(goals["need"][ids],G,False),E.fitted(goals["alike"][ids],G,-1); s=net.scene(g,c.space.kinds)
        with torch.no_grad(): found,story=net.go(s); lp0=net(s,torch.zeros_like(found))
        # can links lead to all that is needed, going only by what is needed
        lit=torch.zeros_like(found)
        for _ in range(8): lit|=E.right(need,al,lit,net.can(s,lit))[0][:,:-1]
        for t in range(len(ids)):
            if not g0["fine"][lo+t]: continue
            tot+=1; f={int(al[t,x]) for x in torch.nonzero(found[t])[:,0].tolist()}; nd=set(torch.nonzero(need[t])[:,0].tolist()); r={int(al[t,x]) for x in torch.nonzero(lit[t])[:,0].tolist()}
            if f==nd: continue
            w="no link leads there" if nd-r else "stopped too early" if f<nd else "one too many" if f>nd else "another one"
            W[w]+=1; two[len(nd)]+=1; ex.append((lo+t,w,nd,f))
    print("==",k,"wrong",sum(W.values()),"of",tot,{a:round(b/tot,3) for a,b in W.most_common()},"needed in those",dict(two))
    if c is A:
        for t,w,nd,f in ex[:7]: print("  ",talks[t][0],"|",w,"| needed",[i for i in sorted(nd)],"found",sorted(f),"|",str(talks[t][1:])[:420])
    # do the wrong pairs come in twos
