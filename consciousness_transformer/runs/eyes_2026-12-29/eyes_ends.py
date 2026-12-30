# does what the eyes found hold every statement that a word of the reply is taken from? what only lay on the way to one is counted apart
import sys,gzip,pickle,torch,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_eyes as E, repair
from naomi.thinker import ASKED
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=E.Statements(pack,"cpu",None,600); P=E.Statements(be,"cpu",A.space.near,600); net=E.load(sys.argv[1])
for c,k in ((A,"new words"),(A,"new wording"),(P,"1 to 3 steps"),(P,"4 to 6 steps")):
    d,talks=c.tests[k]; n=min(len(talks),600); raw={a:v[:n].numpy() for a,v in d.items()}; goals=c.goals_of(raw,None); g0=repair.goals(raw,c.word.numpy())
    g1=dict(g0,way=np.where(np.arange(g0["way"].shape[2])[None,None]==0,np.take_along_axis(g0["way"],np.maximum(g0["long"].astype(int)-1,0)[...,None],2),-1).astype(g0["way"].dtype),long=np.minimum(g0["long"],1)); ends=repair.needed(raw,c.word.numpy(),g1)[1]
    C=collections.Counter(); tot=0
    for lo in range(0,n,100):
        ids=torch.arange(lo,min(lo+100,n)); g=E.begin(E.heard(d,ids),c.space,1); G=g.up.shape[1]; need,al=E.fitted(goals["need"][ids],G,False),E.fitted(goals["alike"][ids],G,-1); found,_=net.go(net.scene(g,c.space.kinds))
        for t in range(len(ids)):
            if not g0["fine"][lo+t]: continue
            tot+=1; f={int(al[t,x]) for x in torch.nonzero(found[t])[:,0].tolist()}; nd=set(torch.nonzero(need[t])[:,0].tolist()); e=set(np.nonzero(ends[lo+t])[0].tolist())
            C["exactly the key"]+=f==nd; C["holds every statement a word comes from"]+=e<=f; C["just these, or these and what lay on the way"]+=e<=f<=nd; C["a word's statement is missing"]+=not e<=f; C["key asks for more than words come from"]+=nd!=e
    print(k,tot,{a:round(b/tot,3) for a,b in C.items()})
