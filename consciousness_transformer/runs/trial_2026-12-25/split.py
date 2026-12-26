import sys,warnings,pickle; warnings.filterwarnings("ignore"); sys.path[:0]=['src','scripts']
import numpy as np
from collections import defaultdict
from naomi.reader import _sense_space
from naomi.mind import *
import train_mind as T, puzzles as P
u=_sense_space(); test,_e,_p,_t,pts=pickle.load(open(__import__("os").environ.get("D","/tmp/tr/trial.pkl"),"rb")); del _p,_e,_t; pts.usvs=u
for name in sys.argv[1:]:
    m,meta=Mind.load(f"/tmp/trout/{name}.pt",u); m.eval(); a=meta["args"]; by=defaultdict(list)
    its=test["new words"]+test["usual"]
    for lo in range(0,len(its),16):
        part=its[lo:lo+16]; b=Batch([g for _p,g in part],pts); r=T.right(m,m(b,a["steps"],4),b)[0].tolist()
        for (p,g),x in zip(part,r):
            k=len(p.story)
            if p.kind=="order":
                t="time" if p.question.frame.startswith(("Did","Who")) else "more"
                same=[s for s in p.story if {w for w in dict(s.fill).values() if isinstance(w,P.Who)}=={w for w in dict(p.question.fill).values() if isinstance(w,P.Who)}]
                by["order",t,"told directly" if same else "to be worked out" if p.how!=P.MAYBE else "cannot be known",P.SHOWN[p.how]].append(x)
            else: by["facts",f"{p.steps} steps",P.SHOWN[p.how]].append(x)
    print("==",name)
    for k,v in sorted(by.items(),key=str): print("  ",*k,len(v),round(float(np.mean(v)),2))
