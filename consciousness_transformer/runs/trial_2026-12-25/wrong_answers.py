import sys,warnings,pickle,os; warnings.filterwarnings("ignore"); sys.path[:0]=['src','scripts']
from collections import Counter,defaultdict
from naomi.reader import _sense_space
from naomi.mind import *
import train_mind as T, puzzles as P, inspect
u=_sense_space(); test,_e,_p,_t,pts=pickle.load(open(os.environ.get("D","/tmp/tr/trial.pkl"),"rb")); del _p,_e,_t; pts.usvs=u
name=sys.argv[1]; m,meta=Mind.load(f"/tmp/trout/{name}.pt",u); m.eval(); a=meta["args"]; its=test["new words"]+test["usual"]
said,bel=defaultdict(Counter),defaultdict(Counter); shown=[]; amb=Counter()
for lo in range(0,len(its),16):
    part=its[lo:lo+16]; b=Batch([g for _p,g in part],pts); out=m(b,a["steps"],4)
    A=m.answers(out)[0].tolist(); B=m.answers(out,believed=True)[0].tolist(); r=T.right(m,out,b)[0].tolist()
    for (p,g),x,y,z in zip(part,A,B,r):
        kind=(p.kind, ("time" if p.question.frame.startswith(("Did","Who")) else "more") if p.kind=="order" else "", P.SHOWN[p.how])
        f=lambda q: P.SHOWN[q]
        said[kind][f(x)]+=1; bel[kind][f(y)]+=1
        if z<.5 and len(shown)<14: shown.append((kind,p.story,p.question,f(x),f(y)))
for k in sorted(said): print(k,"SAYS",dict(said[k]),"| BELIEVES",dict(bel[k]))
for k,s,q,x,y in shown: print("\n",k,"says",x,"believes",y,"\n  ",*[t.text() if callable(getattr(t,"text",None)) else getattr(t,"text",str(t)[:120]) for t in s],"\n  Q",q.text() if callable(getattr(q,"text",None)) else getattr(q,"text",str(q)[:150]))
