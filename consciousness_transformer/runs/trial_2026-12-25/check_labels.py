import sys,pickle; sys.path[:0]=['src','scripts']
import puzzles as P
from collections import Counter
test=pickle.load(open("/tmp/tr/trial.pkl","rb"))[0]; c=Counter()
W=lambda s,k: s.get(k).word
F=Counter()
for p,_g in test["new words"]+test["usual"]:
    if p.kind!="order" or "{A}" not in p.question.frame: c[p.kind,"skipped"]+=1; continue
    q=p.question; t=q.frame.startswith("Did"); e=set()
    for s in p.story:
        F[s.frame]+=(" before " in s.frame or " after " in s.frame or "than" in s.frame)
        f=s.frame
        if t and "{A" in f and "{B" in f and "{d" in f and (" before " in f or " after " in f):
            # who comes first in the sentence, and the word between
            x,y=sorted("AB",key=lambda k:f.index("{%s"%k)); e.add((W(s,x),W(s,y)) if " before " in f else (W(s,y),W(s,x)))
        elif not t and " than " in f and s.get("c")==q.get("c"): e.add((W(s,"A"),W(s,"B")))
    x,y=sorted("AB",key=lambda k:q.frame.index("{%s"%k)); a,b=W(q,x),W(q,y)
    if " after " in q.frame: a,b=b,a
    def reach(a,b):
        seen,todo=set(),[a]
        while todo:
            n=todo.pop()
            for i,j in e:
                if i==n and j not in seen: seen.add(j); todo.append(j)
        return b in seen
    so="yes" if reach(a,b) else "no" if reach(b,a) else "maybe"; c["time" if t else "more",P.SHOWN[p.how],"agrees" if so==P.SHOWN[p.how] else "DIFFERS "+so]+=1
for k,v in sorted(c.items()): print(*k,v)

print([k for k,v in F.items() if v])
