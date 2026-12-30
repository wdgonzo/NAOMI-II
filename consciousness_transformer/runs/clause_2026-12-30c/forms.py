import torch,pickle,gzip,collections,re
import train_clause as X
C=X.ready(pickle.load(gzip.open("/tmp/ready3.gz","rb")),"cpu"); A=C[0]; near=A.c.space.near; Fm=near.forms; F=len(Fm); V=len(near.big)
from naomi.types import *
try:
    from naomi.memory import *; import json
    ax=json.load(open("data/usvs/usvs_meta.json")).get("axes") 
    print([ (i,[(str(ax[j]) if ax else j,round(float(v),2)) for j,v in enumerate(Fm[i].tolist()) if abs(v)>.01]) for i in (7,8,9,10)])
except Exception as e: print(e,[ (i,[(j,round(float(v),2)) for j,v in enumerate(Fm[i].tolist()) if abs(v)>.01]) for i in (7,8,9,10)])
for name,(D,talks) in list(A.tests.items())[:2]:
    c=collections.Counter(); ex=collections.defaultdict(list)
    for x in D.rows[2].tolist():
        if x[2]==0 and 0<=x[8]<V*F and x[8]%F in(7,8,9,10):
            f=x[8]%F; c[f]+=1
            if len(ex[f])<4: ex[f].append((talks[x[0]][3],talks[x[0]][4]))
    print(name,"main verbs of right replies by form",dict(c)); [print("  ",f,v) for f,v in ex.items()]
    # the forms in which it hears verbs, by how they are worded
    h=collections.defaultdict(collections.Counter)
    for p in (0,1):
        for x in D.rows[p].tolist():
            if x[2]!=0 or x[5]>=0: continue
            v=A.c.lies[x[4]]; b=v[:A.c.space.basic].float(); m=v[A.c.space.basic:]
            if float((m**2).sum())<.1: continue
            f=int(((Fm-b)**2).sum(1).argmin()); txt=(talks[x[0]][3] if p==0 else talks[x[0]][2]).lower(); k="has/have" if re.search(r"\b(has|have)\b",txt) else "did" if re.search(r"\bdid\b",txt) else "plain"; h[("question","told")[p],k][f]+=1
    print({k:dict(v.most_common(5)) for k,v in h.items()})
