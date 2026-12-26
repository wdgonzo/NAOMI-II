
# the past is "before now", not just "before": the same data, with that said on every helper and every past form
import sys,pickle; sys.path[:0]=['src','scripts']
import numpy as np
from naomi.reader import _sense_space
u=_sense_space(); B,N=u._axis_index["BEFORE"],u._axis_index["NOW"]
d=list(pickle.load(open("/content/trial.pkl","rb"))); p=d[4]; n=m=0
def put(i,v):
    x=dict(zip(p.idx[i].tolist(),p.val[i].tolist())); x[N]=x.get(N,0.0)+v; a=sorted(x)
    p.idx[i],p.val[i]=np.array(a,dtype=np.int64),np.array([x[k] for k in a],dtype=np.float32)
for k,i in list(p.at.items()):
    if isinstance(k,str) and k.startswith("fn.en.") and k.split(".")[2] in ("did","was","were","had"): put(i,1.0); n+=1; print(k)
    elif isinstance(k,tuple) and isinstance(k[0],int) and dict(k[1]).get("BEFORE",0)>0: put(i,dict(k[1])["BEFORE"]); n+=1
for k,i in p.at.items():
    if isinstance(k,tuple) and isinstance(k[0],tuple):
        x={}
        for r,s in zip(*k):
            for a,v in zip(p.idx[r],p.val[r]): x[int(a)]=x.get(int(a),0.0)+s*float(v)
        a=sorted(x); p.idx[i],p.val[i]=np.array(a,dtype=np.int64),np.array([x[j] for j in a],dtype=np.float32); m+=1
pickle.dump(tuple(d),open("/content/trial_now.pkl","wb"),protocol=5); print("changed",n,"mixed again",m)
