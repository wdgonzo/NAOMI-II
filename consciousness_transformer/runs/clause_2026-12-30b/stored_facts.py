# how the net does on talks that need a stored statement, against those that do not (the run of last night)
import torch,pickle,gzip,collections,numpy as np
import train_clause as X
from naomi.thinker import STORED
C=X.ready(pickle.load(gzip.open("/tmp/ready.gz","rb")),"cpu"); A=C[0]; net=X.load("runs/clause_2026-12-30/clause_best.pt")
for name in ("new words","new wording"):
    D,talks=A.tests[name]; r1=D.rows[1]; st=r1[r1[:,8]==STORED]; has=torch.zeros(len(talks),dtype=bool); has[st[:,0]]=True; need=torch.zeros(len(talks),dtype=bool); need[st[st[:,7]==1][:,0]]=True
    n=300; _s,r=X.score(net,D,talks,n); r=torch.tensor(r); k=need[:len(r)]
    print(name,"a stored statement lies there in",round(float(has.float().mean()),2),"is needed in",round(float(need.float().mean()),2),"| right if needed",round(float(r[k].float().mean()),2),int(k.sum()),"| if not",round(float(r[~k].float().mean()),2),int((~k).sum()),collections.Counter(talks[i][0] for i in need.nonzero()[:,0].tolist()),flush=True)
