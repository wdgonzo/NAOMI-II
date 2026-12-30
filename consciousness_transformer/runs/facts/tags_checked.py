import torch,pickle,gzip,collections
import train_clause as X; from clauses import CODES; from naomi.clause import *
C=X.ready(pickle.load(gzip.open("/tmp/ready2.gz","rb")),"cpu"); near=C[0].c.space.near; S=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb"))["plain"]["words"]["senses"]; idx=[S.index(x) for x in X.SAYS]; print(idx); W=near.big[idx].float(); mix=torch.randperm(CODES)
for T in (C[0],C[2]):
    for n,(D,talks) in T.tests.items():
        c=collections.Counter()
        for lo in range(0,len(talks),500):
            ids=torch.arange(lo,min(lo+500,len(talks))); t=X.tags(D,D.folded(2,ids,mix)[0][:,0,:SLOTS],W)
            for i,k in zip(ids.tolist(),t.tolist()):
                w=talks[i][4].split() if len(talks[i])>4 else ["?"]; key=w[0].strip(",.") if w[0].strip(",.") in("Yes","No","I") else "else"; c[key,("SO","NOT_SO","UNKNOWN","OTHER")[k]]+=int(D.fine[i])
        print(n,dict(c))
for n,T in zip(("old","wide","puzzles"),C):
    ids=T.some(3000); print(n,torch.bincount(X.tags(T.train,T.train.folded(2,ids,mix)[0][:,0,:SLOTS],W),minlength=4).tolist())
