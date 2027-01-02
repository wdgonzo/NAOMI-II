import torch,numpy as np,train_clause as C
from collections import defaultdict
net=C.load('runs/clause_2027-01-01f/clause_best.pt'); print(net.config, net.follow.config)
n=sum(p.numel() for p in net.parameters()); print(n)
d=defaultdict(int)
for k,p in net.named_parameters(): d['.'.join(k.split('.')[:2])]+=p.numel()
for k,v in sorted(d.items(),key=lambda x:-x[1])[:24]: print(k,v,round(v/n,3))
w=np.load('runs/clause_2027-01-01f/words.npz')
print({k:w[k].shape for k in w.files})
K=w['small'].shape[1]
for nm,m in [('seen0',net.seen[0]),('seen1',net.seen[1]),('walk.seen',net.walk.seen),('walk.hangs',net.walk.hangs),('follow.seen',net.follow.seen),('start_from',net.start_from),('doubt.eyes',net.doubt.eyes)]:
    W=m.weight.detach(); s=torch.linalg.svdvals(W); p=s**2/(s**2).sum()
    print(nm,tuple(W.shape),'effrank',round(float(torch.exp(-(p*p.clamp(min=1e-12).log()).sum())),1),'basic share of weight energy', round(float((W[:,:K]**2).sum()/(W**2).sum()),3), 'per-dim rms basic/rest', float((W[:,:K]**2).mean().sqrt()), float((W[:,K:]**2).mean().sqrt()))
