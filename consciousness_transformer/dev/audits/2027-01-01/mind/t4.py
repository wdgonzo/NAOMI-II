import torch
from t1 import t,ask
import talk as T
t.new()
for l in ("Is Bob sad?","Bob is sad.","I love cats.","He loves cats."):
    print(T.shown(t.hear(l)[0].root))
D=t.laid_out(t.trees+t.hear("Who loves cats?")[:1])[0]
x,n,_=D.folded(1,torch.zeros(1,dtype=torch.long),torch.arange(64),True)
for k in range(x.shape[1]):
    if n[0,k,1]>0 and int(n[0,k,2])!=2: print('sentence',int(n[0,k,0]),'source',int(n[0,k,2]),'slot norms own/hangs',[(i,round(float(x[0,k,i,0].norm()),2),round(float(x[0,k,i,1].norm()),2)) for i in range(15) if float(x[0,k,i,0].norm())>0])
