import talk as K,numpy as np
t=K.Talk(remembers=False)
p=K.places(); print(p)
z=np.load(p,allow_pickle=True); print({k:(z[k].shape,z[k].dtype) for k in z.files})
np.savez('/tmp/audit_vocab/big.npz',big=t.near.big.numpy(),senses=np.array(t.senses))
for k in z.files:
  if z[k].ndim==1: print(k,z[k][:8])
  if z[k].ndim==0: print(k,z[k])
