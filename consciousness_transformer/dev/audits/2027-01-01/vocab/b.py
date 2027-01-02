from common import *
for k in m.files: print(k,m[k].shape,m[k].dtype)
z=np.load('/home/claude/naomi-ii/naomi_words.npz'); print('same place',np.array_equal(z['place'],m['place']))
N=[str(x) for x in m['names']]; print(len(N),N[:60]); print(N[448:]); 
P=m['place'].astype(np.float32); B=np.sign(P)*abs(P)**.5
b=np.load('/tmp/audit_vocab/big.npz'); S=b['senses']; ok=np.array([s in at for s in S]); print('senses',len(S),ok.all())
I=np.array([at[s] for s in S])
for p in 'nvar':
  i=I[pos[I]==p]; X=B[i]; e=(X**2).sum(1); K=(X[:,448:]**2).sum(1)
  mu=X.mean(0); print(p,len(i),'energy',e.mean().round(1),'share kinds',(K/e).mean().round(3),'nonzero quals',(X[:,:448]!=0).sum(1).mean().round(1),'mean-vector share of energy',((mu**2).sum()/e.mean()).round(3))
var=B[I].var(0); print('var share quals/kinds',var[:448].sum()/var.sum()); o=np.argsort(-var); print('top dims',[(N[j],round(float(var[j]),2)) for j in o[:20]])
ev=np.linalg.eigvalsh(np.cov(B[I].T))[::-1]; c=np.cumsum(ev)/ev.sum(); print('components for 50/80/90/95%',[int(np.searchsorted(c,q))+1 for q in (.5,.8,.9,.95)], 'participation ratio',ev.sum()**2/(ev**2).sum())
