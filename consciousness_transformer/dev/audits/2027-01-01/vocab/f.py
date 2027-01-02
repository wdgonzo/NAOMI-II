from rep import *
from nsm_ct.ground.usvs import _load_base
Nr=m['near'].astype(np.float32)
def share2(full=False,lam=1.):
  """physical things give, but take nothing"""
  W=(graph(der if full else derT,1,1)+graph(per if full else perT,1,1)+graph(att if full else attT,.5,1)).tocsr()
  W=sparse.diags((~phys).astype(float))@W; s=np.asarray(W.sum(1)).ravel(); W=sparse.diags(1/np.maximum(s,1))@W
  # a thing gives a quarter
  U=unit(Nr); return unit(U+lam*(W@sparse.diags(np.where(phys,.25,1.))@U)).astype(np.float32)
Y=share2(); ev('near + share, things only give (links held out)',Y); F=share2(True); 
W=(graph(der,1,1)+graph(per,1,1)).tocsr()
for s in ('bank.n.01','light.a.01','light.n.02'): print(s,'relatives',[M[j] for j in W[at[s]].indices])
ban=None
nn(F,W12+['light.a.01','bank.n.01','bat.n.05'])
ev('final, all links + push .5',push(F,.5,ant))
# by distance, all one length
for nm,Z in (('current at one length',unit(B)),('repaired at one length',Y)):
  E=Q['adj-noun']; s=Z[E[:,0]]@Z[I].T; me=(Z[E[:,0]]*Z[E[:,1]]).sum(1); top=np.argpartition(-s,11,1)[:,:11]; print(nm,'median rank',np.median((s>me[:,None]+1e-6).sum(1)),'nearest 10 adj/adv share',np.isin(pos[I][top],['a','r']).mean().round(2))
u=_load_base('/home/claude/naomi-ii/consciousness_transformer/data/usvs'.__class__ and __import__('pathlib').Path('/home/claude/naomi-ii/consciousness_transformer/data/usvs'))
X=sparse.csr_matrix((u.sense_axis_val,u.sense_axis_idx,u.sense_indptr),(len(u.sense_ids),len(u.axes))); ua={s:i for i,s in enumerate(u.sense_ids)}; mp=np.array([ua.get(s,-1) for s in M]); print('older usvs',X.shape,X.nnz/X.shape[0],(mp<0).sum())
X=sparse.diags(1/np.maximum(np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()),1e-9))@X
for k in ('adj-noun','verb-noun','opp adj','opp noun','similar adj','SimLex synonyms (>=8)'):
  f=lambda E:float(X[mp[E[:,0]]].multiply(X[mp[E[:,1]]]).sum(1).mean()); print('  older space',k,round(f(T[k]),2),'random',round(f(Rn[k]),2))
