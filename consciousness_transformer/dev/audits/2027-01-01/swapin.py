import numpy as np, sys
from scipy import sparse
import talk as K
from naomi.words_near import EVEN
from nltk.corpus import wordnet as wn
p=K.places(); z=dict(np.load(p)); names=[str(s) for s in z["meanings"]]; at={s:i for i,s in enumerate(names)}
E=float(np.asarray(EVEN)); v=z["place"].astype(np.float32); B=np.sign(v)*np.abs(v)**.5/E
L=np.linalg.norm(B,axis=1,keepdims=True); U=B/np.maximum(L,1e-9)
r,c,w=[],[],[]
def phys(s): return any(h.name()=="physical_entity.n.01" for q in s.hypernym_paths() for h in q) if s.pos()=="n" else False
for s in wn.all_synsets():
    i=at.get(s.name()); 
    if i is None: continue
    for l in s.lemmas():
        for m in l.derivationally_related_forms()+l.pertainyms():
            j=at.get(m.synset().name())
            if j is not None and not phys(s) and not phys(m.synset()): r+=[i,j];c+=[j,i];w+=[1,1]
    if s.pos() in "as":      # one spelling, adjective and abstract noun of one kind: color
        for l in s.lemmas()[:1]:
            for m in s.attributes(): 
                j=at.get(m.name()); 
                if j is not None: r+=[i,j];c+=[j,i];w+=[.5,.5]
W=sparse.csr_matrix((w,(r,c)),(len(names),)*2); d=np.asarray(W.sum(1)).ravel(); W=sparse.diags(1/np.maximum(d,1))@W
Y=U+W@U; Y/=np.maximum(np.linalg.norm(Y,axis=1,keepdims=True),1e-9)
for tag,len_ in (("same",L),("one",np.where(L>0,1.0,0))):
    q=Y*len_*E; z2=dict(z); z2["place"]=(np.sign(q)*q**2).astype(z["place"].dtype); np.savez(f"/tmp/place_{tag}.npz",**z2)
print("IN links",len(r)//2,"blue",float(Y[at["blue.s.01"]]@Y[at["blue.n.01"]]))
