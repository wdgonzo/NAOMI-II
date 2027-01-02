import torch, numpy as np, random
import talk as K
t=K.Talk(remembers=False); b=t.near.big.float(); S=t.senses; ix={s:i for i,s in enumerate(S)}
n=b/b.norm(dim=1,keepdim=True).clamp(min=1e-9); adj=torch.tensor([s.split(".")[-2] in "as" for s in S])
z=np.load("runs/facts/wordnet.npz",allow_pickle=True); L=z["links"]; FS=[str(s) for s in z["senses"]]
P=[(ix[FS[a]],ix[FS[c]]) for a,k,c in L.tolist() if k==3 and FS[a] in ix and FS[c] in ix and ".a." in FS[a] and ".a." in FS[c]]
def mirror(x,d): return x-2*(x@d)*d
def near(x,k=4,skip=()):
    c=(n@(x/x.norm())); c[~adj]=-1
    for i in skip: c[i]=-1
    return [(S[i],round(float(c[i]),2)) for i in c.topk(k).indices.tolist()]
def dirn(a,c): d=n[a]-n[c]; return d/d.norm()
# 1 by the pair itself
e=[float((mirror(n[a],dirn(a,c))-n[c]).norm()) for a,c in P]; r=[float((mirror(mirror(n[a],dirn(a,c)),dirn(a,c))-n[a]).norm()) for a,c in P]
print("MIR pairs",len(P),"lands off the opposite by",max(e),"and there and back off by",max(r))
# 2 the same mirror for the neighbours on that scale: does it throw a word near the one end to near the other?
for a,c,xs in (("tall.a.01","short.a.03",["gangling.s.01","stately.s.02","tallish.s.01"]),("large.a.01","small.a.01",["huge.s.01","humongous.s.01","bulky.s.01"]),("hot.a.01","cold.a.01",["scorching.s.01","warm.a.01","boiling.s.01"]),("happy.a.01","unhappy.a.01",["blissful.s.01","glad.a.01"])):
    for x in xs:
        if x in ix: y=mirror(n[ix[x]],dirn(ix[a],ix[c])); print("MIR",a,"|",x,"->",near(y,4,[ix[x]]),"toward",c,"before %.2f after %.2f"%(float(n[ix[x]]@n[ix[c]]),float(y/y.norm()@n[ix[c]])))
# 3 what hangs satellites: share whose mirrored point is nearer the far end than the near
sat={}
for a,k,c in L.tolist():
    if k==8 and FS[a] in ix and FS[c] in ix: sat.setdefault(ix[FS[c]],[]).append(ix[FS[a]]); sat.setdefault(ix[FS[a]],[]).append(ix[FS[c]])
g=tot=g0=0
for a,c in P:
    d=dirn(a,c)
    for s in sat.get(a,[])[:20]:
        y=mirror(n[s],d); tot+=1; g+=float(y@n[c])>float(y@n[a]); g0+=float(n[s]@n[c])>float(n[s]@n[a])
print("MIR words that stand by one end: nearer the other end before %.2f, after the mirror %.2f of %d"%(g0/tot,g/tot,tot))
