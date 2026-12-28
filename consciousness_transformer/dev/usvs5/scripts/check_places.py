import sys,json,numpy as np
from collections import Counter
from pathlib import Path
sys.path[:0]=['scripts','src']
from check_usvs5 import half
from read_glosses3 import wordnet_as_named
z=np.load('data/usvs5/places.npz'); P,Z=z['place'],z['state']; I=json.load(open('data/usvs5/scales.json')); S,sc=I['meanings'],I['scales']; at={s:i for i,s in enumerate(S)}
T=json.load(open('data/usvs3/pairs_v5.json')); by={}
for i,s in enumerate(sc):
    a,b=s['ends']; by[a,b]=i,1; by[b,a]=i,-1
tot=Counter()
for q,d in T['qualities'].items():
    k=by.get(tuple(d['ends'])); ps=[p for p in d['pairs'] if half(q,*p)=='dev']
    if not k: tot['no scale']+=len(ps); print(q,'no scale',len(ps)); continue
    c=Counter()
    for a,b in ps:
        v=(P[at[a],k[0]]-P[at[b],k[0]])*k[1]; c['right' if v>1e-6 else 'wrong' if v<-1e-6 else 'unknown']+=1
    tot+=c; print(q,dict(c))
print('PAIRS',dict(tot))
k=by['large.a.01','small.a.01']; c=Counter()
for g in T['siblings']:
    kk=by.get(tuple(T['qualities'][g['quality']]['ends'])); 
    if not kk: continue
    t=[[at[m] for m in l if m in at and half(g['quality'],m)=='dev'] for l in g['order']]
    for i in range(len(t)):
        for j in range(i+1,len(t)):
            for a in t[i]:
                for b in t[j]: c[g['quality'],'right' if (P[a,kk[0]]-P[b,kk[0]])*kk[1]>0 else 'wrong']+=1
print('ORDER',dict(c))
noun=np.array([i for i,s in enumerate(S) if s.rsplit('.',2)[1]=='n']); err=np.array([s['error'] for s in sc]); 
Q=[(x,y) for q,d in T['qualities'].items() for ps in [[p for p in d['pairs'] if half(q,*p)=='dev']] for x in ps for y in ps if x!=y]
sd=P[noun].std(0)+1e-6
for nm,V in (('places',P/sd),('places x surety',P/sd/err)):
    U=V[noun]; U=U/np.maximum(np.linalg.norm(U,axis=1,keepdims=True),1e-9)
    def ask(v,bar,n=5):
        s=U@(v/max(np.linalg.norm(v),1e-9)); o=np.argpartition(-s,n+4)[:n+5]; o=o[np.argsort(-s[o])]; return [S[noun[i]] for i in o if S[noun[i]] not in bar][:n]
    r=[(y[1] in ask(V[at[x[1]]]-V[at[x[0]]]+V[at[y[0]]],{*x,y[0]}),y[1] in ask(V[at[y[0]]],{*x,y[0]})) for x,y in Q]; print(nm,'SUMS in five: sum',round(np.mean([a for a,_ in r]),3),'alone',round(np.mean([b for _,b in r]),3))
    for a,b,c_ in (('king.n.01','man.n.01','woman.n.01'),('uncle.n.01','man.n.01','woman.n.01'),('stallion.n.01','man.n.01','woman.n.01'),('waiter.n.01','man.n.01','woman.n.01'),('dog.n.01','cat.n.01','kitten.n.01')):
        print('  ',a,'-',b,'+',c_,[t.split('.')[0] for t in ask(V[at[a]]-V[at[b]]+V[at[c_]],{a,b,c_})],'| no sum',[t.split('.')[0] for t in ask(V[at[a]],{a},3)])
for w in ('poodle.n.01','chihuahua.n.03','king.n.01','limousine.n.01','soup.n.01','tuesday.n.01','desert.n.01'):
    i=at[w]; o=np.argsort(-np.abs(V[i]*(Z[i]>=2)))[:9]; print(w,[(sc[j]['scale'].split('/')[0 if P[i,j]>0 else 1],round(float(P[i,j]),2),'?.wsr'[Z[i,j]]) for j in o])
