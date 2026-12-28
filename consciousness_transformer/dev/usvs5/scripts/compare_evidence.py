src=open('../tmp/cmp.py').read(); a=src.index("bag,tie,ns="); exec(src[:a])
import sys; sys.path.insert(0,'scripts')
from read_glosses3 import wordnet_as_named
wn,_=wordnet_as_named(); from functools import lru_cache
@lru_cache(None)
def usual(w):
    m=sorted(((sum(l.count() for l in s.lemmas() if l.name().lower()==w),-i,s) for i,s in enumerate(wn.synsets(w))),key=lambda t:t[:2],reverse=True)
    if not m: return ()
    s=m[0][2]; o={s.name()}; todo=[s]
    for x in todo:
        for h in x.hypernyms()+(x.similar_tos() if x is s else [])+(x.attributes() if x is s else []):
            if h.name() not in o: o.add(h.name()); todo.append(h)
    return tuple(o)
S=defaultdict(list)
for k in '01':
    for l in open(f'../tmp/enc/o{k}.jsonl'):
        d=json.loads(l); S[d['thing']].append(d)
T=[t for t in Y if len(S[t])>=50]; print('words with 50+ sentences',len(T))
rng=np.random.default_rng(1)
for t in T: S[t]=[S[t][i] for i in rng.permutation(len(S[t]))]
FE={'words together':lambda d:set(d['words']),
 'links, 1 step':lambda d:{(r,u,w.lower()) for r,u,w,_ in d['ties'] if w},
 'links, 2 steps':lambda d:{(r,u,w.lower()) for r,u,w,_ in d['ties']+d['two'] if w},
 'linked words, link not told':lambda d:{w.lower() for r,u,w,_ in d['ties']+d['two'] if w},
 'meanings together':lambda d:{h for w in d['words'] for h in usual(w)}}
def X(C):
    V={}; df=Counter(f for c in C for f in c); r,c,v=[],[],[]
    for i,q in enumerate(C):
        for f,n in q.items():
            if df[f]>1: r.append(i);c.append(V.setdefault(f,len(V)));v.append(np.log1p(n)*np.log(len(C)/df[f]))
    M=sparse.csr_matrix((v,(r,c)),(len(C),len(V))); return sparse.diags(1/np.maximum(np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()),1e-9))@M
idx=rng.permutation(len(T))
def score(k,c):
    y=np.array([Y[T[i]][c] for i in idx]); k=k[np.ix_(idx,idx)]; p=np.zeros(len(y))
    for f in range(5):
        te=np.arange(len(y))%5==f; w,v=np.linalg.eigh(k[np.ix_(~te,~te)]); m=y[~te].mean(); best=None
        for a in (.1,.3,1,3,10):
            inv=1/(np.maximum(w,0)+a); d=v@(inv*(v.T@(y[~te]-m))); e=np.mean((d/((v**2)@inv))**2)
            if best is None or e<best[0]: best=e,d
        p[te]=m+k[np.ix_(te,~te)]@best[1]
    return round(float(spearmanr(p,y)[0]),3)
KK={}
for n,f in FE.items():
    M=X([Counter(x for d in S[t] for x in f(d)) for t in T]); KK[n]=(M@M.T).toarray(); print(n,{c:score(KK[n],c) for c in('SIZE','GEND','VAL','AROU')},flush=True)
for a in ('links, 2 steps','linked words, link not told','meanings together'):
    print('words together +',a,{c:score(KK['words together']+KK[a],c) for c in('SIZE','GEND','VAL','AROU')},flush=True)
for n in (5,10,20,40,60):
    M=X([Counter(x for d in S[t][:n] for x in FE['words together'](d)) for t in T]); print(n,'sentences a word',{c:score((M@M.T).toarray(),c) for c in('SIZE','GEND','VAL','AROU')},flush=True)
