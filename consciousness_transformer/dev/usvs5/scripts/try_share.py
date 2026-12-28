src=open('../tmp/sums.py').read(); a=src.index("sd=np.sqrt(np.where(St[noun]"); exec(src[:a])
from build_usvs3 import definitions
import itertools,random
K=[('king.n.01','man.n.01','woman.n.01'),('uncle.n.01','man.n.01','woman.n.01'),('stallion.n.01','man.n.01','woman.n.01'),('waiter.n.01','man.n.01','woman.n.01'),('actor.n.01','man.n.01','woman.n.01'),('dog.n.01','cat.n.01','kitten.n.01')]
sd=np.sqrt(np.where(St[noun]>=3,P[noun]**2,0).sum(0)/np.maximum((St[noun]>=3).sum(0),1)); V=(P/np.maximum(sd,.3))[noun].astype(np.float32); pos={int(x):i for i,x in enumerate(noun)}; m=len(noun)
D=definitions(at); ab={}
def above(x):
    if x not in ab:
        seen={x}; todo=[x]
        for y in todo:
            for h in up[y]:
                if h not in seen: seen.add(h); todo.append(h)
        ab[x]=seen
    return ab[x]
names={}                                             # what a definition names: things and doings, surest reading of each word
for x in range(n):
    b={}
    for t,p,_w,i,_f in (D[x][1] if x in D else ()):
        if S[t].rsplit('.',2)[1] in 'nv' and t!=x and p>b.get(i,(0,0))[0]: b[i]=p,t
    names[x]=[b[i][1] for i in sorted(b)]
def mat(f,w=None):
    r,c,v=[],[],[]
    for i,x in enumerate(noun):
        q=f(int(x))
        for t in q: r.append(i);c.append(t);v.append(1. if not isinstance(q,dict) else q[t])
    M=sparse.csr_matrix((np.array(v,np.float32),(r,c)),(m,n)); M.sum_duplicates(); df=np.maximum(np.bincount(M.indices,minlength=n),1); M=(M@sparse.diags(np.where(df>1,np.log(m/df),0).astype(np.float32))).tocsr()
    return (sparse.diags(1/np.maximum(np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()),1e-9)).astype(np.float32)@M).tocsr()
def kinds2(x):
    o=set(above(x)); 
    if names[x]:
        t=names[x][0]
        if S[t].rsplit('.',2)[1]=='n' and len(above(t)&above(x))>=.6*min(len(above(t)),len(above(x))): o|=above(t)
    return o-{x}
def own(x):
    o={}
    for t in names[x]:
        for h in above(t): o[h]=1.
    return o
def deep(x):                                          # what it and all its kinds are said to be and do, whatever branch they stand on
    o={}
    for h in kinds2(x)|{x}:
        for t in names[h]: o[t]=1.
    return o
def acts(x):                                          # doings alone
    o={}
    for h in kinds2(x)|{x}:
        for t in names[h]:
            if S[t].rsplit('.',2)[1]=='v':
                for g in above(t): o[g]=1.
    return o
BL={'filed':mat(kinds2),'named by its definition':mat(own),'said of its kinds':mat(deep),'doings':mat(acts)}
z=np.load('/home/claude/sources/beside/beside_rows.npz'); B=np.load('/home/claude/sources/beside/beside.npy',mmap_mode='r'); row=np.full(n,-1); row[z['meaning']]=np.arange(len(z['meaning'])); rw=row[noun]
T=json.load(open('data/usvs3/pairs_v5.json')); words={w for d in T['qualities'].values() for p in d['pairs'] for w in p}
dev=[(q,tuple(at[w] for w in p)) for q,d in T['qualities'].items() for p in d['pairs'] if half(q,*p)=='dev']; dev=[t for t in dev if all(x in pos for x in t[1])]
# practice pairs: two things of the same kinds whose definitions name nearly the same and call them the two ends of one scale. No word of the test, open or locked, is among them
says=defaultdict(dict); 
for f in (0,1):
    pass
from build_ranges import Ranges
R=Ranges('/home/claude/sources'); by=defaultdict(list)
for x,q in R.says.items():
    if x in pos and S[x] not in words:
        for k,v,_t in q: says[x][k]=v
# a definition's other nouns that are kinds of the thing too ("a woman aviator") lend it what is said or rated of them
V_=np.zeros((n,V.shape[1]),np.float32); V_[noun]=V; Vn=V_.copy(); lent=0
for x in noun:
    for t in names[x][:4]:
        if S[t].rsplit('.',2)[1]=='n' and t not in above(x) and len(above(t)&above(x))>=.6*min(len(above(t)),len(above(x))):
            g=(St[t]>=3)&(St[x]<3)&(abs(V_[t])>abs(Vn[x])); Vn[x,g]=V_[t,g]; lent+=1
V=Vn[noun]; print('things lent something',lent)
has=defaultdict(list)
for x in noun:
    if S[x] not in words:
        for t in set(names[x]): has[t].append(int(x))
prac=defaultdict(set); done=set(); opp={}
for x in noun: opp[int(x)]={j:float(Vn[x,j]) for j in np.flatnonzero((St[x]>=3)|(abs(Vn[x])>.8))}
for t,xs in has.items():
    if len(xs)>250: continue
    for x,y in itertools.combinations(xs,2):
        if (x,y) in done: continue
        done.add((x,y)); a_,b_=set(names[x]),set(names[y])
        if len(a_&b_)<2 or len(a_&b_)/len(a_|b_)<.4 or set(up[x])&set(up[y]): continue          # filed in different places
        d=[k for k,v in says[x].items() if v*says[y].get(k,0)<0]
        if len(d)==1: prac[d[0]].add((x,y) if says[x][d[0]]>0 else (y,x))
rng=random.Random(0); PR=[]
for k,s in prac.items():
    s=sorted(s); 
    if len(s)>=2: rng.shuffle(s); PR+=[(R.name(k),p) for p in s[:40]]
print('practice pairs',len(PR),'over',len({q for q,_ in PR}),'scales',[(q,S[a],S[b]) for q,(a,b) in rng.sample(PR,8)],flush=True)
easy=defaultdict(set)                              # pairs filed together, as many as of those filed apart
for h,xs in by.items() if by else ():
    pass
for x in says:
    for h in up[x]: by[h].append(x)
for h,xs in by.items():
    if len(xs)>400: continue
    for x,y in itertools.combinations(xs,2):
        a_,b_=set(names[x]),set(names[y])
        if len(a_&b_)<2 or len(a_&b_)/len(a_|b_)<.4: continue
        d=[k for k,v in says[x].items() if v*says[y].get(k,0)<0]
        if len(d)==1: easy[d[0]].add((x,y) if says[x][d[0]]>0 else (y,x))
PE=[]
for k,s_ in easy.items():
    s_=sorted(s_)
    if len(s_)>=2: rng.shuffle(s_); PE+=[(R.name(k),p) for p in s_[:40]]
print('filed together',len(PE),'over',len({q for q,_ in PE}))
def quest(L):
    g=defaultdict(list)
    for q,p in L: g[q].append(p)
    return [(q,x,y) for q,s in g.items() for x in s for y in s if x!=y]
Qp=quest(PR); rng.shuffle(Qp); Qe=quest(PE); rng.shuffle(Qe); Qp=[q for t in zip(Qp[:600],Qe[:600]) for q in t]; Qd=quest(dev)
it=sorted({w for Q_ in (Qp,Qd) for _q,x,y in Q_ for w in (*x,*y)}|{at[w] for k in K for w in k}); I={x:i for i,x in enumerate(it)}; ip=[pos[x] for x in it]
SIM={k:np.asarray((M@M[ip].T).todense()).T.astype(np.float32) for k,M in BL.items()}
W=np.zeros((len(it),B.shape[1]),np.float32); 
for i,x in enumerate(it):
    if row[x]>=0: W[i]=B[row[x]].astype(np.float32)/64
c_=np.zeros((len(it),m),np.float32); hv=np.flatnonzero(rw>=0)
for a in range(0,len(hv),6000): c_[:,hv[a:a+6000]]=W@(B[np.sort(rw[hv[a:a+6000]])].astype(np.float32)/64).T if (np.diff(rw[hv[a:a+6000]])>0).all() else 0
SIM['company in text']=c_
v2=(V**2).sum(1); VD=V[ip]@V.T; met=np.array([sum(l.count() for l in named[S[i]].lemmas())>0 for i in noun])
def test(Q,w,wv,carry=False,pool=met,show=None):
    """nearness = what the two share (blocks of c alone) - how far apart they stand on the scales, after the move"""
    r=[]; base={}
    for q,x,y in Q:
        c=I[y[0]]
        if y[0] not in base: base[y[0]]=sum(w[k]*SIM[k][c] for k in w)
        s=base[y[0]].copy()
        if carry: s+=sum(w[k]*(SIM[k][I[x[1]]]-SIM[k][I[x[0]]]) for k in w)
        s1=s-wv*(v2-2*(VD[c]+VD[I[x[1]]]-VD[I[x[0]]])+0); s0=base[y[0]]-wv*(v2-2*VD[c]); t=pos[y[1]]; bar=[pos[h] for h in (*x,y[0])]; g=[]
        for s_ in (s1,s0):
            e=s_[t]; u=np.where(pool,s_,-np.inf); u[bar]=-np.inf; g.append(int((u>e+1e-6).sum()))
        r.append((q,g[0]<5,g[1]<5,g[0]<1,g[1]<1))
    f=lambda i:round(float(np.mean([t[i] for t in r])),3); return f(1),f(2),f(3),f(4),r
ALL=np.ones(m,bool)
for k in SIM:
    for wv in (.03,): print('practice',k,wv,test(Qp,{k:1.},wv,pool=ALL)[:4],flush=True)
0 and print('carried or not:',{c:test(Qp,{'filed':1.},.03,c)[:4] for c in (True,False)})
import pickle; 0 and pickle.dump((SIM,VD,v2,it,I,ip,Qp,Qd,pos,noun,met),open('../tmp/share.pkl','wb'),protocol=4)
# weights by going up on the practice pairs, one block at a time
best={'filed':1.}; wv=.03; sc=test(Qp,best,wv)[0]
for turn in range(2):
    for k in SIM:
        for g in (0,.3,1.,3.,10.):
            t={**best,k:g}; t={a:b for a,b in t.items() if b}
            if t:
                s=sum(test(Qp[:500],t,wv,pool=ALL)[0:3:2]); s_=sum(test(Qp[:500],best,wv,pool=ALL)[0:3:2])
                if s>s_+.003: best=t
    for g in (.003,.01,.03,.1):
        if sum(test(Qp[:500],best,g,pool=ALL)[0:3:2])>sum(test(Qp[:500],best,wv,pool=ALL)[0:3:2])+.003: wv=g
    print('weights',best,wv,test(Qp,best,wv)[:4],flush=True)
pickle.dump((best,wv),open('../tmp/share_w.pkl','wb'))
for nm_,pl in (('met',met),('all',np.ones(m,bool))):
    a1=test(Qd,best,wv,pool=pl); print('OPEN TEST',nm_,'five: sum',a1[0],'alone',a1[1],'first: sum',a1[2],'alone',a1[3]); r=a1[4]; print('   ',{q:(round(np.mean([t[1] for t in r if t[0]==q]),2),round(np.mean([t[2] for t in r if t[0]==q]),2)) for q in dict.fromkeys(t[0] for t in r)})
for x,y,z_ in K:
    c=I[at[x]]; s=sum(best[k]*SIM[k][c] for k in best); q=[]
    for mv in (1,0):
        u=s-wv*(v2-2*(VD[c]+mv*(VD[I[at[z_]]]-VD[I[at[y]]]))); u=np.where(met,u,-np.inf); u[[pos[at[h]] for h in ((x,y,z_) if mv else (x,))]]=-np.inf; q.append([S[noun[i]].split('.')[0] for i in np.argsort(-u)[:5]])
    print(x,'-',y,'+',z_,q[0],'| no sum',q[1][:3])
