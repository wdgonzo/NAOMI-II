import sys; sys.path[:0]=['scripts','src']
from build_ranges import *
import json
from scipy import sparse
from check_usvs5 import half
T=json.load(open('data/usvs3/pairs_v5.json')); Fr=json.load(open('data/usvs3/analogies_fresh.json')) if Path('data/usvs3/analogies_fresh.json').exists() else {}
a=[np.load(f'../tmp/tree{i}.npz') for i in(0,1)]; nm=sum((json.load(open(f'../tmp/tree{i}.json')) for i in(0,1)),[]); P=np.hstack([x['P'] for x in a]); St=np.hstack([x['St'] for x in a])
wn,named=wordnet_as_named(); S=sorted(named); at={s:i for i,s in enumerate(S)}; n=len(S); noun=np.array([i for i,s in enumerate(S) if s.rsplit('.',2)[1]=='n'])
up=[[at[h.name()] for h in named[s].hypernyms()+named[s].instance_hypernyms()] for s in S]
r,c=[],[]
for x in noun:
    seen={x}; todo=[x]
    for y in todo:
        for h in up[y]:
            if h not in seen: seen.add(h); todo.append(h)
    for h in seen-{x}: r.append(x);c.append(h)
A=sparse.csr_matrix((np.ones(len(r),np.float32),(r,c)),(n,n)); idf=np.log(len(noun)/np.maximum(np.asarray(A.sum(0)).ravel(),1)).astype(np.float32); A=(A@sparse.diags(np.sqrt(idf))).tocsr()
sd=np.sqrt(np.where(St[noun]>=3,P[noun]**2,0).sum(0)/np.maximum((St[noun]>=3).sum(0),1)); V=P/np.maximum(sd,.3)
An=A[noun]; a2=np.asarray(An.multiply(An).sum(1)).ravel()
Q=[(q,x,y) for q,d in T['qualities'].items() for ps in [[p for p in d['pairs'] if half(q,*p)=='dev']] for x in ps for y in ps if x!=y]
K=[('king.n.01','man.n.01','woman.n.01'),('uncle.n.01','man.n.01','woman.n.01'),('stallion.n.01','man.n.01','woman.n.01'),('waiter.n.01','man.n.01','woman.n.01'),('actor.n.01','man.n.01','woman.n.01'),('dog.n.01','cat.n.01','kitten.n.01')]
items=sorted({x for _q,p,r in Q for x in (*p,*r)}|{x for k in K for x in k}); I={x:i for i,x in enumerate(items)}; ii=[at[x] for x in items]
met=np.array([sum(l.count() for l in named[S[i]].lemmas())>0 for i in noun]); AD=np.asarray((An@A[ii].T).todense()).T; AA=AD[:, [int(np.searchsorted(noun,i)) for i in ii]] if False else None
pos={int(x):i for i,x in enumerate(noun)}
def run(name,V,ka,pool=None,show=()):
    Vn=V[noun]; v2=(Vn**2).sum(1); VD=V[ii]@Vn.T; base=v2+ka*a2; bad=~pool if pool is not None else None
    def ask(plus,minus,bar,k=5):
        w=sum(VD[I[x]]+ka*AD[I[x]] for x in plus)-(sum(VD[I[x]]+ka*AD[I[x]] for x in minus) if minus else 0); d=base-2*w
        if bad is not None: d=np.where(bad,np.inf,d)
        o=np.argpartition(d,k+4)[:k+5]; o=o[np.argsort(d[o])]; return [S[noun[i]] for i in o if S[noun[i]] not in bar][:k]
    s=[]
    for q,x,y in Q:
        g,h=ask([y[0],x[1]],[x[0]],{*x,y[0]}),ask([y[0]],[],{*x,y[0]}); s.append((q,y[1] in g,y[1] in h,g[0]==y[1],h[0]==y[1]))
    f=lambda i,q=None:round(float(np.mean([t[i] for t in s if q in(None,t[0])])),3)
    print(name,ka,'in five: sum',f(1),'alone',f(2),'| first: sum',f(3),'alone',f(4),{q:(f(1,q),f(2,q)) for q in ('gender','size','wild','age','raw and made','worth')},flush=True)
    for x,y,z in show: print('  ',x,'-',y,'+',z,[t.split('.')[0] for t in ask([x,z],[y],{x,y,z})],'| alone',[t.split('.')[0] for t in ask([x],[],{x},3)])
def defs():
    """What a definition names: the nouns and doings in it (its qualities stand on the scales already). The kind it names is a kind of the thing, as good as one of the wordnet."""
    from build_usvs3 import definitions
    D=definitions(at); r,c=[],[]; kinds=[set() for _ in S]; ab={}
    def above(x):
        if x not in ab:
            seen={x}; todo=[x]
            for y in todo:
                for h in up[y]:
                    if h not in seen: seen.add(h); todo.append(h)
            ab[x]=seen
        return ab[x]
    for x in noun:
        if x not in D: continue
        best={}
        for t,p,_w,i,_f in D[x][1]:
            if S[t].rsplit('.',2)[1] in 'nv' and t!=x and p>best.get(i,(0,0))[0]: best[i]=p,t
        first=True
        for i in sorted(best):
            t=best[i][1]; r.append(x);c.append(t)
            # a noun of the definition is a kind of the thing if it shares with it more than the two topmost layers: checked on the wordnet's own tree, not by its place in the sentence
            if S[t].rsplit('.',2)[1]=='n' and first and len(above(t)&above(x))>=0.6*min(len(above(t)),len(above(x))): kinds[x]|=above(t)
            if S[t].rsplit('.',2)[1]=='n': first=first and False
    return r,c,kinds
if __name__=='__main__':
    r2,c2,kinds=defs(); G=sparse.csr_matrix((np.ones(len(r2),np.float32),(r2,c2)),(n,n)); G.data[:]=1; df=np.maximum(np.asarray((G>0).sum(0)).ravel(),1); G=(G@sparse.diags(np.sqrt(np.log(len(noun)/df)*(df>1)).astype(np.float32))).tocsr()
    A1=A.copy(); Ar,Ac=[],[]
    for x in noun:
        for t in kinds[x]:
            if t!=x: Ar.append(x);Ac.append(t)
    A2=((sparse.csr_matrix((np.ones(len(Ar),np.float32),(Ar,Ac)),(n,n))+(A>0).astype(np.float32))>0).astype(np.float32)@sparse.diags(np.sqrt(idf)); A2=A2.tocsr()
    print('kinds from definitions add',(A2.nnz-A.nnz)/len(noun),'a noun; queen',[S[t] for t in kinds[at['queen.n.02']]][:12])
    def block(M):
        Mn=M[noun]; return np.asarray((Mn@M[ii].T).todense()).T,np.asarray(Mn.multiply(Mn).sum(1)).ravel()
    A1b,A2b,Gb=block(A),block(A2),block(G)
    bad=[q for q,x,y in Q if any(at[w] not in pos for w in (*x,*y))]; print('questions not about things',len(bad),Counter(bad),'of',len(Q)); Q=[t for t in Q if all(at[w] in pos for w in (*t[1],*t[2]))]
    from build_usvs3 import definitions
    D=definitions(at); ab={}
    def above(x):
        if x not in ab:
            seen={x}; todo=[x]
            for y in todo:
                for h in up[y]:
                    if h not in seen: seen.add(h); todo.append(h)
            ab[x]=seen
        return ab[x]
    # how sure a noun of a definition is a kind of the thing: seen on those that the wordnet itself says are, by how much of their kinds they share and by which noun of the definition it is
    seen_=defaultdict(lambda:[0,0]); cand={}
    for x in noun:
        if x not in D: continue
        best={}
        for t,p,_w,i,_f in D[x][1]:
            if S[t].rsplit('.',2)[1]=='n' and t!=x and p>best.get(i,(0,0))[0]: best[i]=p,t
        X_=above(x)
        for r_,i in enumerate(sorted(best)):
            t=best[i][1]; Y_=above(t); sh=len(Y_&X_)/max(len(Y_),1); key=(min(r_,3),int(sh*10)); cand.setdefault(x,[]).append((t,key))
            if len(up[x])>0 and t not in X_: pass
            others=[h for h in up[x] if t not in above(h)] ; seen_[key][t in X_]+=1
    def build(share,maxr):
        K={}
        for x,q in cand.items():
            K[x]=[t for t,(r_,sh) in q if sh>=share*10 and r_<=maxr and x not in above(t)]
        return K
    def space(K,depth=1):
        rr,cc=[],[]; val=V.copy()
        full={}
        def allk(x,d=0):
            if (x,d) in full: return full[x,d]
            o=set(above(x))
            if d<depth:
                for h in above(x):
                    for t in K.get(h,()): o|=allk(t,d+1)
            full[x,d]=o; return o
        for x in noun:
            o=allk(int(x)); 
            for t in o:
                if t!=x: rr.append(x);cc.append(t)
            # what is said or rated of a kind that the definition names holds for the thing, unless something is said of it itself; nearest first
            for t in K.get(int(x),()):
                for h in [t]:
                    m=(St[h]>=3)&(St[x]<3)&(np.abs(V[h])>np.abs(val[x])); val[x,m]=V[h,m]
        M=sparse.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),(n,n)); f_=np.maximum(np.asarray(M.sum(0)).ravel(),1); w=np.sqrt(np.maximum(np.log(len(noun)/f_),0)).astype(np.float32); return val,(M@sparse.diags(w)).tocsr()
    V00=V
    def ranks(pool,name=''):
        o=defaultdict(list); why=Counter(); ex=[]
        for q,x,y in Q:
            p,m,c=I[x[1]],I[x[0]],I[y[0]]; t=pos[at[y[1]]]; bar=[pos[at[w]] for w in (*x,y[0])]
            dv=v2-2*(VD[c]+VD[p]-VD[m]); da=a2-2*(AD[c]+AD[p]-AD[m]); qv=V[at[y[0]]]+V[at[x[1]]]-V[at[x[0]]]; qa=A2d[y[0]]+A2d[x[1]]-A2d[x[0]]; dv=dv+(qv**2).sum(); da=da+(qa**2).sum()
            d=dv+da; d[bar]=np.inf
            if pool is not None: keep_=d[t]; d=np.where(pool,d,np.inf); d[t]=keep_
            r=lambda own:int((d<own-1e-4).sum())
            # had the differences been right, the answer would be 0 off on the scales; had the kinds been right, 0 off on the kinds (as far as the pair x itself allows)
            o['as it is'].append(r(d[t])<5); o['differences right'].append(r(da[t])<5); o['kinds right'].append(r(dv[t])<5); o['ties'].append(int((abs(d-d[t])<1e-3).sum()))
            ex.append((float(da[t]),float(dv[t]),q,x,y))
        print(name,{k:round(float(np.mean(v)),3) if k!='ties' else ('middle',float(np.median(v))) for k,v in o.items()})
        return ex

    def go(name,val,M,ka):
        global V,A2,A2b,A2d,AD,a2,v2,VD,Vn
        V=val; M=M*np.float32(np.sqrt(ka)); AD,a2=block(M); Vn=V[noun]; v2=(Vn**2).sum(1); VD=V[ii]@Vn.T; A2d={x:M[at[x]].toarray().ravel() for x in items}
        ex=ranks(met,name+' met'); ranks(None,'      all')
    for nm_,sh,mr,dp in (('first noun',.6,0,1),('any noun, much shared',.6,3,1),('any noun, half shared',.4,3,1),('any noun, two steps',.6,3,2)):
        K_=build(sh,mr); val,M=space(K_,dp)
        for ka in (1.,.3): go(f'{nm_} weight {ka}',val,M,ka)
    print('aviatrix',[S[t] for t in K_.get(at['aviatrix.n.01'],())],'viscountess',[S[t] for t in K_.get(at['viscountess.n.01'],())],'queen',[S[t] for t in K_.get(at['queen.n.02'],())])
    run('best way | met',V,1.,met,K)
