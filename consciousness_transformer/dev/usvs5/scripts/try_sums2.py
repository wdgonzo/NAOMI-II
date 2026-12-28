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
    import pickle,math
    order=[]; seen=set(); down=defaultdict(list)
    for x in noun:
        for h in up[x]: down[h].append(x)
    for r_ in noun:
        todo=[(int(r_),False)]
        while todo:
            x,d=todo.pop()
            if d: order.append(x)
            elif x not in seen: seen.add(x); todo+=[(x,True)]+[(int(y),False) for y in down.get(x,()) if y not in seen]
    pos={k:j for j,(k,_v) in enumerate(nm)}
    def facts(files,z0):
        C=np.zeros((2,n,len(nm)),np.float32); own=C.copy()
        for f in files:
            for x,q in pickle.load(open(f,'rb')).items():
                for k,(lo,hi) in q.items():
                    if k in pos: own[0,x,pos[k]]+=lo; own[1,x,pos[k]]+=hi
        # one much photographed thing must not speak for its whole kind: each member gives its share, not its count
        T=own.sum(0); sh=np.where(T>0,own[1]/np.maximum(T,1),0)*(T/(T+3)); wt=T/(T+3); Sm,W_=sh.copy(),wt.copy()
        for x in order:
            for h in up[x]: Sm[h]+=Sm[x]/len(up[x]); W_[h]+=W_[x]/len(up[x])
        p=np.zeros_like(Sm); base=None
        for x in reversed(order):
            q=np.mean([p[h] for h in up[x]],0) if up[x] else (Sm[x]+.5)/(W_[x]+1); p[x]=(Sm[x]-0+5*q)/(W_[x]+5)
        out=V0.copy(); m=0
        for x in order:
            j=np.flatnonzero((T[x]>=3)&(St[x]<3))
            if not len(j) or not up[x]: continue
            q=np.clip(np.mean([p[h] for h in up[x]],0)[j],.02,.98); t=T[x,j]; z=(own[1,x,j]-t*q)/np.sqrt(t*q*(1-q)); g=abs(z)>z0
            out[x,j[g]]+=2*((own[1,x,j[g]]+3*q[g])/(t[g]+3)-q[g]); m+=int(g.sum())
        # what is found of a kind holds for its members that say nothing themselves
        add=out-V0
        for x in reversed(order):
            for h in up[x][:1]:
                if (np.abs(add[h])>0).any(): z_=(add[x]==0)&(St[x]<3); add[x,z_]=add[h,z_]
        return V0+add,m
    V0=P.copy(); globals()['AD'],globals()['a2']=A2b
    run('no facts | all nouns',V0/np.maximum(sd,.3),1.); run('no facts | met',V0/np.maximum(sd,.3),1.,met)
    for nm_,fs in (('photos',['../tmp/facts_photo.pkl']),('text',['../tmp/facts_text.pkl']),('photos + text',['../tmp/facts_photo.pkl','../tmp/facts_text.pkl'])):
        for z0 in (2.6,4.):
            v,m=facts(fs,z0); run(f'{nm_} z>{z0} ({m} new differences) | all nouns',v/np.maximum(sd,.3),1.); run('    met',v/np.maximum(sd,.3),1.,met,K if nm_=='photos + text' and z0==2.6 else ())
    V=v
    for w in('poodle.n.01','chihuahua.n.03','king.n.01','queen.n.02','man.n.01','woman.n.01','tuesday.n.01','justice.n.01'):
        i=at[w]; j=[(nm[t][1],round(float(P[i,t]),2)) for t in np.argsort(-((St[i]>=3)*abs(V[i])))[:7] if St[i,t]>=3]; print(w,j,'null',int((St[i]==1).sum()),'of',P.shape[1])
