import sys; sys.path[:0]=['scripts','src']
from place import *; import random
A=Axes(); S,at,N=A.S,A.at,A.N; z=np.load(TMP/'feat.npz'); un=lambda M:M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-9); 
# the thing as its FILING and facts know it, without the words of its own definition (they would tell the answer)
F=json.load(open(TMP/'facts_of.json')); T=sparse.load_npz(TMP/'table.npz').tocsc() if False else None
from scipy import sparse
T=sparse.load_npz(TMP/'table.npz').tocsc(); V=np.load(TMP/'fold.npz')['V']; keep=np.flatnonzero([f.split(':')[0] not in('def','wik','wiki','is','look') and not f.startswith('net:') for f in F]); X=un(np.asarray(T[:,keep]@V[keep])).astype(np.float32)
sides,_fit=pickle.load(open(TMP/'sides.pkl','rb')); rows=[(x,l,t) for x,q in sides.items() for t,who,r,l in q if who=='man' and S[t].rsplit('.',2)[1] in 'as']
def senses(w,c={}):
    if w not in c: c[w]={at[s.name()]:sum(l.count() for l in s.lemmas() if l.name().lower()==w)+.5 for s in A.wn.synsets(w) if s.pos() in 'as'}
    return c[w]
amb=[r for r in rows if len(senses(r[1]))>1 and r[2] in senses(r[1])]; random.Random(0).shuffle(amb); te,va,tr=amb[:2500],amb[2500:5000],amb[5000:]+[r for r in rows if len(senses(r[1]))<=1]; P=Senses(A)
P.n,P.all=defaultdict(Counter),Counter()
for x,_l,t in tr:
    for a in P.q(t):
        P.all[a]+=1
        for h in A.above(S[x]): P.n[h][a]+=1
P.sum={h:sum(c.values()) for h,c in P.n.items()}; P.tot=sum(P.all.values()); P.memo={}
C=defaultdict(lambda:np.zeros(X.shape[1])); Nn=Counter(); CA=defaultdict(lambda:np.zeros(X.shape[1])); g=np.zeros(X.shape[1])
use=Counter()
for x,_l,t in tr:
    C[t]+=X[x]; Nn[t]+=1; use[t]+=1; g+=X[x]
    for a in P.q(t): CA[a]+=X[x]
g/=len(tr); CA={a:v/np.linalg.norm(v) for a,v in CA.items()}
def cen(t,k=3.):
    b=np.mean([CA[a] for a in P.q(t) if a in CA],0) if any(a in CA for a in P.q(t)) else g; v=C[t]/max(1,1)+k*b if t in C else k*b; return v/np.linalg.norm(v)
cc={}
def feats(x,w):
    s=senses(w); o=[]
    for t,c in s.items():
        if t not in cc: cc[t]=cen(t)
        o.append((t,math.log(c),math.log(max(P.p(x,a) for a in P.q(t))),float(X[x]@cc[t]),math.log(use[t]+.3)))
    return o
Va=[(feats(x,w),t) for x,w,t in va]; Te=[(feats(x,w),t) for x,w,t in te]
def acc(D,p): return float(np.mean([max(f,key=lambda q:p[0]*q[1]+p[1]*q[2]+p[2]*q[3]+p[3]*q[4])[0]==t for f,t in D]))
best=(0,);
for a in (.3,.6,1):
    for b in (0,.3,.6,1):
        for c in (0,2,5,8,12):
            for d in (0,.3,.6,1):
                v=acc(Va,(a,b,c,d))
                if v>best[0]: best=v,(a,b,c,d)
print('chosen',best,'| on others: usual sense',round(acc(Te,(1,0,0,0)),3),'today',round(acc(Te,(1,1,0,0)),3),'new',round(acc(Te,best[1]),3)); pickle.dump(best[1],open(TMP/'sensew.pkl','wb'))
