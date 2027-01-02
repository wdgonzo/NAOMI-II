from common import *
from scipy import sparse
from scipy.stats import spearmanr
import csv
n=len(M); H=lambda p:hashlib.md5(f'{M[p[0]]}|{M[p[1]]}'.encode()).digest()[0]<51
split=lambda E:([p for p in E if not H(p)],[p for p in E if H(p)])
derT,derH=split(der); perT,perH=split(per); antT,antH=split(ant)
dset=set(der)|set(per)|set(att)|set(syn)
# a pair hidden in one relation must not be told by another
hid=set(derH)|set(perH); derT=[p for p in derT if p not in hid]; perT=[p for p in perT if p not in hid]; attT=[p for p in att if p not in hid]; synT=[p for p in syn if p not in hid]
phys=np.zeros(n,bool); k0=448
kind=np.unpackbits(m['kind'],axis=1)[:,:229].astype(bool); phys=kind[:,DN.index('physical_entity.n.01')-448]
def centre(X):
  X=X.copy()
  for p in 'nvar': i=pos==p; X[i]-=X[i&said&(met>0)].mean(0)
  return X
def graph(E,w,g=.25):
  r,c,v=[],[],[]
  for a,b in E:
    q=w*(g if phys[a]!=phys[b] or (phys[a] and pos[a]!=pos[b]) else 1.)
    r+=[a,b];c+=[b,a];v+=[q,q]
  return sparse.csr_matrix((v,(r,c)),(n,n))
def share(X,lam=1.,passes=1,sim=0.,full=False,g=.25):
  W=graph(der if full else derT,1,g)+graph(per if full else perT,1,g)+graph(att if full else attT,.5,1)+(graph(syn if full else synT,sim,1) if sim else 0)
  W=W.tocsr(); s=np.asarray(W.sum(1)).ravel(); t=s/np.maximum(s,1)      # a weak tie alone passes on little
  W=sparse.diags(t/np.maximum(s,1e-9))@W
  U=unit(X); Y=U
  for _ in range(passes): Y=unit(U+lam*(W@Y)).astype(np.float32)
  return Y
def push(Y,beta,E):
  """opposites: what sets the two apart counts more"""
  Z=Y.copy(); c=np.zeros(n); D=np.zeros_like(Y)
  for a,b in E: d=Y[a]-Y[b]; D[a]+=d; D[b]-=d; c[a]+=1; c[b]+=1
  i=c>0; Z[i]+=beta*D[i]/c[i,None]; return unit(Z)
rng=np.random.default_rng(0)
pp=lambda E,pa,pb:np.array([(x,y) if pos[x]==pa else (y,x) for x,y in E if {pos[x],pos[y]}=={pa,pb} and said[x] and said[y]])
abstract=lambda E:E[~phys[E[:,1]]]
T={'adj-noun':abstract(pp(derH,'a','n')),'verb-noun':abstract(pp(derH,'v','n')),'verb-thing':(lambda E:E[phys[E[:,1]]])(pp(derH,'v','n')),'adv-adj':pp(perH,'r','a'),'opp adj':pp(ant,'a','a'),'opp noun':pp(ant,'n','n'),'opp verb':pp(ant,'v','v')}
sy=[]   # synonyms: two meanings that wordnet puts next to each other (not used by the repair unless sim>0)
hom=[]
lex={i:Nm[M[i]].lexname() for i in range(n)}
for w,q in words.items():
  q=[i for i,c in q if pos[i]=='n' and c>=2]
  for a in range(len(q)):
    for b_ in range(a): 
      if lex[q[a]]!=lex[q[b_]] and phys[q[a]]!=phys[q[b_]]: hom.append((q[a],q[b_]))
T['similar adj']=pp(syn,'a','a'); T['one spelling, two nouns (thing/not)']=np.array(hom)
top={}
def usual(w,p): 
  q=[(c,-j,i) for j,(i,c) in enumerate(words.get(w,[])) if pos[i]==p]; 
  z=wn.synsets(w,pos={'N':'n','V':'v','A':'a'}.get(p,p)); 
  return None
def sid(w,p):
  z=[x for x in wn.synsets(w) if x.pos().replace('s','a')==p]
  return at[max(z,key=lambda s:sum(l.count() for l in s.lemmas() if l.name().lower()==w)).name()] if z else None
SL=[r for r in csv.DictReader(open('/home/claude/naomi-ii/consciousness_transformer/data/SimLex-999.txt'),delimiter='\t')]
sl=[(sid(r['word1'],r['POS'].lower()),sid(r['word2'],r['POS'].lower()),float(r['SimLex999'])) for r in SL]; slk=[k for k in sl if k[0] is not None and k[1] is not None]
T['SimLex synonyms (>=8)']=np.array([(a,b_) for a,b_,s in slk if s>=8 and a!=b_])
def rnd(E): 
  return np.stack([rng.permutation(E[:,0]),rng.permutation(E[:,1])],1)
Rn={k:rnd(v) for k,v in T.items()}
Q={k:v[rng.permutation(len(v))[:400]] for k,v in T.items() if k in('adj-noun','verb-noun','adv-adj')}
g=lambda s: at.get(s) 
ex=[('blue.s.01','blue.n.01'),('brown.s.01','brown.n.01'),('run.v.01','run.n.01'),('happy.a.01','happiness.n.01'),('hot.a.01','heat.n.01'),('sad.a.01','sadness.n.01'),('teach.v.01','teacher.n.01'),('happy.a.01','sad.a.01'),('hot.a.01','cold.a.01'),('large.a.01','small.a.01'),('light.a.01','light.n.02'),('light.a.01','light.n.01'),('light.a.01','light.a.02'),('bat.n.01','bat.n.05'),('bank.n.01','bank.n.02') if 'bank.n.02' in at else ('bank.n.01','depository_financial_institution.n.01')]
def ev(nm,Y):
  Y=unit(Y.astype(np.float32)); c=lambda E:(Y[E[:,0]]*Y[E[:,1]]).sum(1); o=[]
  print('\n##',nm)
  for k,E in T.items():
    a,b_=c(E),c(Rn[k]); auc=(np.searchsorted(np.sort(b_),a)/len(b_)).mean(); print(f'  {k:36s} n={len(E):5d} cos {a.mean():.2f} random {b_.mean():.2f} beats random {auc:.2f}')
  for k,E in Q.items():
    s=Y[E[:,0]]@Y[I].T; me=(Y[E[:,0]]*Y[E[:,1]]).sum(1); rk=(s>me[:,None]+1e-6).sum(1)-1; print(f'  {k}: hidden partner among nearest 10 of 92,730: {(rk<10).mean():.2f}; median rank {int(np.median(rk))}')
  print('  SimLex rho %.3f'%spearmanr([float(Y[a]@Y[b_]) for a,b_,_ in slk],[s for *_,s in slk])[0], {p:round(spearmanr([float(Y[a]@Y[b_]) for a,b_,_ in slk if pos[a]==p],[s for a,_b,s in slk if pos[a]==p])[0],2) for p in 'nva'})
  print('  ',' '.join(f"{a.split('.')[0]}.{a.split('.')[1]}~{b_.split('.')[0]}.{b_.split('.')[1]}{b_[-1]} {float(Y[at[a]]@Y[at[b_]]):.2f};" for a,b_ in ex if a in at and b_ in at))
def nn(Y,ws,ban=None,k=7):
  Y=unit(Y.astype(np.float32))
  for w in ws:
    i=at[w]; s=Y[I]@Y[i]; o=[I[j] for j in np.argsort(-s)[:60] if I[j]!=i and not(ban and I[j] in ban(i))][:k]; print('   ',w,'->',', '.join(M[j] for j in o))
W12=['blue.s.01','happy.a.01','sad.a.01','hot.a.01','run.v.01','dog.n.01','house.n.01','teacher.n.01','eat.v.01','water.n.01','big.a.01' if 'big.a.01' in at else 'large.a.01','quickly.r.01']
