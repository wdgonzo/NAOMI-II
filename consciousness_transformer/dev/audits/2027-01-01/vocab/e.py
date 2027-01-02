from rep import *
for s in ('run.n.01','run.n.07','run.v.01','bank.n.01','light.n.02','happiness.n.01','happiness.n.02'): print(s,Nm[s].definition())
Nr=m['near'].astype(np.float32); Y=share(Nr,1.)
# how opposites behave when hidden from the push
anT=[p for p in antT if said[p[0]] and said[p[1]]]; 
def show(nm,Z):
  c=lambda E:float(np.mean((Z[np.array(E)[:,0]]*Z[np.array(E)[:,1]]).sum(1))); a=[p for p in antH if said[p[0]] and said[p[1]]]
  print(nm,'hidden opposites %.2f'%c(a),'told opposites %.2f'%c(anT),'SimLex rho',{p:round(spearmanr([float(Z[a]@Z[b]) for a,b,_ in slk if p in('*',pos[a])],[s for a,_b,s in slk if p in('*',pos[a])])[0],3) for p in '*nva'})
show('current',unit(B)); show('near',unit(Nr)); show('near+share',Y); show('near+share+push, 80% told',push(Y,.5,antT))
# rules-out kept apart
def groups(der_,syn_,per_):
  nb=defaultdict(set)
  for E in (der_,per_):
    for a,b in E:
      if not(phys[a] or phys[b]): nb[a].add(b); nb[b].add(a)
  hd=defaultdict(set)
  for a,b in syn_: hd[a].add(b); hd[b].add(a)
  return nb,hd
nb,hd=groups(der,syn,per)
def ruled(E,fam=True,sat=True):
  opp=defaultdict(set)
  for a,b in E: opp[a].add(b); opp[b].add(a)
  isSat=lambda x:M[x].rsplit('.',2)[1]=='s'
  def near1(x): return ({x}|(nb[x] if fam else set()))
  def up(x): return {h for h in hd[x] if isSat(x) and not isSat(h)} if sat else set()
  def f(x):
    o=set()
    for y in near1(x)|up(x):
      for z in near1(y):
        for q in opp[z]: o|=near1(q)|({s for s in hd[q] if isSat(s)} if sat else set())
    return o-{x}
  return f
hidden=[p for p in antH if said[p[0]] and said[p[1]]]
posi=lambda k:[tuple(e) for e in T[k]]
for nm,fa,sa in (('told pairs only',0,0),('+ families',1,0),('+ families + satellites',1,1)):
  f=ruled(antT,fa,sa); ff=ruled(ant,fa,sa); cache={}
  g=lambda x,F=ff: cache.setdefault(x,F(x))
  rec=np.mean([b in f(a) or a in f(b) for a,b in hidden])
  wr={k:round(float(np.mean([b in g(a) for a,b in posi(k)])),4) for k in ('SimLex synonyms (>=8)','similar adj','adj-noun','verb-noun')}
  print(nm,'| hidden opposites found %.2f'%rec,'| wrongly rules out',wr)
ff=ruled(ant,1,1); print('happy rules out',[M[x] for x in sorted(ff(at['happy.a.01']),key=lambda x:-met[x])][:12]); 
print('glad/sad', [M[x] in [M[y] for y in ff(at['happy.a.01'])] for x in (at['forlorn.s.01'],)])
nn(Y,['happy.a.01','hot.a.01','large.a.01','blue.s.01','light.a.01','bank.n.01','bat.n.01','bat.n.05'],ff)
# as it is really looked up: distance, with lengths
L=np.linalg.norm(B[I],axis=1); print('length in Near by pos',{p:round(float(L[pos[I]==p].mean()),2) for p in 'nvar'})
E=Q['adj-noun']; X=B[I]; d=((B[E[:,0]]**2).sum(1)[:,None]+(X**2).sum(1)-2*B[E[:,0]]@X.T); me=((B[E[:,0]]-B[E[:,1]])**2).sum(1); print('by distance: noun partner median rank',np.median((d<me[:,None]-1e-6).sum(1)), 'nearest 10 are adj/adv:',np.mean(np.isin(pos[I][np.argpartition(d,11,1)[:,:11]],['a','r'])))
np.save('/tmp/audit_vocab/place_repaired.npy',Y.astype(np.float16))
