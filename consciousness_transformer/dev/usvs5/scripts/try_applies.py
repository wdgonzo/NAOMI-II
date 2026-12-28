import sys; sys.path[:0]=['scripts','src']
from build_ranges import *
import json
R=Ranges('/home/claude/sources'); S=R.S; at=R.at; n=len(S); nm=sum((json.load(open(f'../tmp/tree{i}.json')) for i in(0,1)),[]); ks=[k for k,_ in nm]; pos={k:j for j,k in enumerate(ks)}
order=R.order(); told=[(x,pos[k]) for x,q in R.says.items() for k in {k for k,_v,_t in q} if k in pos and S[x].split('.')[-2]=='n']; print('facts',len(told),'nouns',len(order))
said=np.array([x in R.D for x in range(n)])
def rates(facts,kappa):
    C=np.zeros((n,len(ks)),np.float32); N=np.zeros(n,np.float32); N[order]=1
    for x,j in facts: C[x,j]=1
    for x in order:                                  # members before kinds: a member with two kinds counts half for each
        u=R.up[x]
        for h in u: C[h]+=C[x]/len(u); N[h]+=N[x]/len(u)
    top=C[order].sum(0)*0; root=[x for x in order if not R.up[x]]; base=sum(C[x] for x in root)/sum(N[x] for x in root)
    r=np.zeros_like(C)
    for x in reversed(order):
        up=[r[h] for h in R.up[x]]; p=np.mean(up,0) if up else base; r[x]=(C[x]+kappa*p)/(N[x]+kappa)
    return r,base
rng=np.random.default_rng(0); f=rng.integers(0,5,len(told)); F=np.array(told); noun=np.array(order)
for kappa in (3,10,30,100):
    hid=[];oth=[]
    for i in (0,1):
        r,b=rates(F[f!=i],kappa); q=F[f==i]; hid.append(np.log(r[q[:,0],q[:,1]]/b[q[:,1]])); z=rng.choice(noun,20000); jj=rng.integers(0,len(ks),20000); oth.append(np.log(np.maximum(r[z,jj],1e-9)/b[jj]))
    hid=np.concatenate(hid); oth=np.sort(np.concatenate(oth)); lim=np.quantile(hid,.05); print(kappa,'applies tells hidden facts from chance',round(float(np.mean(np.searchsorted(oth,hid)/len(oth))),3),'| limit',round(float(lim),2),'null share',round(float(np.mean(oth<lim)),3),'| limit losing 10%',round(float(np.mean(oth<np.quantile(hid,.10))),3),flush=True)
    if kappa==10: keep=lim
r,b=rates(F,10); L=np.log(np.maximum(r,1e-9)/b); np.savez('../tmp/applies.npz',L=L.astype(np.float16),lim=keep)
by={v:j for j,(k,v) in enumerate(nm)}
for w in('dog.n.01','poodle.n.01','king.n.01','justice.n.01','tuesday.n.01','soup.n.01','eleven.n.01','whisper.n.01','house.n.01'):
    print(w,{s:('applies' if L[at[w],by[s]]>=keep else 'null') for s in('small/large','male/female','young/old','hot/cold','wet/dry','slow/fast','expensive/cheap','thin/thick','wild/tame','loud/soft') if s in by},'null',round(float(np.mean(L[at[w]]<keep)),2))
