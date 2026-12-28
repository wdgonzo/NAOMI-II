import sys; sys.path[:0]=['scripts','src']
from build_ranges import *
import json,pickle
from scipy import sparse
from check_usvs5 import half
R=Ranges('/home/claude/sources'); S=R.S; at=R.at; n=len(S); T=json.load(open('data/usvs3/pairs_v5.json')); col=R.pairing()
cnt=Counter(k for x,q in R.says.items() for k in {k for k,_v,_t in q} if S[x].split('.')[-2]=='n')
ends={frozenset(at[e] for e in d['ends']) for d in T['qualities'].values()}
ks=[k for k in range(len(R.end)) if cnt[k]>=10 or frozenset(R.end[k]) in ends]; print('scales',len(ks),flush=True)
part=int(sys.argv[1]); ks=ks[part::2]
P=np.zeros((n,len(ks)),np.float32); St=np.zeros((n,len(ks)),np.int8)     # 0 unknown (stands where its kind stands), 1 null, 3 said, 4 rated
for j,k in enumerate(ks):
    q=R.place(k,*col.get(k,())); N,_=R.null(k)
    for x,(a,w,why) in q.items(): P[x,j]=a; St[x,j]={'r':4,'s':3}.get(why[0],0)
    for x in N:
        if St[x,j]==0: St[x,j]=1; P[x,j]=0
    if j%100==0: print(j,flush=True)
np.savez(f'../tmp/tree{part}.npz',P=P,St=St); json.dump([[int(k),R.name(k)] for k in ks],open(f'../tmp/tree{part}.json','w'))
noun=np.array([i for i,s in enumerate(S) if s.rsplit('.',2)[1]=='n']); print('null share',np.mean(St[noun]==1),'known',np.mean(St[noun]>=3))
