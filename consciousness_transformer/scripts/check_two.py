"""Two encoders on the same marked sentences: where they err, whether they err together, and how right they are where they agree.

  python scripts/check_two.py FILE.conllu FIRST.pt SECOND.pt"""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
import torch,numpy as np
from collections import Counter,defaultdict
from train_trees import *; from train_trees import load,Item,batches,forward
from naomi.reader import _sense_space; from naomi.encoder import NEG,decode_heads
from naomi.trees import TAGS
u=_sense_space(); O, N = sys.argv[2:4]
E=[TreeEncoder.load(p,u) for p in(O,N)]
rows=load(['en:' + sys.argv[1]],0,'')
S=[]; 
with torch.no_grad():
  arcs=[{},{}]; its0=None
  for e in range(2):
    its=[Item(r,E[e].points,E[e].sub_id) for r in rows]
    for ids in batches(its,1500):
        A=forward(E[e].net,E[e].points,len(E[e].sub_id),[its[i] for i in ids],None,predicted=True)[2].numpy()
        for k,i in enumerate(ids): arcs[e][i]=A[k,:its[i].x.n,:its[i].x.n+1]
    if e==0: its0=its
def heads(a,it):
    nodes=np.flatnonzero(it.x.node); slot=np.concatenate([[0],nodes+1]); W=np.full((len(slot),len(slot)),NEG); W[:,1:]=a[np.ix_(nodes,slot)].T
    g=np.zeros(it.x.n,int); g[nodes]=slot[decode_heads(W)[1:]]; return g
R=defaultdict(lambda:[0,0]); tot=Counter(); same=[0,0,0]
for i,it in enumerate(its0):
    if not len(it.dep): continue
    h=[heads(arcs[0][i],it),heads(arcs[1][i],it),heads(np.logaddexp(arcs[0][i],arcs[1][i]),it)]
    ok=[x[it.dep]==it.head for x in h]; tot['n']+=len(it.dep)
    for k in range(3): tot[k]+=ok[k].sum()
    tot['either']+=(ok[0]|ok[1]).sum(); ag=h[0][it.dep]==h[1][it.dep]; same[0]+=ag.sum(); same[1]+=(ag&ok[0]).sum()
    if (h[0][it.dep]==h[1][it.dep]).all(): tot['sent agree']+=1; tot['sent agree right']+=ok[0].all(); tot['sent agree words']+=len(it.dep); tot['sent agree words right']+=ok[0].sum()
    tot['sent']+=1
    for d,r,o in zip(it.dep,it.rel,ok[0]): R[(RELATIONS[r],TAGS[it.x.tag[it.gold[d]]])][0]+=1; R[(RELATIONS[r],TAGS[it.x.tag[it.gold[d]]])][1]+=not o
n=tot['n']; print('old',tot[0]/n,'new',tot[1]/n,'both together',tot[2]/n,'either right',tot['either']/n)
print('they agree on',same[0]/n,'of words and are then right',same[1]/same[0])
print('whole sentence agreed',tot['sent agree']/tot['sent'],'words right there',tot['sent agree words right']/tot['sent agree words'],'whole tree right',tot['sent agree right']/tot['sent agree'])
w=sum(v[1] for v in R.values())
for k,v in sorted(R.items(),key=lambda x:-x[1][1])[:16]: print(k,'share of errors',round(v[1]/w,3),'wrong',round(v[1]/v[0],2),v[0])
