import numpy as np, sys, random, hashlib
from collections import defaultdict
from read_glosses3 import wordnet_as_named
r=wordnet_as_named(); wn,Nm=r
m=np.load('/mnt/user-data/uploads/mind_space.npz',allow_pickle=True)
M=[str(x) for x in m['meanings']]; at={s:i for i,s in enumerate(M)}
pos=np.array([s.rsplit('.',2)[1].replace('s','a') for s in M])
DN=[str(x) for x in m['names']]
b=np.load('/tmp/audit_vocab/big.npz'); S=[str(s) for s in b['senses']]; I=np.array([at[s] for s in S]); said=np.zeros(len(M),bool); said[I]=True
met=np.array([sum(l.count() for l in Nm[s].lemmas()) for s in M])
P=m['place'].astype(np.float32); B=np.sign(P)*abs(P)**.5/16
unit=lambda A:A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-9)
ix=lambda s:at[s.name()]
der,ant,per,syn=set(),set(),set(),set()
for s in M:
  i=at[s]
  for l in Nm[s].lemmas():
    for q in l.derivationally_related_forms(): der.add((i,ix(q.synset())))
    for q in l.antonyms(): ant.add((i,ix(q.synset())))
    for q in l.pertainyms(): per.add((i,ix(q.synset())))
  for q in Nm[s].similar_tos(): syn.add((i,ix(q)))
att={(at[s],ix(q)) for s in M for q in Nm[s].attributes()}
und=lambda E:sorted({(min(e),max(e)) for e in E if e[0]!=e[1]})
der,ant,per,syn,att=map(und,(der,ant,per,syn,att))
words=defaultdict(list)
for s in M:
  for l in Nm[s].lemmas(): words[l.name().lower()].append((at[s],l.count()))
