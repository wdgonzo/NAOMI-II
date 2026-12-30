# From the words of the question (and of what was told), along the links: is the fact that the reply needs reached, in how many steps, past how many others?
import torch,pickle,gzip,collections,numpy as np
import train_clause as X
from naomi.facts import Facts; from naomi.thinker import STORED,ASKED
C=X.ready(pickle.load(gzip.open("/tmp/ready3.gz","rb")),"cpu"); A=C[0]; near=A.c.space.near; F_=len(near.forms); V=len(near.big); z=np.load("runs/facts/wordnet.npz"); F=Facts(z["links"],V); S=z["senses"]; KN=z["kinds"]
def m_of(v):
    v=v[:,A.c.space.basic:].float(); d=(v**2).sum(1)[:,None]+(near.big.float()**2).sum(1)-2*v@near.big.float().T; q,i=d.min(1); i[(q>.05)|((v**2).sum(1)<.1)]=-1; return i
word=m_of(A.c.lies)
for name in ("new words","new wording","opposites nobody said"):
    D,talks=A.tests[name]; c=collections.Counter(); steps=collections.Counter(); seen=[]; miss=[]
    for t in range(len(talks)):
        g=lambda p:D.rows[p][D.at[p][t]:D.at[p][t+1]]; q=[int(word[x[4]]) for x in g(0) if x[5]<0 and word[x[4]]>=0]; r=[int(x[8])//F_ for x in g(2) if x[5]<0 and 0<=x[8]<V*F_]
        if name[0]=="o":
            goal=[m for m in r if m not in q and str(S[m])!="antonym.n.01"]
            if not goal: c["reply has no new word"]+=1; continue
            w=F.way(q,goal[0],1,{3,-3})
        else:
            s=g(1); s=s[(s[:,8]==STORED)&(s[:,7]==1)]
            if not len(s): continue
            sub=[int(word[x[4]]) for x in s if int(x[2])!=0 and word[x[4]]>=0]; others=[m for m in sub if m in q]     # what both sides of the needed fact have in the question
            if len(set(others))<2: goal=[m for m in r if m in sub and m not in q][:1]
            else: goal=[others[1]]
            if not goal: c["what is needed of it is not named (no, or I do not know)"]+=1; continue
            w=F.way([m for m in q if m!=goal[0]] or q,goal[0],6,{1,3,-3})
        if w is None: c["not reached"]+=1; miss.append((talks[t][3],talks[t][4]))
        else: c["reached"]+=1; steps[len(w[0])]+=1; seen.append(w[1])
    print("##",name,dict(c),"steps",dict(sorted(steps.items())),"links seen on the way: median",np.median(seen) if seen else None,"most",max(seen) if seen else None); print("   missed:",miss[:30])
