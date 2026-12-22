import warnings, torch, time, random, numpy as np, resource; warnings.filterwarnings('ignore'); torch.set_num_threads(2)
import train_write_loop as T
from naomi.write_loop import WriteLoop, Featurizer, SenseTable, think
from naomi.statements import ThoughtWeb, Operators, sense_of
from naomi.reader import Reader, make_node
from naomi.types import Node, Tree, KIND_NAME
from derive_problems import Generator, Event
u=T._sense_space(); st=SenseTable(u,'real',7); fz=Featurizer(st,T.RELATIONS); m,_=WriteLoop.load('runs/write_loop_2026-12-22/main_seed0.pt',u,'cpu'); ops=Operators(u)
g0=Generator(u,seed=1)
def N(rel,w,pos,*k):
    n=make_node(rel,w,0,pos,None,[],'en'); n.children=list(k); return n
def name(w,rel='SUBJECT'): return Node(rel,w,0,w,'PROPN',kind=KIND_NAME)
def num(n,i=None):
    i=i or iter(range(99)); n.token_index=next(i); [num(c,i) for c in n.children]; return n
def F(s,v,o): return Tree('',num(N('ROOT',v,'VERB',s if isinstance(s,Node) else name(s),N('OBJECT',o,'NOUN'))))
def fn(rel,w,pos): 
    n=g0._word(rel,w,pos,iter(range(99))); return n
def If(v,o,v2,o2):
    return Tree('',num(N('ROOT',v2,'VERB',g0._word('SUBORDINATION','if','SCONJ',iter(range(9)),[N('MODIFICATION',v,'VERB',fn('SUBJECT','someone','PRON'),N('OBJECT',o,'NOUN',fn('DESCRIPTION','a','DET')))]),fn('SUBJECT','they','PRON'),N('OBJECT',o2,'NOUN'))))
def Ask(s,v): return Tree('',num(N('ROOT',v,'VERB',s if isinstance(s,Node) else name(s),fn('OBJECT','what','PRON'))))
X=lambda w:N('SUBJECT',w,'NOUN')

from collections import defaultdict
def fetched(web,question):
    """Statements that mention who or what is asked about, plus the general ones. A plain index lookup."""
    idx=defaultdict(list); general=[]
    from naomi.tree import walk
    for s in web.live():
        if s.parts(ops) is not None: general.append(s); continue
        for n,_,_ in walk(s.tree.root):
            if n.kind==KIND_NAME: idx[n.lemma].append(s)
    want=[n.lemma for n,_,_ in walk(question.root) if n.kind==KIND_NAME]; keep=ThoughtWeb(ops)
    for s in general+[x for w in want for x in idx[w]]: keep.add(s.tree,source_id=s.source_id,confidence=s.confidence)
    return keep

def big(extra,n,look,retries):
    good=bad=0; sz=0
    for i in range(n):
        g=Generator(u,seed=6_000_000+i); p=g.problem(2); r=random.Random(i)
        for k in range(extra):
            v=r.choice(g.p['event_verbs']['train']); c=r.choice(sorted(g.members)); p.web.add(g.fact(f'person{k//3}',Event(v,r.choice(g.members[c]),'thing')),source_id=f'x{k}',confidence=.9)
        w=fetched(p.web,p.question) if look else p.web; sz+=len(p.web.live())
        (x,)=think(m,[w],[p.question],fz,retries=retries)
        a=sense_of(x.answer) if x.answer is not None else None; good+=a==p.answer; bad+=a is not None and a!=p.answer
    print(f'lookup {look} redraws {retries} statements {sz/n:.0f}: right {good}/{n} wrong {bad}',flush=True)
for e,n in ((30,20),(80,20),(380,6)):
    for look in (False,True):
        for k in (0,5): big(e,n,look,k)
