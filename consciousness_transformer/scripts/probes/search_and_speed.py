import time, warnings, numpy as np, torch, os; warnings.filterwarnings('ignore')
import train_write_loop as T
from naomi.write_loop import WriteLoop, Featurizer, think, SenseTable
from naomi.statements import sense_of
from naomi.tree import walk
from derive_problems import Generator, closure
torch.manual_seed(0); torch.set_num_threads(1)
u=T._sense_space(); t=T.pool_table(u,'real',7); fz=Featurizer(t,T.RELATIONS)
ck='runs/write_loop_2026-12-22/main_seed0.pt'; m,_=WriteLoop.load(ck,u,'cpu')
print('parameters',sum(p.numel() for p in m.parameters()),'without word projection',sum(p.numel() for n,p in m.named_parameters() if 'concept' not in n),'file MB',os.path.getsize(ck)//10**6,flush=True)
raw=WriteLoop(**m.config).eval()
def run(net,d,n,retries=0,dis=None,kind='answerable',steps=16):
    g=Generator(u,seed=5_100_000+d); ps=[g.problem(d,kind,distractors=dis) for _ in range(n)]; size=np.mean([len(fz(p.web,p.question).vec) for p in ps]); facts=np.mean([len(p.web.live()) for p in ps])
    t0=time.time(); r=[think(net,[p.web],[p.question],fz,max_steps=steps,retries=retries)[0] for p in ps]; dt=(time.time()-t0)/n
    got=[sense_of(x.answer) if x.answer is not None else None for x in r]
    return f'depth {d} retries {retries}: right {np.mean([a==p.answer for a,p in zip(got,ps)]):.2f} wrong {np.mean([a is not None and a!=p.answer for a,p in zip(got,ps)]):.2f} statements {facts:.0f} nodes {size:.0f} {dt:.2f}s/question'
# exhaustive rule application, no learning
g=Generator(u,seed=9); ok=0
for _ in range(100):
    p=g.problem(6); q=p.question.root; c=[dict((a[0],a[1:]) for a in key[2]) for key in closure(p.web) if key[0]==sense_of(q) and not key[1]]
    a={d[q.children[-1].rel][-1] for d in c if d.get('SUBJECT')==('R',p.who) and q.children[-1].rel in d}; ok+=a=={p.answer}
print('EXHAUSTIVE SEARCH depth 6 right',ok/100,flush=True)
for dis in (5,30,60,100,200): print('CROWD',dis,run(m,2,12 if dis<200 else 6,0,dis),flush=True)
def say(tr): return ' '.join(n.token for n,_,_ in sorted(walk(tr.root),key=lambda x:x[0].token_index))
g=Generator(u,seed=31); p=g.problem(4,distractors=2); w0=[(s.sid,say(s.tree)) for s in p.web.live()]; (r,)=think(m,[p.web],[p.question],fz,retries=5)
print('EXAMPLE'); [print('  ',a,b) for a,b in w0]; print('  Q',say(p.question)); [print('   thought',s,say(p.web.items[s].tree),'<-',p.web.items[s].premises,p.web.items[s].status,round(p.web.items[s].confidence,2)) for s in r.written]; print('  A',r.answer and r.answer.token)
