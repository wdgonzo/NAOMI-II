import sys; sys.path[:0]=['scripts','src']
from build_ranges import *
import json,pickle
R=Ranges('/home/claude/sources'); S=R.S; at=R.at
from functools import lru_cache
@lru_cache(None)
def usual(w,pos):
    m=sorted(((sum(l.count() for l in s.lemmas() if l.name().lower()==w),-i,s.name()) for i,s in enumerate(R.wn.synsets(w)) if s.pos() in pos),reverse=True); return at[m[0][2]] if m else None
sideof=lambda w:R.side[u] if (u:=usual(w,'as')) is not None else {}
truth=defaultdict(dict)
for x,q in R.says.items():
    for k,v,_t in q: truth[x][k]=v
E=defaultdict(lambda:defaultdict(lambda:[0,0])); path=defaultdict(lambda:[0,0]); nr=[0,0]; m=0
rows=[]
for f in '01':
    for l in open(f'../tmp/gk/o{f}.jsonl'):
        try: d=json.loads(l)
        except Exception: continue
        m+=1; x=usual(d['thing'],'n'); 
        if x is None: continue
        got={}
        for r,u,w,g in d['ties']+d['two']:
            for k,v in sideof(w.lower()).items(): got.setdefault((k,v>0),(r,u))
        for (k,p),pt in got.items():
            rows.append((x,k,p,pt))
            if k in truth[x]: path[pt][(truth[x][k]>0)==p]+=1
        for w in d['words']:
            for k,v in sideof(w).items():
                if k in truth[x]: nr[(truth[x][k]>0)==(v>0)]+=1
print('sentences',m,'| qualities near a thing agree with its definition',round(nr[1]/sum(nr),3),sum(nr))
P=sorted(((b/(a+b),a+b,p) for p,(a,b) in path.items() if a+b>=60),reverse=True); print([(p,round(s,2),n) for s,n,p in P][:22]); print('worst',[(p,round(s,2),n) for s,n,p in P][-8:])
# a tie says a quality if it agrees with definitions better than a word that only stands near (sure to 1 in 100)
b0=nr[1]/sum(nr); good={p for s,n,p in P if (s-b0)/math.sqrt(b0*(1-b0)/n)>2.33 and p[1]!='up'}; print('ties that say something of the thing',good)
a=sum(path[p][0] for p in good); b=sum(path[p][1] for p in good); print('they agree',round(b/(a+b),3),a+b)
for x,k,p,pt in rows:
    if pt in good: E[x][k][p]+=1
pickle.dump({x:{k:tuple(v) for k,v in q.items()} for x,q in E.items()},open('../tmp/facts_text.pkl','wb')); print('things with a fact',len(E),'facts',sum(len(q) for q in E.values()))
# photos
J=json.load(open('/home/claude/sources/genome/said.json')); G={}; ag=[0,0]
for s,c in J.items():
    if s not in at: continue
    x=at[s]; q=defaultdict(lambda:[0,0])
    for w,n in c.items():
        for k,v in sideof(w).items(): q[k][v>0]+=n
    G[x]={k:tuple(v) for k,v in q.items()}
    for k,(a,b) in q.items():
        if k in truth[x]: ag[0]+=a if truth[x][k]>0 else b; ag[1]+=b if truth[x][k]>0 else a
pickle.dump(G,open('../tmp/facts_photo.pkl','wb')); print('photos: things',len(G),'agree with definitions',round(ag[1]/max(sum(ag),1),3),sum(ag))
by={R.name(k):k for k in range(len(R.end))}; k=by['small/large']
for nm,F in (('text',E),('photo',G)):
    for c,n in (('SIZE','small/large'),('GEND','male/female'),('VAL','good/bad')):
        k=by[n]; xs=[x for x in R.rate if x in F and k in F[x] and sum(F[x][k])>=5]
        if len(xs)>20: print(nm,c,len(xs),'order agrees with people',round(abs(spearmanr([math.log((F[x][k][1]+.5)/(F[x][k][0]+.5)) for x in xs],[R.rate[x][1][c][0] for x in xs])[0]),2))
