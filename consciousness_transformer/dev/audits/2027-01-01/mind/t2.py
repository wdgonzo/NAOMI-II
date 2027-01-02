import torch,re,types
from t1 import t,ask
net=t.net; K=52
import naomi.clause as NC, naomi.walk as NW
cases=[]
for f in ('typed','owner'):
    for l in open(f'runs/clause_2027-01-01f/{f}.txt'):
        p=[x.strip() for x in l.split('|')]
        if len(p)==3 and p[0]=='right' and '->' in p[2]:
            q,a=p[2].split('->'); cases.append((p[1],q.strip()))
cases=cases[::4]
def run(cs): 
    o=[]
    for a,q in cs:
        try: o.append(ask(*([a] if a else []),q)[0])
        except Exception as e: o.append(('ERR '+repr(e)[:50],''))
    return o
base=run(cases); print('cases',len(cases),flush=True)
def report(nm):
    r=run(cases); print(f"{nm:55s} same words {sum(x[0]==y[0] for x,y in zip(r,base))}/{len(cases)} same verdict {sum(x[1]==y[1] for x,y in zip(r,base))}/{len(cases)}",flush=True); return r
def zero(ws,sl):
    old=[w.data.clone() for w in ws]
    for w in ws: w.data[:,sl]=0
    return lambda:[w.data.copy_(o) for w,o in zip(ws,old)]
S=[net.seen[0].weight,net.seen[1].weight]; Wk=[net.walk.seen.weight,net.walk.hangs.weight]
for nm,ws,sl in [('walk view: meaning hidden',Wk,slice(K,None)),('walk view: form dims hidden',Wk,slice(0,K)),('both views: meaning hidden',S+Wk,slice(K,None)),('both views: forms hidden',S+Wk,slice(0,K))]:
    u=zero(ws,sl); report(nm); u()
oa,ow=NC.alike,NW.alike
import naomi.seek as NS
def za(a,b): return oa(a,b)*0
NC.alike=za; NS.alike=za; report('full-width likeness (clause+seek) hidden'); NC.alike=oa; NS.alike=oa
NW.alike=lambda a,b: ow(a,b)*0; report('full-width likeness in walk hidden'); NW.alike=ow
