import sys,torch,numpy as np,itertools
sys.path.insert(0,'scripts')
from talk import Talk, shown
from naomi.tree import walk
t=Talk()
A=t.axes; print(len(A),A)
S=t.near.small; F=t.near.forms
def d(v): return {A[i]:round(float(v[i]),2) for i in range(len(A)) if abs(v[i])>1e-3}
print("FORMS",len(F)); [print('  ',d(f)) for f in F]
print("SMALL",len(S))
for (w,p,i),v in zip(t.small,S): print('  ',w,p,d(v))
from naomi.reader import _sense_space
u=_sense_space(); print("FN")
for w in "not or if only except but will would was did is can could may must more than most same too very two one no and without also as like unless until all".split():
    print(w,[(pos,sid,[(u.axes[j],round(float(x),2)) for j,x in (u.sense_coords(sid) if hasattr(u,'sense_coords') else [])]) for pos,sid in u._fn_index.get(('en',w),())])
print([m for m in dir(u) if not m.startswith('__')][:60])
inv={v:k for k,v in enumerate(t.senses)}
def near(v):
    b=v[len(A):]
    if float((b**2).sum())<.05: return '-'
    k=int(torch.cdist(b[None].float(),t.near.big.float()).argmin()); return t.senses[k]
for s in sys.argv[1:]:
    t.new(); tr=t.read(s)
    print("\n##",s)
    for x in tr: print(shown(x.root))
    try:
        D,nodes,tt,names,rows,n=t.laid_out(tr)
        for part in (0,1):
            o=D.objects(part,torch.zeros(1,dtype=torch.long),torch.arange(t.C.CODES),lambda x,b:torch.ones_like(b,dtype=torch.bool))
            for i in range(len(o)): print('  obj',i,'part',part,'up',int(o.up[i]),'rel',int(o.rel[i]),near(o.at[i,0]),d(o.at[i,0][:len(A)]))
    except Exception as e: print('ERR',repr(e))
