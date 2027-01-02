import torch,numpy as np,train_clause as C
from scipy.stats import spearmanr
from nltk.corpus import wordnet as wn
from naomi.words_near import EVEN
import talk
net=C.load('runs/clause_2027-01-01f/clause_best.pt'); K=52
w=np.load('runs/clause_2027-01-01f/words.npz'); z=np.load(talk.places()); place=z['place']
at={str(s):i for i,s in enumerate(z['meanings'])}
def pt(s):
    v=place[at[s]].astype(np.float32); return torch.from_numpy(np.sign(v)*np.abs(v)**.5/EVEN)
cnt={}
for s in wn.all_synsets():
    c=sum(l.count() for l in s.lemmas())
    if c and s.name() in at: cnt[s.name()]=c
top=sorted(cnt,key=lambda s:-cnt[s])[:300]
X=torch.stack([pt(s) for s in top]); X0=torch.cat([torch.zeros(300,K),X],1)
print('norm of meaning',X.norm(dim=1).mean(),'forms norm',torch.from_numpy(w['forms']).norm(dim=1),'small norm mean',np.linalg.norm(w['small'],axis=1).mean())
iu=torch.triu_indices(300,300,1)
cos=lambda Y:(torch.nn.functional.normalize(Y,dim=1)@torch.nn.functional.normalize(Y,dim=1).T)
def er(Y):
    s=torch.linalg.svdvals(Y-Y.mean(0))**2; p=s/s.sum(); return float(torch.exp(-(p*p.clamp(min=1e-12).log()).sum()))
def cmp(nm,Y):
    a,b=cos(X0),cos(Y); a5=(a-9*torch.eye(300)).topk(5).indices; b5=(b-9*torch.eye(300)).topk(5).indices
    ov=np.mean([len(set(p.tolist())&set(q.tolist()))/5 for p,q in zip(a5,b5)])
    print(f"{nm:14s} spearman {spearmanr(a[iu[0],iu[1]],b[iu[0],iu[1]])[0]:.3f} top5-neighbours kept {ov:.2f} effrank {er(Y):.1f}")
cmp('full',X0)
L={'seen0':net.seen[0].weight,'seen1':net.seen[1].weight,'walk.seen':net.walk.seen.weight,'walk.hangs':net.walk.hangs.weight,'start_from':net.start_from.weight,'doubt.eyes':net.doubt.eyes.weight[:,:729]}
for k,W in L.items(): cmp(k,(X0@W.T).detach())
cmp('follow.seen',(X@net.follow.seen.weight.T).detach())
for d in (32,48,128):
    torch.manual_seed(1); cmp(f'random{d}',X0@torch.randn(729,d))
U,S,V=torch.linalg.svd(X0-X0.mean(0),full_matrices=False)
for d in (32,48,128): cmp(f'PCA{d}',X0@V[:d].T)
F=torch.from_numpy(w['forms']).float(); Sm=torch.from_numpy(w['small']).float()
pad=lambda f:torch.nn.functional.pad(f,(0,677))
for k in ('seen0','walk.seen'):
    W=L[k].detach()
    m=(X0@W.T); f=pad(F)@W.T; s=pad(Sm)@W.T
    v=lambda Y:float(((Y-Y.mean(0))**2).sum(1).mean())
    print(k,'variance from meaning',v(m),'from the 13 forms',v(f),'from 170 small words',v(s),'| input variances',v(X0),v(F),v(Sm))
P=[('happy.a.01','sad.a.01'),('hot.a.01','cold.a.01'),('open.a.01','shut.a.01'),('large.a.01','small.a.01'),('good.a.01','bad.a.01'),('happy.a.01','glad.a.01'),('happy.a.01','angry.a.01'),('happy.a.01','tall.a.01'),('dog.n.01','cat.n.01'),('dog.n.01','puppy.n.01'),('dog.n.01','hammer.n.01'),('car.n.01','truck.n.01'),('love.v.01','hate.v.01'),('love.v.01','like.v.02')]
for a,b in P:
    if a in at and b in at:
        x,y=pt(a),pt(b); d=torch.nn.functional.pad(x-y,(K,0))
        c=lambda p,q:float(torch.cosine_similarity(p,q,0))
        f=lambda W:c(torch.nn.functional.pad(x,(K,0))@W.T,torch.nn.functional.pad(y,(K,0))@W.T)
        print(a,b,'cos full %.2f same %.3f seen0 %.2f walk %.2f'%(c(x,y),float(torch.exp(-8*((x-y)**2).sum())),f(L['seen0']),f(L['walk.seen'])),'strongest opposed dims',float((x*y).min()))
ax=[a for a in __import__('train_thinker').Numbers().usvs.axes if ':' not in a]
print(ax)
sm=[str(s) for s in w['small_senses']]
idx={s:i for i,s in enumerate(sm)}
print(sm)
g={}
for i,s in enumerate(sm): g.setdefault(s,i)
pro=[s for s in sm if any(q in s for q in ('.i.','.you.','.he.','.she.','.it.','.we.','.they.','.my.','.your.','.me.')) or s in('fn.i','fn.you')]
for s in pro: print(s,{ax[i]:round(float(v),2) for i,v in enumerate(w['small'][g[s]]) if v})
W=L['seen0'].detach()
for i,a in enumerate(pro):
    print(a,[f"{float((Sm[g[a]]-Sm[g[b]]).norm()):.2f}/{float((pad(Sm[g[a]]-Sm[g[b]])@W.T).norm()):.2f}" for b in pro])
