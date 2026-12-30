# a whole clause in one vector of USVS 5: added up, or each part first bound to the part it plays (its numbers put in another order, one order for each role; the order can be undone)
import sys,gzip,pickle,torch
sys.path[:0]=["src","scripts"]
import train_rethink as T
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); pack.pop("beside"); c=T.Lessons.__new__(T.Lessons)
from train_maker import meanings
s=meanings(pack["plain"],"cpu"); B=s.near.big.float(); n=B.norm(dim=1); U=B/n[:,None]; V,Q=B.shape; torch.manual_seed(0)
print("numbers in a meaning",Q)
mean=B.mean(0); print("how much all meanings have in common, share of their length",round(float(mean.norm()/n.mean()),2))
R=[torch.randperm(Q) for _ in range(12)]; back=[r.argsort() for r in R]
def nearest(x): return int((x@U.T).argmax())
def clause(ids,used): return sum(B[i][R[r]] for i,r in zip(ids,used))
for roles in (2,3,4,6,8):
    plain=bound=again=0; N=100
    for _ in range(N):
        ids=torch.randint(V,(roles,)).tolist(); x=clause(ids,range(roles))
        got=[nearest(x[back[r]]) for r in range(roles)]; bound+=got==ids
        g=list(got)
        for _ in range(8):                                  # each again with the others taken out
            old=list(g)
            for r in range(roles):
                rest=x-sum((B[g[q]][R[q]] for q in range(roles) if q!=r),torch.zeros(Q)); g[r]=int((n**2-2*B@rest[back[r]]).argmin())
            if g==old: break
        again+=g==ids
        y=sum(B[i] for i in ids); order=torch.randperm(roles).tolist(); plain+=float((y-sum(B[ids[k]] for k in order)).norm())>1e-3
    print(roles,"parts in one vector | who plays what kept: added up",plain/N,"| bound",bound/N,"| bound, each looked at again",again/N)
# a clause inside a clause: a part of the outer one is itself a bound clause
for inner in (2,3):
    ok=0; N=100
    for _ in range(N):
        a=torch.randint(V,(2,)).tolist(); b=torch.randint(V,(inner,)).tolist(); x=clause(a,(0,1))+clause(b,range(inner))[R[2]]
        slots=[(back[0],lambda i:B[i][R[0]]),(back[1],lambda i:B[i][R[1]])]+[((lambda q:None),None)]*0
        un=[lambda v:v[back[0]],lambda v:v[back[1]]]+[(lambda v,q=q:v[back[2]][back[q]]) for q in range(inner)]; do=[lambda i:B[i][R[0]],lambda i:B[i][R[1]]]+[(lambda i,q=q:B[i][R[q]][R[2]]) for q in range(inner)]
        g=[nearest(u(x)) for u in un]
        for _ in range(8):
            old=list(g)
            for r in range(len(g)):
                rest=x-sum((do[q](g[q]) for q in range(len(g)) if q!=r),torch.zeros(Q)); g[r]=int((n**2-2*B@un[r](rest)).argmin())
            if g==old: break
        ok+=g==a+b
    print("a clause with",inner,"parts inside a clause with 2 more: all parts right",ok/N)
