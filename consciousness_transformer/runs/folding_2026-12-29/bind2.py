# the same, harder: nobody says which roles are there, and the vector is blurred
import sys,gzip,pickle,torch
sys.path[:0]=["src","scripts"]
from train_maker import meanings
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); s=meanings(pack["plain"],"cpu"); B=s.near.big.float(); n=B.norm(dim=1); U=B/n[:,None]; V,Q=B.shape; torch.manual_seed(1); R=[torch.randperm(Q) for _ in range(11)]; back=[r.argsort() for r in R]
def open_(x,most=12):
    got=[]                                      # (role, meaning), one after the other: whatever is there with most of its weight
    def rest(skip=None): return x-sum((B[k][R[r]] for i,(r,k) in enumerate(got) if i!=skip),torch.zeros(Q))
    while len(got)<most:
        y=rest(); z=torch.stack([y[b] for b in back])@U.T; z[:, :]=z; w=int(z.argmax()); r,k=w//V,w%V
        if float(z[r,k]/n[k])<.5 or (r,k) in got: break
        got.append((r,k))
        for i in range(len(got)): y=rest(i); b=got[i][0]; got[i]=(b,int((n**2-2*B@y[back[b]]).argmin()))
    for _ in range(4):
        old=list(got)
        for i in range(len(got)): y=rest(i); b=got[i][0]; got[i]=(b,int((n**2-2*B@y[back[b]]).argmin()))
        if old==got: break
    return sorted(got)
for m in (2,3,4,6,8):
    line=[]
    for blur in (0.,.25,.5):
        ok=0; N=60
        for _ in range(N):
            roles=torch.randperm(11)[:m].tolist(); k=torch.randint(V,(m,)).tolist(); x=sum(B[i][R[r]] for r,i in zip(roles,k)); e=torch.randn(Q); ok+=open_(x+e/e.norm()*blur)==sorted(zip(roles,k))
        line.append(round(ok/N,2))
    print(m,"parts, which of 11 roles not told: all right at blur 0 / .25 / .5",line,flush=True)
# how like each other are clauses that share parts: can they still be compared
k=torch.randint(V,(200,3)); f=lambda k:sum(B[k[:,r]][:,R[r]] for r in range(3)); c=torch.nn.functional.cosine_similarity
a=f(k); o=k.clone(); o[:,2]=torch.randint(V,(200,)); w=k[:,[2,1,0]]; print("alike: one part of three different",round(float(c(a,f(o)).mean()),2),"| who and whom exchanged",round(float(c(a,f(w)).mean()),2),"| nothing shared",round(float(c(a,f(torch.randint(V,(200,3)))).mean()),2),"| exchanged, when only added up",round(float(c(B[k].sum(1),B[w].sum(1)).mean()),2))
