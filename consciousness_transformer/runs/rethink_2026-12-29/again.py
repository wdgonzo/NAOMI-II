# on the exams: always its first choice; always drawn by how sure it is; drawn only for whoever is back where it was before
import sys,gzip,pickle,torch,time
sys.path[:0]=["src","scripts"]
import train_rethink as T
from naomi.rethink import *
import naomi.rethink as R
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu"); P=T.Lessons(be,"cpu",A.space.near); net=T.load(sys.argv[1]); most=int(sys.argv[2])
def key(g):
    m=g.piece; w=torch.rand(1,m.shape[1],generator=torch.Generator().manual_seed(5),dtype=torch.float64)
    x=(g.at+1).double()*1.37+(g.up+1).double()*7.77+g.rel.double()*31.1+g.how.double()*211.3+(g.who+1).double()*17.3+(g.point*1000).round().sum(-1).double()*.013
    return (x*w*m).sum(1)
def go(mode):
    def f(self,g,s,limit,taught=FIRST,draw=None,keep=False,notes=True,room=300):
        gen=torch.Generator().manual_seed(0); B=len(g.ended); rounds=torch.zeros(B,dtype=torch.long); seen=[]; back=torch.zeros(B,dtype=torch.bool); lost=torch.zeros(B,dtype=torch.bool)
        for _ in range(limit):
            if (g.ended|lost).all(): break
            k=key(g); now=torch.zeros(B,dtype=torch.bool)
            for z in seen: now|=(z-k).abs()<1e-6
            seen.append(k); back=now if mode=="where it was" else back|now
            c=self.look(g,s,taught); d,to,e=self.choose(c); d2,to2,_=self.choose(c,gen)
            use=torch.ones(B,dtype=torch.bool) if mode=="always drawn" else torch.zeros(B,dtype=torch.bool) if mode=="first choice" else back
            d,to=torch.where(use[c.b],d2,d),torch.where(use[c.b],to2,to); rounds+=~g.ended; g=act(g,c.b,c.i,d,to,c.made,e&~lost,c.note)
            much=outgrown(g,room,10**6)&~g.ended
            if much.any(): lost|=much; g=without(g,much)
        return g,rounds,[]
    return torch.no_grad()(f)
for mode in ("first choice","always drawn","where it was","from then on"):
    Rethinker.go=go(mode)
    for c in (A,P):
        for k,(d,t) in c.tests.items():
            if "opp" in k: continue
            r=T.score(net,d,t,c.space,limit=60,most=most)[0]; print(f"{mode:14s} {k:13s}",{x:r[x] for x in ("right","both","never ends","rounds")},flush=True)
