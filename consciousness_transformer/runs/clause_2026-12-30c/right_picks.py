# If every pick were right: does the right reply come out, exactly? (over a net with nothing learned, its own things put in where they have to be made)
import torch,pickle,gzip,collections
import train_clause as X; from clauses import CODES; from naomi.clause import *
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); S=pack["plain"]["words"]["senses"]; says=[S.index(x) for x in X.SAYS]; A=X.Talks(pack,"cpu",None,2000); P=X.Talks(be,"cpu",A.c.space.near,1000)
net=X.begun(A.c.space.near,says,A.c.space); mix=torch.randperm(CODES)
for nm,T in (("talks",A),("puzzles",P)):
    D=T.train; D.says=A.c.space.near.big[says].float(); ids=T.order[torch.randperm(len(T.order))[:500]]; ev=D.folded(3,ids,mix)[0][:,:,:SLOTS]; st,at=D.stands(ids,ev.shape[1]); tag=X.tags(D,ev[:,0],D.says)
    with torch.no_grad(): s=X.read(net,*X.reading(D,ids,mix)); src=net.say(s,tag).sources
    q=X.reading(D,ids,mix); src=torch.cat([torch.cat([q[1].flatten(1,2),q[5]],1).transpose(1,2),src[:,:,-1:]],2)      # as if it had kept everything it read
    inner=torch.zeros(len(ids),ev.shape[1],SLOTS,dtype=bool); b,c=(st>=0).nonzero(as_tuple=True); inner[b,st[b,c],at[b,c]]=True
    cl=((ev[:,:,0,0]**2).sum(-1)>1e-6).nonzero(); of,k=cl.T; p=X.right(net,ev[of,k],inner[of,k],src,of,tag); f=p["fits"]; wh=torch.where(f.any(-1),f.float().argmax(-1),src.shape[2]); y=net.put_together(src[of[p["n"]]],p["to"],wh,p["form"],p["answers"],p["tag"]); e=((y-ev[of,k][p["n"],p["slot"]])**2).sum((1,2)); g=~p["smaller"]
    print(nm,"slots",len(e),"worst error",float(e.max()),"| taken: meaning",round(float(f[g][:,0].any(-1).float().mean()),2),"what hangs",round(float(f[g][:,1].any(-1).float().mean()),2),"| smaller clause ordered",int(p["smaller"].sum()),"| yes/no goes with",int(p["answers"].sum()),"of tags",int((tag<2).sum()),"| form from the source",round(float((p["form"][g]==len(net.forms)).float().mean()),2))
    m=collections.Counter(); hang=(p["to"][:,1]**2).sum(-1)>1e-6; print("   things to make itself: meaning",int((~f[g][:,0].any(-1)).sum()),"what hangs",int((~f[g][:,1].any(-1)).sum()),"of",int(hang[g].sum()),"with anything hanging")
