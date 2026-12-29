# does any piece ever look at a place that is not there? an untrained mind, choosing at random, with talks left out as in training
import sys,gzip,pickle,torch
sys.path[:0]=["src","scripts"]
import train_rethink as T
from naomi.rethink import *
from dataclasses import replace
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu",None,6000); P=T.Lessons(be,"cpu",A.space.near,6000)
torch.manual_seed(0); net=Rethinker(729,52,64); bad=nolink=n=out=0; why={}
for q in range(int(sys.argv[1])):
    c=(A,P)[q%2]; ids=c.some(64); b=T.heard(c.train,ids); goal={k:v[ids.numpy()] for k,v in c.goals.items()}; g=begin(b,c.space)
    if q%4>1:
        g=T.right_one(b,c,goal)
        for _ in range(2): g=T.damage(g,c,torch.rand(64)**2)
    stood=[]
    for r in range(16):
        if g.ended.all(): break
        with torch.no_grad(): ch=net.look(g,c.space)
        good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(ch.b,ch.i)); dd,tt=T.taught_deed(good,look,news,0.1); own,oto,_=net.choose(ch,None,torch.ones(64,dtype=torch.bool)); m=(torch.rand(64)<.5)[ch.b]
        none=(ch.look<-1e3).all(1)|((ch.look.exp()>0).sum(1)>g.up.shape[1]-1); far=linked(g)[ch.b,g.at[ch.b,ch.i].clamp(min=0)]; none=(far>0).sum(1)==0; nolink+=int(none.sum())
        for k in torch.nonzero(none)[:,0].tolist():
            t,s=int(ch.b[k]),int(g.at[ch.b[k],ch.i[k]]); w="spot -1" if s<0 else "spot not real" if g.layer[t,s]<0 else "home alone" if g.layer[t,s]==2 and g.up[t,s]<0 else f"layer {int(g.layer[t,s])}, homes {int(((g.layer[t]==T.ASKED)&(g.up[t]<0)).sum())}"; why[w]=why.get(w,0)+1
        g=act(g,ch.b,ch.i,torch.where(m,own,dd),torch.where(m,oto,tt),torch.where(m[:,None],ch.made,c.point(point)),ready,ch.note)
        mu=outgrown(g,260,150000)&~g.ended
        if mu.any(): out+=int(mu.sum()); g=without(g,mu); g=replace(g,ended=g.ended|mu)
        p=g.piece; at=g.at; n+=int(p.sum()); wrong=p&((at>=g.up.shape[1])|(at<0)|(g.layer.gather(1,at.clamp(0,g.up.shape[1]-1))<0)); bad+=int(wrong.sum())
        if wrong.any(): g=replace(g,at=torch.where(wrong,torch.arange(g.up.shape[1])[None],g.at))
print("pieces looked over",n,"looking at nothing",bad,"no link from where it stands",nolink,why,"talks left out",out)
