# by itself on the exam-like talks: where it stands at the end, and the first step that went wrong
import sys,gzip,pickle,torch,collections
sys.path[:0]=["src","scripts"]
import train_rethink as T
from naomi.rethink import *
N=["NOTHING","LOOK","WRITE","NAME","TAKE","ADD","APART","DROP","OPEN","KEEP","CORRECT"]
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); pack.pop("beside"); c=T.Lessons(pack,"cpu"); net=T.load(sys.argv[1]); torch.manual_seed(0)
end=collections.Counter(); wrong=collections.Counter(); harm=collections.Counter(); conf=collections.defaultdict(list); wr=collections.Counter(); same=0; tot=0
for q in range(4):
    ids=c.some(64); b=T.heard(c.train,ids); goal={k:v[ids.numpy()] for k,v in c.goals.items()}; g=begin(b,c.space); firsterr={}
    for r in range(30):
        if g.ended.all(): break
        with torch.no_grad(): ch=net.look(g,c.space)
        good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(ch.b,ch.i)); deed,to,e=net.choose(ch); near=c.space.near(ch.made)[0]
        ok=torch.gather(good,1,deed[:,None])[:,0].clone()
        ok&=~((deed==LOOK)&(to!=look)); ad=deed==ADD
        if ad.any(): ok[ad]&=news[ad].gather(1,to[ad][:,None])[:,0]
        bw=(deed==WRITE)&good[:,WRITE]&(near!=point); ok&=~bw; ok|=~known
        for k in range(len(ch.b)):
            t=int(ch.b[k]); 
            if not ok[k] and t not in firsterr:
                R="/".join(N[x] for x in torch.nonzero(good[k])[:,0].tolist()); firsterr[t]=(R+(" (other place)" if deed[k]==LOOK and good[k,LOOK] else " (other word)" if bw[k] else ""),"did "+N[int(deed[k])]); conf[firsterr[t]].append(float(ch.deed[k].max().exp()))
                if bw[k]: wr[(int(point[k]),int(near[k]))]+=1
        for t in torch.nonzero(e&~g.ended)[:,0].tolist():
            if not ready[t] and t not in firsterr: firsterr[t]=("not ready","ended")
        if r==29:
            for t in torch.nonzero(~g.ended)[:,0].tolist():
                k=ch.b==t; end[("nobody moves" if (deed[k]==0).all() else "moves on")+(", and the reply is right" if ready[t] else "")]+=1
        g=act(g,ch.b,ch.i,deed,to,ch.made,e,ch.note)
    tot+=64; wrong.update(firsterr.values())
print("talks",tot,"first thing that went wrong in",sum(wrong.values()))
for (a,b_),n in wrong.most_common(16): print(f"  {n:4d} should {a:28s} {b_:14s} sure {sum(conf[(a,b_)])/max(1,len(conf[(a,b_)])):.2f}")
print("not ended after 30:",dict(end)); print(wr.most_common(5))
