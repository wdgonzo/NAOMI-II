# where it is sent to look: how does that place lie to where it stands; and where the mind looks instead
import sys,gzip,pickle,torch,collections
sys.path[:0]=["src","scripts"]
import train_rethink as T
from naomi.rethink import *
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu"); P=T.Lessons(be,"cpu",A.space.near); net=T.load(sys.argv[1])
def lies(g,cl,t,i,a,z):
    if a<0: return "from nowhere"
    if z==i or a==z: return "itself"
    if int(g.up[t,a])==z: return "up"
    if int(g.up[t,z])==a: return "down"
    if int(g.up[t,a])>=0 and int(g.up[t,a])==int(g.up[t,z]): return "beside"
    if int(cl[t,a])==int(cl[t,z]): return "same word elsewhere"
    if int(g.turn[t,a])==int(g.turn[t,z]) and g.layer[t,z]==g.layer[t,a]: return "same sentence, far"
    return "another sentence, another word"
for nm,c in (("talks",A),("puzzles",P)):
    torch.manual_seed(0); D=collections.defaultdict(lambda:[0,0,0.0]); I=collections.Counter(); n=0
    for q in range(4):
        ids=c.some(64); b=T.heard(c.train,ids); goal={k:v[ids.numpy()] for k,v in c.goals.items()}; g=begin(b,c.space)
        for r in range(40):
            if g.ended.all(): break
            with torch.no_grad(): ch=net.look(g,c.space)
            good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(ch.b,ch.i)); cl=T.called(g,c,b.row); pick=ch.look.argmax(1)
            for k in torch.nonzero(known&good[:,LOOK])[:,0].tolist():
                t,i,z=int(ch.b[k]),int(ch.i[k]),int(look[k]); a=int(g.at[t,i]); s=lies(g,cl,t,i,a,z); p=int(pick[k]); D[s][0]+=1; D[s][1]+=p==z; D[s][2]+=float(ch.look[k,z].exp())
                if p!=z:
                    n+=1; I["same word, other place" if cl[t,p]==cl[t,z] else "same sentence as right" if g.turn[t,p]==g.turn[t,z] and g.layer[t,p]==g.layer[t,z] else "a piece of its own draft" if g.layer[t,p]==DRAFT else "another sentence"]+=1
            dd,tt=T.taught_deed(good,look,news,0.0); g=act(g,ch.b,ch.i,dd,tt,c.point(point),ready,ch.note)
    N=sum(x[0] for x in D.values()); print(nm,"looks",N,"right place",round(sum(x[1] for x in D.values())/N,2))
    for k,(m,o,p) in sorted(D.items(),key=lambda x:-x[1][0]): print(f"   {k:32s} {m/N:.2f} of looks, right {o/m:.2f}, sure of the right one {p/m:.2f}")
    print("   instead:",{k:round(v/n,2) for k,v in I.most_common()})
