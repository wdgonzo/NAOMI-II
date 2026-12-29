# blind jumps in talks: how many steps along links (up, down, the same word or person elsewhere) lie between, and how many places are as near
import sys,gzip,pickle,torch,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T
from naomi.rethink import *
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); pack.pop("beside"); c=T.Lessons(pack,"cpu"); torch.manual_seed(0)
S=collections.Counter(); near=collections.defaultdict(list); first=collections.Counter(); n=0
for q in range(6):
    ids=c.some(64); b=T.heard(c.train,ids); goal={k:v[ids.numpy()] for k,v in c.goals.items()}; g=begin(b,c.space)
    for r in range(40):
        if g.ended.all(): break
        cb,ci=torch.nonzero(g.piece&~g.ended[:,None],as_tuple=True); good,look,news,point,known,ready=T.lesson(g,c,goal,b.row,(cb,ci)); cl=T.called(g,c,b.row).numpy()
        for k in torch.nonzero(known&good[:,LOOK])[:,0].tolist():
            t,i,z=int(cb[k]),int(ci[k]),int(look[k]); a=int(g.at[t,i]); up=g.up[t].numpy(); m=np.nonzero(((g.layer[t]>=0)&~g.piece[t]).numpy())[0]
            if a<0 or a==z or up[a]==z or up[z]==a or cl[t,a]==cl[t,z] or g.piece[t,a]: continue
            n+=1; seen={a:0}; line=[a]
            for x in line:
                for y in m:
                    if int(y) not in seen and (up[x]==y or up[y]==x or cl[t,x]==cl[t,y]): seen[int(y)]=seen[x]+1; line.append(int(y))
            d=seen.get(z,99); S[d]+=1
            if d<99: near[d].append(sum(v<=d for v in seen.values())/len(m))
        dd,tt=T.taught_deed(good,look,news,0.0); g=act(g,cb,ci,dd,tt,c.point(point),ready)
print("blind jumps",n); 
for d,v in sorted(S.items()): print("  steps","not connected" if d==99 else d,round(v/n,2),"share of memory within that reach",round(float(np.mean(near[d])),2) if d<99 else "")
