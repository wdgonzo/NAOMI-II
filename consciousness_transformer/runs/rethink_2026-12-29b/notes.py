import sys,gzip,pickle,torch
sys.path[:0]=["src","scripts"]
import train_rethink as T
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu"); P=T.Lessons(be,"cpu",A.space.near); net=T.load(sys.argv[1])
for notes in (True,False):
    for c in (A,P):
        for k,(d,t) in c.tests.items():
            if "opp" in k: continue
            torch.manual_seed(0); r=T.score(net,d,t,c.space,limit=60,most=160,notes=notes)[0]; print("notes" if notes else "no notes",k,{x:r[x] for x in ("right","both","never ends","rounds")},flush=True)
