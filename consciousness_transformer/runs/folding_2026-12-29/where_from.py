import sys,gzip,pickle,torch,collections
import train_rethink as T; from clauses import *
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu",None,6000); P=T.Lessons(be,"cpu",A.space.near,3000)
for nm,c in (("talks",A),("puzzles",P)):
    D=Clauses(c,c.goals,c.train,"cpu"); ids=torch.nonzero(D.fine)[:,0]; torch.manual_seed(1); ids=ids[torch.randperm(len(ids))[:600]]; mix=torch.randperm(CODES)
    Q,_=D.folded(0,ids,mix); S,n=D.folded(1,ids,mix); R,rn=D.folded(2,ids,mix); S=S*(n[...,1]==1)[...,None,None,None]
    X=torch.cat([Q,S],1)                       # B,C,ROLES,2,K
    whole=torch.einsum("bcrk,rkj->bcj",X[:,:,1:].sum(3),D.turn[1:])  # rest of the clause folded
    cnt=collections.Counter(); own=collections.Counter(); allr=0; ok_all=0; good=torch.ones(len(ids),dtype=bool)
    eq=lambda a,b:((a-b)**2).sum(-1)<1e-3
    b,k,r=torch.nonzero(R.abs().sum((3,4))>1e-6,as_tuple=True)
    for bb,kk,rr in zip(b.tolist(),k.tolist(),r.tolist()):
        for part,name in ((0,"head"),(1,"rest")):
            y=R[bb,kk,rr,part]
            if part==1 and (y**2).sum()<1e-6: cnt[name,"nothing"]+=1; continue
            q=eq(Q[bb,:,:,part],y); st=eq(S[bb,:,:,part],y); w=eq(whole[bb],y) if part else torch.zeros(1,dtype=bool)
            unb=(X[bb,:,:,1]@D.turn[1:].transpose(1,2)[:,None]) if False else None
            key=("same slot, question" if q[:,rr].any() else "same slot, statement" if st[:,rr].any() else "another slot" if q.any() or st.any() else "a whole clause" if w.any() else "own")
            cnt[name,key]+=1
    for name in ("head","rest"):
        t=sum(v for a,v in cnt.items() if a[0]==name); print(nm,name,t,{a[1]:round(v/t,3) for a,v in cnt.most_common() if a[0]==name})
    print("sentences",collections.Counter(D.start[ids,2].tolist()), "slots used",sorted(collections.Counter(r.tolist()).items()), "clauses read", collections.Counter((D.start[ids,0]+(n[...,1]==1).sum(1)).tolist()))
    # how many different own rests
    c2=collections.Counter()
    rows=D.rows[2]; g=collections.defaultdict(list); names=list(D.paths)
    for x in rows.tolist():
        if x[3]: g[x[0],x[1],x[2]].append((names[x[3]],x[8] if x[5]<0 else "who"))
    c2=collections.Counter(tuple(sorted(v,key=str)) for v in g.values()); t=sum(c2.values()); m=[v for _,v in c2.most_common()]
    print("rests: different",len(m),"top 10",round(sum(m[:10])/t,2),"top 100",round(sum(m[:100])/t,2))
