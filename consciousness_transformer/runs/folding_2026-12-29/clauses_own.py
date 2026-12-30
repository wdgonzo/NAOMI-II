# the reply, clause by clause: where is what fills each slot, and is that settled by the question's clause and the statement's clause alone?
import sys,gzip,pickle,torch,collections,numpy as np
sys.path[:0]=["src","scripts"]
import train_rethink as T, repair
from naomi.rethink import *
from naomi.mind import RELATIONS
from naomi.thinker import ASKED
vocab=collections.Counter()
pack=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); be=pack.pop("beside"); A=T.Lessons(pack,"cpu",None,12000); P=T.Lessons(be,"cpu",A.space.near,12000)
F,V=len(A.space.near.forms),len(A.space.near.big)
CORE={"SUBJECT","OBJECT","INDIRECT_OBJECT"}
def tree(say,up,rel,nodes):
    kids=collections.defaultdict(list)
    for x in nodes:
        if up[x]>=0: kids[up[x]].append(x)
    sig={}
    def go(x):
        s=(int(say[x]),tuple(sorted((int(rel[k]),go(k)) for k in kids[x]))); sig[x]=s; return s
    tops=[x for x in nodes if up[x]<0]
    for x in tops: go(x)
    return kids,sig,tops
def clauses(kids,tops,rel):          # the heads that bear a clause: every top, and whatever has somebody or something doing it
    out=[]; st=list(tops)
    while st:
        x=st.pop()
        if x in tops or any(RELATIONS[rel[k]-1] in CORE for k in kids[x]): out.append(x)
        st+=kids[x]
    return out
def depth(x,kids,heads,d=1): return max([d]+[depth(k,kids,heads,d+(k in heads)) for k in kids[x]])
for nm,c in (("talks",A),):
    G=c.goals; src=collections.Counter(); size=collections.Counter(); deep=collections.Counter(); inner=collections.Counter(); per=collections.defaultdict(collections.Counter); data=[]; mem=collections.Counter(); own=collections.Counter()
    fine=np.nonzero(G["fine"])[0]
    for lo in range(0,len(fine),256):
        ids=torch.from_numpy(fine[lo:lo+256]); b=T.before(T.heard(c.train,ids),G["lit"][ids]); g=begin(b,c.space,1); cl=T.called(g,c,b.row); th,into=T.things(g,c,cl); L=g.layer.numpy(); th,into,up,rel=th.numpy(),into.numpy(),g.up.numpy(),g.rel.numpy(); pc=g.piece.numpy()
        for j,t in enumerate(ids.tolist()):
            N=[x for x in range(L.shape[1]) if L[j,x]>=0 and not pc[j,x] and not into[j,x]]; Q=[x for x in N if L[j,x]==ASKED]; S=[x for x in N if L[j,x]!=ASKED]
            qk,qs,qt=tree(th[j],up[j],rel[j],Q); sk,ss,st=tree(th[j],up[j],rel[j],S); R=[y for y in range(G["say"].shape[1]) if G["say"][t,y]>=0]; rk,rs,rt=tree(G["say"][t],G["up"][t],G["rel"][t],R)
            for k_,tp in ((qk,qt),(sk,st)):
                for x in tp: mem[depth(x,k_,set(clauses(k_,tp,rel[j])))]+=1
            qh,sh=clauses(qk,qt,rel[j]),clauses(sk,st,rel[j]); rh=clauses(rk,rt,G["rel"][t]); deep[max(depth(x,rk,set(rh)) for x in rt)]+=1
            def slots(k_,s_,h,rl): return [("VERB",("w",s_[h][0]))]+[(RELATIONS[rl[k]-1],s_[k]) for k in k_[h]]
            qsl=[slots(qk,qs,h,rel[j]) for h in qh]; ssl=[slots(sk,ss,h,rel[j]) for h in sh]; allq={s for x in Q for s in (qs[x],("w",qs[x][0]))}; alls={s for x in S for s in (ss[x],("w",ss[x][0]))}
            first=min(rt)
            for h in rh:
                sl=slots(rk,rs,h,G["rel"][t]); size[len(sl)]+=1
                for r,f in sl:
                    if r!="VERB" and any(f==rs[x] for x in rh): w="a clause of its own, made first"
                    elif any((r,f) in z for z in qsl): w="the question's, same slot"
                    elif any((r,f) in z for z in ssl): w="the statement's, same slot"
                    elif f in allq: w="the question's, another place"
                    elif f in alls: w="the statement's, another place"
                    elif f[0]==repair.HOLE: w="blank"
                    else:
                        w="its own"; heads_={z[0] for z in allq|alls if not isinstance(z[0],str)}; W=f[1] if r=="VERB" else f[0]
                        own[(r,"the same thing, said with other small words (the, a, ...)" if r!="VERB" and W in heads_ else "a verb or word in view, in another form" if W<repair.BLEND and any(z<repair.BLEND and z//F==W//F for z in heads_) and W<V*F else "a small word (he, yes, is, not, ...)" if W>=V*F and W<repair.BLEND else "an object put together" if W>=repair.BLEND else "a word with a meaning that nobody said")]+=1; vocab[(r,W)]+=1
                    src[w]+=1; per[r][w]+=1
            # is it settled? the first clause of the reply, from how the question's top clause and the statement's stand to each other
            q=dict(qsl[0]) if qsl else {}; ok=[dict(z) for z in ssl]; s=max(ok,key=lambda z:sum(z.get(r)==f for r,f in q.items())) if ok else {}
            pat=tuple(sorted((r,"same" if q.get(r)==s.get(r) else "differs" if r in q and r in s else "only asked" if r in q else "only told") for r in {*q,*s})); small=tuple(sorted((r,f[1] if r=="VERB" else f[0] if not isinstance(f[0],str) else 0) for r,f in q.items() if isinstance(f[0],str) or f[0]>=len(c.space.near.big)*len(c.space.near.forms) and f[0]<repair.HOLE))
            r1=dict(slots(rk,rs,first,G["rel"][t])); plan=tuple(sorted((r,"q" if q.get(r)==f else "s" if s.get(r)==f else "own" if f[0] not in {z for z in ()} and f not in allq and f not in alls else "else") for r,f in r1.items())); data.append((pat,small,plan))
    n=sum(src.values()); print("==",nm,"replies",len(fine)); print("clauses inside clauses, in the reply",{k:round(v/len(fine),2) for k,v in sorted(deep.items())},"| in what is heard",{k:round(v/sum(mem.values()),2) for k,v in sorted(mem.items())}); print("slots to a clause",{k:round(v/sum(size.values()),2) for k,v in sorted(size.items())}); print("where a slot comes from",{k:round(v/n,3) for k,v in src.most_common()})
    for r,v in sorted(per.items(),key=lambda x:-sum(x[1].values()))[:7]: print("   ",r,sum(v.values()),{k:round(a/sum(v.values()),2) for k,a in v.most_common(5)})
    T_=sum(own.values()); m=collections.Counter()
    for (r,k),v in own.items(): m[k]+=v
    print("ITS OWN:",{k:round(v/T_,2) for k,v in m.most_common()}); w_=collections.Counter()
    for (r,x),v in vocab.items(): w_[x]+=v
    tot=sum(w_.values()); cum=np.cumsum([v for _x,v in w_.most_common()])/tot; print("different heads among them",len(w_),"| the 10 / 30 / 100 most usual cover",[round(float(cum[min(k,len(cum))-1]),2) for k in (10,30,100)])
