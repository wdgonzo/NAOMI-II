import sys; sys.path.insert(0,'scripts')
from build_ranges import *
R=Ranges('/home/claude/sources')
n=Counter(); 
for x,q in R.says.items():
    for k in {k for k,_v,_t in q}: n[k]+=1
tot=sum(n.values()); v=[c for _k,c in n.most_common()]
print('scales never said of anything',len(R.end)-len(n),'| once or twice',sum(c<3 for c in v),'| 10+',sum(c>=10 for c in v),'| 100+',sum(c>=100 for c in v))
cum=np.cumsum(v)/tot; print('scales for 50/80/90/95/99% of all that is said:',[int((cum<q).sum()+1) for q in (.5,.8,.9,.95,.99)])
print('most used',[(R.name(k),c) for k,c in n.most_common(40)])
print('least used',[(R.name(k),c) for k,c in n.most_common()[-900:-880]])
# the same scale twice: both ends linked to each other in the wordnet (see also, or shared near words), side by side or crossed
def near(i):
    s=R.named[R.S[i]]; return {R.at[y.name()] for y in s.also_sees()+s.similar_tos()}
nb={i:near(i) for e in R.end for i in e}
tied=lambda i,j: i==j or j in nb[i] or i in nb[j]
by=defaultdict(set)
for k,(a,b) in enumerate(R.end):
    for i in {a,b}|{j for i in (a,b) for j in nb[i]}: by[i].add(k)
par=list(range(len(R.end)))
def root(k):
    while par[k]!=k: k=par[k]
    return k
j=0; ex=[]
for ks in by.values():
    for a in ks:
        for b in ks:
            if a<b:
                (p,q),(r,s)=R.end[a],R.end[b]
                if (tied(p,r) and tied(q,s)) or (tied(p,s) and tied(q,r)):
                    if root(a)!=root(b): par[root(a)]=root(b); ex.append((R.name(a),R.name(b)))
g=Counter(root(k) for k in range(len(R.end))); print('after joining those whose two ends are both tied:',len(g),'biggest',g.most_common(5)); print(ex[:30])
c=g.most_common(1)[0][0]; print([R.name(k) for k in range(len(R.end)) if root(k)==c][:40])
for f in ('mass','height'):
    m=R.measure[f]; b=[x for x in m if x in R.rate]; print(f,'largest value instead of the mean',linregress([max(m[x]) for x in b],[R.rate[x][1]['SIZE'][0] for x in b])[2:4])
