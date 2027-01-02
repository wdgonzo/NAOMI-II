import sys,torch,numpy as np,random
sys.path.insert(0,'scripts')
from pathlib import Path
from talk import Talk,ROOT
t=Talk(); big=t.near.big; n2=(big**2).sum(1)
L=np.load(ROOT/'runs/facts/wordnet.npz')['links']
print('kinds',np.unique(L[:,1],return_counts=True))
pr=[(a,b) for a,k,b in L.tolist() if k==3 and a<b]; print('opposite pairs',len(pr))
random.Random(0).shuffle(pr); pr=pr[:400]
top=[];hit1=[];hit10=[];one=[]
for a,b in pr:
    x,y=big[a],big[b]; d=(x-y)**2; top.append(float(d.max()/d.sum().clamp(min=1e-9))); 
    opp=(x*y<-1e-6); one.append(int(opp.sum()))
    # oracle for which dim: turn the one dim with hardest clash; else strongest dim of x
    i=int((x*y).argmin()); z=x.clone(); z[i]=-z[i]
    for z,h in ((z,hit1),(x-2*torch.where(opp,x,0*x),hit10)):
        s=n2-2*big@z; s[a]=1e9; h.append(int((s<s[b]).sum()))
q=lambda v:np.percentile(v,[25,50,75]).round(2).tolist()
print('share of difference on single biggest dim',q(top)); print('dims with opposite sign',q(one), 'none at all',np.mean(np.array(one)==0))
print('turn the one clashing dim (told which): opposite is nearest',np.mean(np.array(hit1)==0),'top10',np.mean(np.array(hit1)<10),' turn all clashing: ',np.mean(np.array(hit10)==0),np.mean(np.array(hit10)<10))
# from x alone: turn its strongest dim
h=[]
for a,b in pr:
    x=big[a]; z=x.clone(); i=int(x.abs().argmax()); z[i]=-z[i]; s=n2-2*big@z; s[a]=1e9; h.append(int((s<s[b]).sum()))
print('turn own strongest dim: nearest',np.mean(np.array(h)==0),'top10',np.mean(np.array(h)<10))
for w in ('happy.a.01','sad.a.01','open.a.01','tall.a.01','short.a.03'):
    print(w, w in t.senses)
# visibility
def last(s):
    t.new(); tr=t.read(s); D,*_=t.laid_out(tr)
    ids=torch.zeros(1,dtype=torch.long); o=D.objects(0,ids,torch.arange(t.C.CODES),lambda x,b:torch.ones_like(b,dtype=torch.bool))
    return o
net=t.net
def clause(s):
    o=last(s); tops=torch.nonzero(o.up<0)[:,0]; i=int(tops[-1]); x=torch.zeros(1,15,2,o.at.shape[-1]); x[0,0]=o.at[i]; 
    for j in torch.nonzero((o.up==i)&(o.rel>0))[:,0].tolist(): x[0,int(o.rel[j])]=o.at[j]
    return x
def dist(a,b):
    A,B=clause(a).float(),clause(b).float(); 
    return round(float((A-B).norm()),2),round(float((net.view(A)-net.view(B)).norm()),2)
try:
    for a,b in [("Anna is happy.","Anna is not happy."),("Anna is happy.","Anna is sad."),("Anna is happy.","Anna was happy."),("Anna is happy.","Only Anna is happy."),("Anna goes.","Anna will go."),("Anna goes.","Anna can go."),("The soup is hot.","The soup is too hot."),("Everyone is happy.","Everyone except Anna is happy."),("Anna or Ben is happy.","Anna and Ben are happy."),("Ben is sad.","If Anna is happy, Ben is sad."),("Anna has two apples.","Anna has three apples."),("Anna has the ball.","Anna has the same ball.")]:
        print(a,'|',b,'| raw, as the net sees it:',dist(a,b))
except Exception as e: import traceback; traceback.print_exc()
