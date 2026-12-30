# Closed-form (ridge) reading of yes/no from: how the slots compare (given to it), what it keeps in mind after reading, and what it is about to say
import torch,pickle,gzip,collections
import train_clause as X; from naomi.clause import *; from clauses import CODES
torch.set_num_threads(2)
C=X.ready(pickle.load(gzip.open("/tmp/ready2.gz","rb")),"cpu"); A=C[0]; net=X.load("runs/clause_2026-12-30/clause_best.pt"); near=A.c.space.near
W=pickle.load(gzip.open("/mnt/user-data/uploads/maker2.gz","rb")); K=W["kinds"]; tk=W["train kinds"]; S=W["plain"]["words"]["senses"]; del W
Y,N=near.big[S.index("yes.n.01")].float(),near.big[S.index("no.a.01")].float(); P=torch.linalg.pinv(torch.stack([Y,N],1)).T
def feats(D,ids):
    mix=torch.randperm(CODES); aim=D.folded(2,ids,mix)[0][:,0,:SLOTS,0,52:]@P; v,k=aim.max(-1).values.max(1); ok=(v>.8)&D.fine[ids]; y=(aim[torch.arange(len(ids)),k,1]>aim[torch.arange(len(ids)),k,0]).float()
    q,x,src,on,q1,x1=X.reading(D,ids,mix); s=net.start(q,q1); raw=torch.zeros(len(ids),0); f=[]
    for _ in range(2):
        for j in range(x.shape[1]): s=net.read(s,x[:,j],src[:,j],on[:,j],x1[:,j])
    last=[]                                                      # how the slots of the last three clauses read compare with the question's
    n=on.sum(1)
    for back in (1,2,3):
        i=(n-back).clamp(min=0); last.append(alike(x[torch.arange(len(ids)),i],q)*(n>=back)[:,None])
    h=net.think(torch.cat([s.mind,net.view(s.kept),s.asks,alike(s.asked,s.kept)],1)); r=net.say(s).clause[torch.arange(len(ids)),k,0,52:]@P
    return torch.cat(last,1)[ok],s.mind[ok],h[ok],y[ok],((r[:,1]-r[:,0])[ok]),ids[ok]
def ridge(a,y,b,l=30.):
    m,sd=a.mean(0),a.std(0)+1e-3; a,b=[torch.cat([(z-m)/sd,torch.ones(len(z),1)],1) for z in (a,b)]; w=torch.linalg.solve(a.T@a+l*torch.eye(a.shape[1]),a.T@(y*2-1)); return b@w
with torch.no_grad():
    tr=[]
    pick={k:[] for k in ("elsewhere","time","change","pronouns","two_facts")}
    for i,z in enumerate(tk.tolist() if hasattr(tk,"tolist") else tk):
        k=str(K[z]) 
        if k in pick and len(pick[k])<2400: pick[k].append(i)
    ids=torch.tensor(sum(pick.values(),[])); kn={i:k for k,v in pick.items() for i in v}
    for lo in range(0,len(ids),300): tr.append(feats(A.train,ids[lo:lo+300]))
    tr=[torch.cat(z) for z in zip(*tr)]
    D,talks=A.tests["new words"]; te=[]; want=torch.tensor([i for i,t in enumerate(talks) if t[0] in pick])
    for lo in range(0,len(want),300): te.append(feats(D,want[lo:lo+300]))
    te=[torch.cat(z) for z in zip(*te)]
print("practice",len(tr[3]),"exam",len(te[3]),"share no",round(float(te[3].mean()),2))
g=te[3]>.5
for k in pick:
    m=torch.tensor([talks[int(i)][0]==k for i in te[5]]); 
    if m.sum()<8: continue
    t=torch.tensor([kn[int(i)]==k for i in tr[5]]); acc=lambda z:round(float(((z>0)==g[m]).float().mean()),2)
    print(k,int(m.sum()),"| read off how the slots compare",acc(ridge(tr[0][t],tr[3][t],te[0][m])),"| off its mind after reading",acc(ridge(tr[1][t],tr[3][t],te[1][m])),"| off what it is about to say",acc(ridge(tr[2][t],tr[3][t],te[2][m])),"| what it says",acc(te[4][m]),"decided",round(float((te[4][m].abs()>.3).float().mean()),2),flush=True)
