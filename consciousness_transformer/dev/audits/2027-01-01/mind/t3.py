import torch
from t1 import t,ask
keep={}
o=t.C.said
def said(net,*a,**k):
    r0=net.spoken
    def sp(s,*b):
        keep.setdefault('mind',s.mind.detach().clone()); return r0(s,*b)
    net.spoken=sp
    try: return o(net,*a,**k)
    finally: del net.spoken
t.C.said=said
def go(*l):
    keep.clear(); a=ask(*l)[0]; return a,keep['mind'][0]
T=[("The {} is in the garden.","Where is the {}?",("car","truck","idea")),("Bob has a {}.","What does Bob have?",("dog","puppy","hammer")),("Tom is {}.","Is Tom {}?",("happy","glad","tall")),
("Every nurse is {}. Rita is a nurse.","Is Rita {}?",("kind","nice","heavy")),("Bob {} the ball.","Who {} the ball?",("took","grabbed","painted")),("Anna went to the {}.","Where is Anna?",("shop","store","river")),
("Tom is a {}. Every {} is happy.","Is Tom happy?",("doctor","physician","farmer")),("The {} is old.","Is the {} new?",("house","home","spoon"))]
for a,q,w in T:
    R=[go(a.replace('{}',x),q.replace('{}',x)) for x in w]
    c=lambda i:float(torch.cosine_similarity(R[0][1],R[i][1],0))
    print(a,q,[ (x,r[0][0],r[0][1]) for x,r in zip(w,R)],'mind cos: synonym %.3f unrelated %.3f'%(c(1),c(2)),flush=True)
A=[("Bob has a car. Bob needs gas.","Does Bob have gas?"),("Bob has a car. Bob needs gas.","Does he have gas?"),("Bob has a car. Bob needs fuel.","Does Bob have fuel?"),("Bob has a car. Bob needs bread.","Does Bob have bread?"),("Bob has a car. Bob wants gas.","Does Bob have gas?"),("Tom has a car. Tom needs gas.","Does he have gas?")]
for x in A:
    r,m=go(*x); 
    if x is A[0]: m0=m
    print(x,r,'cos to first %.3f'%float(torch.cosine_similarity(m,m0,0)),flush=True)
