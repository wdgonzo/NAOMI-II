import sys,torch,numpy as np
sys.path.insert(0,'scripts')
from talk import Talk
t=Talk(); S=t.near.small; A=t.axes; K=len(A)
idx={}
for i,(w,p,_) in enumerate(t.small): idx.setdefault(w,i)
W=[w for w in "or if will may can must more than too very not but no again less had was whether n't".split() if w in idx]
M=torch.stack([S[idx[w]] for w in W]); 
print('cos'); 
c=torch.nn.functional.cosine_similarity(M[:,None],M[None],dim=-1); D=torch.cdist(M,M)
for i,w in enumerate(W):
    o=sorted([(round(float(c[i,j]),2),round(float(D[i,j]),2),W[j]) for j in range(len(W)) if j!=i],reverse=True)[:3]; print(w,o)
# who of two
t.new(); tr=t.read("Anna has two apples."); Dd,nodes,tt,names,rows,n=t.laid_out(tr)
print([(int(k),v.lemma,v.kind) for k,v in names.items()])
print('sizes', 'small',float((S**2).sum(1).mean()),'big',float((t.near.big**2).sum(1).mean()))
# how visible in what net.read sees: full view and relative to change of a content word
def q(s):
    t.new(); 
    for x in s[0]: t.hear(x)
    t.hear(s[1]); r=t.reply(); return r, (t.last or {}).get('tag')
P=[
 (["Anna is happy."],"Is Anna happy?"),(["Anna is not happy."],"Is Anna happy?"),
 (["Anna or Ben has the ball."],"Does Anna have the ball?"),(["Anna and Ben have the ball."],"Does Anna have the ball?"),
 (["If Ben is kind, Anna is happy."],"Is Anna happy?"),(["If Ben is kind, Anna is happy.","Ben is kind."],"Is Anna happy?"),
 (["Only Anna has a ball."],"Does Ben have a ball?"),(["Anna has a ball."],"Does Ben have a ball?"),
 (["Everyone except Anna is happy."],"Is Anna happy?"),(["Everyone except Anna is happy."],"Is Ben happy?"),(["Everyone is happy."],"Is Ben happy?"),
 (["Anna will visit Ben."],"Did Anna visit Ben?"),(["Anna visited Ben."],"Did Anna visit Ben?"),(["Anna will visit Ben."],"Will Anna visit Ben?"),
 (["The soup was hot."],"Is the soup hot?"),(["The soup is hot."],"Is the soup hot?"),
 (["Anna can swim."],"Is Anna swimming?"),(["Anna can swim."],"Can Anna swim?"),(["Anna is swimming."],"Can Anna swim?"),
 (["Anna is taller than Ben."],"Is Anna taller than Ben?"),(["Anna is taller than Ben."],"Is Ben taller than Anna?"),(["Anna is taller than Ben."],"Is Ben shorter than Anna?"),(["Anna is taller than Ben."],"Who is taller?"),
 (["Anna has a red ball.","Ben has the same ball."],"What color is Ben's ball?"),
 (["Anna has a red ball.","Ben has a ball too."],"Does Ben have a ball?"),(["The soup is too hot."],"Is the soup hot?"),
 (["Anna has two apples."],"How many apples does Anna have?"),(["Anna has two apples.","Anna gets one apple."],"How many apples does Anna have?"),(["Anna has two apples."],"Does Anna have three apples?"),
 (["Anna is not happy."],"Is Anna sad?"),(["The door is not open."],"Is the door closed?"),
]
for p in P:
    try: print(p, '->', q(p))
    except Exception as e: print(p,'ERR',repr(e)[:200])
