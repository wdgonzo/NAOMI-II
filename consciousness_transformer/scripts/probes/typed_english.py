import warnings, torch; warnings.filterwarnings('ignore'); torch.set_num_threads(1)
import train_write_loop as T
from naomi.write_loop import WriteLoop, Featurizer, SenseTable, think
from naomi.statements import ThoughtWeb, Operators
from naomi.reader import Reader
from naomi.tree import walk
u=T._sense_space(); fz=Featurizer(SenseTable(u,'real',7),T.RELATIONS); m,_=WriteLoop.load('runs/write_loop_2026-12-22/main_seed0.pt',u,'cpu'); R=Reader(use_encoder=False); ops=Operators(u)
def show(n): return f"{n.rel}:{n.token}"+(f"[{n.senses[0]}]" if n.senses else f"[{n.kind}]")+("("+", ".join(show(c) for c in n.children)+")" if n.children else "")
Q=[(["John eats a fish ."],"What does John eat ?","fish"),
(["Mary carries a basket ."],"What does Mary carry ?","basket"),
(["John eats a fish .","If someone eats a fish , they find a coin ."],"What does John find ?","coin"),
(["John carries a dog .","If someone carries an animal , they drop a hammer ."],"What does John drop ?","hammer"),
(["Peter carries a dog .","If someone carries an animal , they find a coin .","If someone finds a coin , they buy an apple ."],"What does Peter buy ?","apple"),
(["The fox stole a chicken .","The farmer chased the fox ."],"What did the fox steal ?","chicken"),
(["The old king gave his daughter a golden ring ."],"What did the king give his daughter ?","ring"),
(["The princess lost her ball in the well .","She was very sad ."],"What did the princess lose ?","ball")]
for facts,q,want in Q:
    w=ThoughtWeb(ops); miss=[]; T_=[]
    for f in facts:
        rr=R.read(f)
        if rr.tree is None: miss.append(f); continue
        w.add(rr.tree); T_.append(rr.tree)
    qt=R.read(q).tree
    if qt is None: print('Q unparsed',q); continue
    rules=sum(s.parts(ops) is not None for s in w.live())
    (r,)=think(m,[w],[qt],fz,retries=5)
    print(f"want {want!r} got {r.answer.token if r.answer else None!r} | rules seen {rules} wrote {len(r.written)} guess {r.guess} unparsed {miss}")
    print('   Q',show(qt.root)); [print('   F',show(t.root)) for t in T_]
