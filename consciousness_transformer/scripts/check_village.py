"""Questions about a text that lies in storage (data/talks/village_en.txt, invented): python scripts/check_village.py [NET]"""
import sys
import time

import talk as K

t=K.Talk(*sys.argv[1:2]); a=time.time(); print(t.store(open(K.ROOT / "data" / "talks" / "village_en.txt").read().replace("\n"," ")),"sentences",round(time.time()-a),"s")
Q=[("Who is Marcus Vale?","he is a baker"),("Where does Marcus Vale live?","he lives in the old mill"),("What does Elena Voss have?","she has a red bicycle"),("What color is Elena Voss's bicycle?","elena voss's bicycle is red"),("Does Tobias Renn like dogs?","no he does not like dogs"),("What does Elena Voss like?","she likes cats"),("Who broke the bridge?","a storm broke the bridge"),("Who broke the window?","oskar hahn broke the window"),("Is the bridge broken?","yes the bridge is broken"),("Where is the library?","the library is in the castle"),("Who painted the school?","ada brook painted the school"),("Is Tobias Renn tired?","yes he is tired"),("Is Tobias Renn quiet?","yes he is quiet"),("Is Hugo Lind taller than Elena Voss?","yes hugo lind is taller than elena voss"),("Where is the lamp?","the lamp is in the kitchen"),("Is Clara Finch a teacher?","i do not know"),("Who is Finch?","she"),("What did Oskar Hahn buy?","he bought a lamp"),("How many horses does Tobias Renn have?","he has three horses"),("Is Elena Voss a doctor?","yes she is a doctor")]
n=0; w=lambda x:"".join(c for c in x.lower() if c.isalnum() or c in " '").split()
for q,r in Q:
    t.new(); t.hear(q); a=time.time()
    try: y=t.reply()
    except Exception as e: y=f"({type(e).__name__} {e})"
    ok=w(y)[:len(w(r))]==w(r); n+=ok; print("right" if ok else "WRONG",q,"->",y,t.last and t.last["thoughts"], t.last.get("went"),round(time.time()-a,1),"s")
print(n,"of",len(Q))
