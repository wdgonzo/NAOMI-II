"""One file with all that the finished space is.   python scripts/save_usvs5.py OUT.npz   (reasons go beside it)"""
import sys
from usvs5 import *
U = USVS5(); out = sys.argv[1]
np.savez_compressed(out, meanings=np.array(U.S), qualities=np.array(U.names), place=U.place.astype(np.float16), width=U.width.astype(np.float16), null=np.packbits(U.null, axis=1), own=np.packbits(U.own, axis=1), facts=U.B["facts"].astype(np.float16), web=U.B["web"].astype(np.float16),
    sources="WordNet 3.0; Princeton gloss corpus; Wiktionary via wiktextract (CC BY-SA); ConceptNet 5.7 (CC BY-SA 4.0); AscentKB (CC BY 4.0); Visual Genome (CC BY 4.0); GenericsKB (CC BY 4.0); Simple Wikipedia (CC BY-SA); Glasgow norms (CC BY 4.0); FineWeb (ODC-By; word strengths only)")
print(len(U.S), "meanings,", len(U.names), "qualities; null", round(float(U.null.mean()), 2))
pool = np.flatnonzero(U.met & (U.pos == "n"))
for c, a, b in (("king", "man", "woman"), ("uncle", "man", "woman"), ("stallion", "man", "woman"), ("waiter", "man", "woman"), ("actor", "man", "woman"), ("dog", "cat", "kitten")): i, j, k = (U.ids(w, "n")[0] for w in (c, a, b)); r, by = U.sum(i, j, k); print(c, "-", a, "+", b, "=", [x.split(".")[0] for x in r], "by", by[:2])
