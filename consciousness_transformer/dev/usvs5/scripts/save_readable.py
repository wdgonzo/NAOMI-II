"""What the mind reads: every meaning as places on all qualities and broad kinds, null where nothing applies.   python scripts/save_readable.py OUT.npz
place: 0 the average, 1 a usual difference; a word that describes is null on all but what it is told to be. near: the same dimensions, each made to speak for itself, for telling how alike two meanings are."""
import sys
from readable import *
U = USVS5(); j, K, C, names = build(U, len(U.ax), 229); seen = pickle.load(open(TMP / "seen.pkl", "rb"))[0]; told = np.zeros((len(U.S), len(U.ax)), bool); col = {a: k for k, a in enumerate(U.ax)}
for (x, a), m in seen.items():
    if a in col and m[:4].sum() > 0: told[x, col[a]] = True
P = np.where(U.null, 0, U.place); d = U.pos == "a"; d |= U.pos == "r"; P[d] = np.where(told[d], P[d], 0); z = np.load(TMP / "kinds.npz")
np.savez_compressed(sys.argv[1], meanings=np.array(U.S), names=np.array(names), place=np.hstack([P, K]).astype(np.float16), near=np.round(C / np.abs(C).max(1, keepdims=True) * 127).astype(np.int8), kind=np.packbits(z["hard"][:, :229].astype(bool), axis=1), qualities=len(U.ax)); print(len(names), "dimensions")
