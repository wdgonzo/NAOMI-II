"""null: which qualities do not apply to a thing at all.   python scripts/relevant.py -> tmp/relevant.npz
A quality applies where it is spoken of. How often a kind's members are told of on an axis (either side), against how much is told of them at all, handed down the tree of kinds (a kind with few members leans on the one above).
Then what the thing itself is told of decides, if there is enough. Where a quality is spoken of clearly less than chance would have it, the place is null. Tested on facts that were hidden."""
import numpy as np, pickle, sys
from settle import *
Z = Space(); T = Z.E.sum(1); n, m = T.shape[1:]; told = np.minimum(T, 5).sum(0)                          # times told of, no fact more than five times a source
def level(told, kappa):
    all_ = told.sum(0) / told.sum(); up_t, up_n = told.copy(), told.sum(1); 
    for L in reversed(Z.lev[1:]): np.add.at(up_t, Z.par[L], up_t[L]); np.add.at(up_n, Z.par[L], up_n[L])
    rate = np.zeros((n, m), np.float32); rate[Z.lev[0]] = (up_t[Z.lev[0]] + kappa * all_) / (up_n[Z.lev[0]][:, None] + kappa)
    for L in Z.lev[1:]: rate[L] = (up_t[L] + kappa * rate[Z.par[L]]) / (up_n[L][:, None] + kappa)
    return np.log(rate / all_)
rng = np.random.default_rng(0); k = np.argwhere((T[0] + T[1] > 0) & (np.array([s.rsplit(".", 2)[1] == "n" for s in Z.S])[:, None])); h = k[rng.random(len(k)) < .1]; t2 = told.copy(); t2[h[:, 0], h[:, 1]] = 0
best = None
other = rng.permutation(h[:, 1])                                                                        # the same things with the quality of another: as common, but not theirs
for kap in (3, 10, 30, 100, 300):
    R = level(t2, kap); a, b = R[h[:, 0], h[:, 1]], R[h[:, 0], other]; q = float(np.mean(a > b) + .5 * np.mean(a == b)); print("lean", kap, "tells a hidden quality from another thing's:", round(q, 3))
    if best is None or q > best[0]: best = q, kap, a, b
q, kap, a, b = best; cut = np.quantile(a, .05); print("null below", round(float(cut), 2), "loses 5% of true ones, throws out", round(float(np.mean(b < cut)), 2), "of the others'")
R = level(told, kap); own = (Z.E[0].sum(0) + Z.E[1].sum(0)) > 0; null = (R < cut) & ~own; print("null share", round(float(null.mean()), 2)); np.savez_compressed(TMP / "relevant.npz", null=np.packbits(null, axis=1), rate=R.astype(np.float16))
for w in ("king.n.01", "poodle.n.01", "justice.n.01", "lake.n.01", "idea.n.01"):
    i = Z.at[w]; s = np.argsort(-R[i]); print(w, "speaks of", [Z.names[Z.ax[j]] for j in s[:7]], "| null", [Z.names[Z.ax[j]] for j in range(m) if null[i, j]][:7], "size", "null" if null[i, Z.col[Z.axis[1345][0]]] else "applies")
