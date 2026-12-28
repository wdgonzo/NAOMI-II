"""USVS 5 as it is used.   python scripts/usvs5.py king            what is known of a meaning, with reasons
                                python scripts/usvs5.py king - man + woman
A meaning has, on each of some 330 qualities, a PLACE (0 the average of things, 1 a usual difference, nothing caps it), a WIDTH (how unsure it is) or NULL (does not apply); and what it is told to be and do (facts), folded.
Reckoning: a step from a to b is where they surely differ; c + (b - a) stays like c in all else and stands where the step leads."""
import json, pickle, sys
import numpy as np
from scipy import sparse
from build_axes import TMP, wordnet_as_named
unit = lambda A: A / np.maximum(np.linalg.norm(A, axis=-1, keepdims=True), 1e-9)

class USVS5:
    mix = dict(facts=1., web=4., kinds=1.); pull, unsure, sharp = .04, 2, 3
    def __init__(self):
        self.wn, self.N = wordnet_as_named(); self.S = sorted(self.N); self.at = {s: i for i, s in enumerate(self.S)}
        z = np.load(TMP / "space2.npz"); self.ax = list(z["ax"]); called = pickle.load(open(TMP / "seen.pkl", "rb")); self.reasons, self.names = called[1], [called[5][a] for a in self.ax]
        self.met = np.array([sum(l.count() for l in self.N[s].lemmas()) > 0 for s in self.S]); self.pos = np.array([s.rsplit(".", 2)[1].replace("s", "a") for s in self.S]); n = self.met & (self.pos == "n")
        mu, sd = z["mean"][n].mean(0), z["mean"][n].std(0); self.null = np.unpackbits(np.load(TMP / "relevant.npz")["null"], axis=1)[:, :len(self.ax)].astype(bool)
        self.place = np.where(self.null, 0, (z["mean"] - mu) / sd).astype(np.float32); self.width = (np.sqrt(z["var"]) / sd).astype(np.float32); self.own = z["own"]
        self.stand()
        f = np.load(TMP / "feat.npz"); T = sparse.load_npz(TMP / "table.npz"); F = json.load(open(TMP / "facts_of.json")); K = T[:, [i for i, q in enumerate(F) if q.startswith("kind:")]].tocsr(); r = np.sqrt(np.asarray(K.multiply(K).sum(1)).ravel())
        self.B = {"facts": f["U"], "web": f["G"], "kinds": (sparse.diags(1 / np.maximum(r, 1e-6)) @ K).tocsr()}
    def stand(self):
        """a word for a quality stands on it as far out as it is strong (strength.py): small, tiny, minuscule. The end word of the quality is the measure; nothing caps it"""
        r = pickle.load(open(TMP / "ax_R.pkl", "rb")); seen = pickle.load(open(TMP / "seen.pkl", "rb")); axis, st = seen[4], pickle.load(open(TMP / "strength.pkl", "rb")); col = {a: j for j, a in enumerate(self.ax)}
        s_ = lambda x: next((st[l.name().lower()] for l in sorted(self.N[self.S[x]].lemmas(), key=lambda l: -l.count()) if l.name().lower() in st), None)
        for x, q in enumerate(r["side"]):
            for k, v in q.items():
                a, sg = axis[k]; j = col.get(a)
                if j is None: continue
                e = r["end"][k][0 if v > 0 else 1]; m, t = s_(e), s_(x); self.null[x, j] = False
                self.place[x, j] = (1 if v > 0 else -1) * sg * 3. * (np.exp(.35 * (t - m)) if m is not None and t is not None else 1.); self.width[x, j] = min(self.width[x, j], 1.)
    def ids(self, w, pos=None):
        """the meanings of a word, the most met first"""
        if w in self.at: return [self.at[w]]
        f = lambda s: sum(l.count() for l in s.lemmas() if l.name().lower() == w.lower()); q = self.wn.synsets(w, pos); return [self.at[s.name()] for s in sorted(q, key=lambda s: -f(s))]
    def like(self, i, J=None):
        """how alike what two meanings are and do is, from the facts they share"""
        out = 0
        for k, v in self.mix.items():
            M = self.B[k]; a = M[i]; m = M if J is None else M[J]; out = out + v * (np.asarray((a @ m.T).todense()) if sparse.issparse(M) else a @ m.T)
        return out / sum(self.mix.values())
    def step(self, a, b):
        """(difference, say) of b against a on each quality: a say near 1 where they surely differ, 0 where one of them has null"""
        d = self.place[b] - self.place[a]; s = self.width[a] ** 2 + self.width[b] ** 2; r = (d * d / (d * d + self.unsure ** 2 * s)) ** self.sharp; return d, r * ~(self.null[a] | self.null[b])
    def add(self, c, d, r, pool):
        """how well each of the pool is c moved by the step"""
        return sum(self.mix.values()) * self.like([c], pool)[0] - self.pull * (((self.place[pool] - self.place[c] - d) ** 2) @ r)
    def sum(self, c, a, b, pool=None, top=5):
        pool = np.flatnonzero(self.met & (self.pos == self.pos[c])) if pool is None else pool; pool = pool[~np.isin(pool, [a, b, c])]; d, r = self.step(a, b); s = self.add(c, d, r, pool); return [self.S[pool[i]] for i in np.argsort(-s)[:top]], [(self.names[j], round(float(d[j]), 1)) for j in np.argsort(-r * abs(d))[:3] if r[j] > .1]
    def alter(self, i, j, much):
        """a modifier: the place on a quality made more or less of (very, slightly: times; the other end: a negative)"""
        p = self.place[i].copy(); p[j] *= much; return p
    def why(self, i, j):
        return self.reasons.get((i, self.ax[j]), [])
if __name__ == "__main__":
    U = USVS5(); q = [w for w in sys.argv[1:] if w not in "+-"]
    if len(q) == 3: c, a, b = (U.ids(w)[0] for w in q); print(*U.sum(c, a, b), sep="\n   by ")
    for w in q if len(q) != 3 else ():
        i = U.ids(w)[0]; print(U.S[i], "-", U.N[U.S[i]].definition())
        for j in sorted(range(len(U.ax)), key=lambda j: -abs(U.place[i, j]) * U.own[i, j])[:10]:
            lo, hi = U.names[j].split("/")[::-1]; print(f"  {(hi if U.place[i, j] > 0 else lo):18s} {abs(U.place[i, j]):5.1f} ± {U.width[i, j]:.1f}   " + "; ".join(r for _s, _v, _n, r in U.why(i, j)[:2]))
        print("  does not apply:", ", ".join(U.names[j] for j in np.flatnonzero(U.null[i])[:12]), "...", int(U.null[i].sum()), "in all")
