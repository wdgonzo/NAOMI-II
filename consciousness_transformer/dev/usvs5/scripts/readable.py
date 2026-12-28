"""The readable space by itself: qualities and broad kinds, each made to speak for itself.   python scripts/readable.py [locked]
A meaning is 479 numbers: 250 qualities (those most is told of) and 229 broad kinds. "apart": the same dimensions with what they share taken out (symmetric whitening, Kessy et al. 2018: of all ways to do so the one that leaves each dimension
closest to its own meaning). Places tell and step; "apart" compares. Nothing else is needed: no folded facts, no hidden numbers.   -> tmp/readable.npz"""
import gzip, sys
from bench import *
bend = lambda P: np.sign(P) * np.abs(P) ** .5
def apart(X, U, soft=.4):
    X = X.copy()
    for p in "nvar": i = U.pos == p; X[i] -= X[i & U.met].mean(0)
    c = np.cov(X[U.met].T); c /= np.trace(c) / len(c); v, e = np.linalg.eigh(c); return unit(X @ (e @ np.diag((np.maximum(v, 0) + soft) ** -.5) @ e.T)).astype(np.float32)
def build(U, nq=250, nk=229):
    z = np.load(TMP / "kinds.npz"); K = .3 * z["hard"] + .7 * z["soft"]; K = K - K[U.met].mean(0); K = (K / K[U.met].std(0)).astype(np.float32)[:, :nk]; c = defaultdict(float)
    for (x, a), m in pickle.load(open(TMP / "seen.pkl", "rb"))[0].items(): c[a] += 1 if m[:2].sum() > 0 else .05
    j = np.sort(np.argsort([-c[a] for a in U.ax], kind="stable")[:nq]); return j, K, apart(np.hstack([bend(U.place[:, j]), bend(K)]), U), [U.names[k] for k in j] + [str(s) for s in z["names"][:nk]]
if __name__ == "__main__":
    U = USVS5(); part = "locked" if "locked" in sys.argv else "dev"; B = Bench(U, part); B.sets = {k: v for k, v in B.sets.items() if part == "locked" or k != "practice"}; print(part, {k: len(v) for k, v in B.sets.items()})
    for nq, nk in ((250, 229), (200, 100), (100, 60)):
        j, K, C, names = build(U, nq, nk); B.all(U.place[:, j], U.width[:, j], U.null[:, j], f"readable, {nq + nk} dimensions", (.01,), C)
        if nq == 250: np.savez_compressed(TMP / "readable.npz", meanings=np.array(U.S), names=np.array(names), place=np.hstack([U.place[:, j], K]).astype(np.float16), apart=np.round(C / np.abs(C).max(1, keepdims=True) * 127).astype(np.int8), width=U.width[:, j].astype(np.float16), null=np.packbits(U.null[:, j], 1)); print("kept:", [n for n in ("rich/poor", "expensive/cheap", "hot/cold", "slow/fast", "male/female", "good/bad", "safe/dangerous") if n in names])
    F = unit(np.hstack([U.B["facts"], U.B["web"] * 2])).astype(np.float32); B.all(U.place, U.width, U.null, "with all the facts", (.04 / 6,), F)
    # others: plain subtraction, their own way
    y = "/home/claude/sources/yard/"; get = {}
    from importlib import util
    class Up(pickle.Unpickler):
        def find_class(self, mod, n): return type(n, (), {"__setstate__": lambda s, d: s.__dict__.update(d if isinstance(d, dict) else {"st": d})}) if mod.startswith("gensim") else super().find_class(mod, n)
    w = Up(open(y + "w2v.model", "rb")).load().__dict__; W = {q: i for i, q in enumerate(w.get("index2word") or w.get("index_to_key"))}; A = np.load(y + "w2v.npy", mmap_mode="r"); get["word2vec, 300"] = lambda q: A[W[q]] if q in W else None
    G = {q: i for i, q in enumerate(pickle.load(open(y + "glove_words.pkl", "rb")))}; GA = np.load(y + "glove.vectors.npy", mmap_mode="r"); get["GloVe, 300"] = lambda q: GA[G[q]] if q in G else None; NB = {}
    for l in gzip.open(y + "numberbatch-en-19.08.txt.gz", "rt"):
        p = l.rstrip().split(" ")
        if len(p) > 10: NB[p[0]] = np.array(p[1:], np.float32)
    get["Numberbatch, 300"] = NB.get
    for nm, f in get.items():
        M = np.zeros((len(U.S), 300), np.float32)
        for i in set(np.flatnonzero(U.met)) | {i for Q in B.sets.values() for t in Q for i in t[1] + t[2]} | {i for a, b, _g in B.like.values() for i in (*a, *b)}:
            for l in sorted(U.N[U.S[i]].lemmas(), key=lambda l: -l.count()):
                v = next((v for v in (f(l.name()), f(l.name().lower()), f(l.name().lower().replace("_", "-"))) if v is not None), None)
                if v is not None: M[i] = v; break
        M = unit(M); o = []
        for k, Q in B.sets.items():
            rec = defaultdict(list); every = {i for t in Q for i in t[1] + t[2]}
            for sort in "nva":
                q_ = [t for t in Q if U.pos[t[1][0]] == sort]
                if not q_: continue
                pool = np.union1d(np.flatnonzero(U.met & (U.pos == sort)), [i for i in every if U.pos[i] == sort]).astype(int); wh = {int(p): n for n, p in enumerate(pool)}; Mp = M[pool]
                for q, x, yy in q_:
                    r = []
                    for v in (M[yy[0]] + M[x[1]] - M[x[0]], M[yy[0]]): s = Mp @ v; e = s[wh[yy[1]]]; s[[wh[i] for i in (*x, yy[0])]] = -np.inf; r.append(int((s > e + 1e-6).sum()) if e else 99999)
                    rec[q, yy].append(r)
            R = np.array([np.mean([[[a < 1, a < 5] for a in r] for r in v], 0) for v in rec.values()]).mean(0); o.append(f"{k} {R[0, 1]:.3f} ({R[1, 1]:.3f}) first {R[0, 0]:.3f}")
        print(f"{nm:40s} five (without): " + "  ".join(o) + " | like: " + " ".join(f"{spearmanr((M[a] * M[b]).sum(1), g)[0]:.3f}" for a, b, g in B.like.values()), flush=True)
