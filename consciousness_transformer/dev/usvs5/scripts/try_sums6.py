"""king - man + woman along the axes: stay like the third word in all else, stand where the step between the first two leads.   python scripts/try_sums6.py"""
import itertools, json, pickle, random
from settle import *
from check_usvs5 import half
z2 = np.load(TMP / "space2.npz"); ft = np.load(TMP / "feat.npz"); ax, noun = list(z2["ax"]), z2["noun"]; wn, N = wordnet_as_named(); S = sorted(N); at = {s: i for i, s in enumerate(S)}; pos = {int(x): i for i, x in enumerate(noun)}
names = pickle.load(open(TMP / "seen.pkl", "rb"))[5]
met = np.array([S[x].rsplit('.', 2)[1] == 'n' and sum(l.count() for l in N[S[x]].lemmas()) > 0 for x in noun]); mu = z2["mean"][met].mean(0); sd = z2["mean"][met].std(0); Z = (z2["mean"] - mu) / sd                # 0 the average, 1 a usual difference
rl = np.load(TMP / "relevant.npz"); null = np.unpackbits(rl["null"], axis=1)[:, :Z.shape[1]].astype(bool); Z = np.where(null, 0, Z).astype(np.float32)      # what does not apply has no say
from scipy import sparse
T = sparse.load_npz(TMP / "table.npz"); F = json.load(open(TMP / "facts_of.json")); kd = np.flatnonzero([f.startswith("kind:") for f in F]); KI = T[:, kd].tocsr(); r = np.sqrt(np.asarray(KI.multiply(KI).sum(1)).ravel()); KI = sparse.diags(1 / np.maximum(r, 1e-6)) @ KI
B = {"facts": ft["U"], "web": ft["G"], "kinds": KI}
PL = np.sign(Z) * np.abs(Z) ** .5; B["places"] = (PL / np.maximum(np.linalg.norm(PL, axis=1, keepdims=True), 1e-6)).astype(np.float32)
def quest(P):
    g = defaultdict(list)
    for q, p in P: g[q].append(p)
    return [(q, tuple(pos[w] for w in x), tuple(pos[w] for w in y)) for q, v in g.items() for x in v for y in v if x != y and not set(x) & set(y)]
V = z2["var"] / sd ** 2
def sure(D, Sd, tau):
    """how much each quality has a say in a step: near 1 where the difference is large against its unsureness, near 0 where it is not"""
    t, k = tau; return (D * D / (D * D + (t * Sd) ** 2 + 1e-9)) ** k
class Sums:
    """all questions at once over one pool of things"""
    def __init__(self, Q, pool):
        self.Q, self.p = Q, np.flatnonzero(pool); at_ = np.full(len(noun), -1); at_[self.p] = np.arange(len(self.p)); self.at = at_
        c = [y[0] for _q, _x, y in Q]; self.L = {k: ((M[c] @ M[self.p].T).toarray() if sparse.issparse(M) else M[c] @ M[self.p].T).astype(np.float32) for k, M in B.items()}
        self.D0 = np.array([Z[x[1]] - Z[x[0]] for _q, x, _y in Q], np.float32); NB = np.array([null[x[0]] | null[x[1]] for _q, x, _y in Q]); self.S0 = NB * 9e3 + np.sqrt(np.array([V[x[1]] + V[x[0]] for _q, x, _y in Q], np.float32)); self.C = Z[c].astype(np.float32); self.Zp = Z[self.p].astype(np.float32); self.ban = np.array([[at_[w] for w in (*x, y[0])] for _q, x, y in Q]); self.t = np.array([at_[y[1]] for _q, _x, y in Q]); self.memo = {}
    def move(self, tau):
        if tau not in self.memo:
            r = sure(self.D0, self.S0, tau); g = self.C + self.D0            # where the step leads, on each quality
            self.memo[tau] = (r @ (self.Zp ** 2).T - 2 * (r * g) @ self.Zp.T + (r * g * g).sum(1, keepdims=True)).astype(np.float32)
        return self.memo[tau]
    def run(self, w, lam, tau):
        b = sum(v * self.L[k] for k, v in w.items() if v); g = []; n = np.arange(len(self.Q))[:, None]
        for s in (b - lam * self.move(tau), b.copy()):
            e = s[n[:, 0], self.t].copy(); s[n, self.ban] = -np.inf; g.append((s > e[:, None] + 1e-7).sum(1))
        return [(q[0], i < 5, j < 5, i < 1, j < 1, 1 / (1 + i), 1 / (1 + j)) for q, i, j in zip(self.Q, *g)]
f = lambda r: [round(float(np.mean([t[i] for t in r])), 3) for i in range(1, 7)]
if __name__ == "__main__":
    pr = quest([(q, p) for q, p in pickle.load(open(TMP / "practice.pkl", "rb"))]); random.Random(0).shuffle(pr); by = defaultdict(list); [by[q].append((q, x, y)) for q, x, y in pr]; pr = [t for v in by.values() for t in v[:40]]; allp = met.copy()
    for _q, x, y in pr: allp[[*x, *y]] = True
    A = Sums(pr, allp); print(len(pr), "practice questions"); [print("  alone by", k, f(A.run({k: 1.}, 0, (1, 1)))[3::2]) for k in B]
    best = dict(facts=1., web=1., kinds=.3, places=0.), .04, (2, 2); val = lambda b: f(A.run(*b))[4]; sc = val(best)
    for turn in range(3):
        for k, opts in (("web", (.3, .6, 1, 2, 4)), ("kinds", (0, .1, .3, .6, 1)), ("places", (0, .2, .5, 1, 2)), ("lam", (.003, .01, .02, .04, .07, .1, .15, .25)), ("tau", [(t, q) for t in (1, 2, 3, 4) for q in (1, 2, 3, 4)])):
            for o in opts:
                b = ({**best[0], k: o}, *best[1:]) if k in best[0] else (best[0], o, best[2]) if k == "lam" else (best[0], best[1], o); s = val(b)
                if s > sc + 1e-4: best, sc = b, s
        print("tuned", best, f(A.run(*best)), flush=True)
    J = json.load(open(ROOT / "data/usvs3/pairs_v5.json")); dev = [(q, tuple(at[w] for w in p)) for q, d in J["qualities"].items() for p in d["pairs"] if half(q, *p) == "dev"]; dev = [t for t in dev if all(S[x].rsplit('.', 2)[1] == 'n' for x in t[1])]; Q = quest(dev); pl = met.copy()
    for _q, x, y in Q: pl[[*x, *y]] = True
    O = Sums(Q, pl); r = O.run(*best); print("OPEN", len(Q), "five sum/alone, first sum/alone, rank sum/alone", f(r)); print({q: f([t for t in r if t[0] == q])[:2] for q in dict.fromkeys(t[0] for t in r)}); pickle.dump((best,), open(TMP / "sums6.pkl", "wb"))
    pp = defaultdict(list)
    for (q, x, y), t in zip(Q, r): pp[q, y].append((int(t[3]) - int(t[4]), int(t[1]) - int(t[2]), t[5] - t[6]))
    v = np.array([np.mean(z, 0) for z in pp.values()], float); bs = np.array([v[np.random.default_rng(i).integers(0, len(v), len(v))].mean(0) for i in range(2000)]); print("gain first / five / rank, 95 in 100 between", np.percentile(bs, [2.5, 50, 97.5], axis=0).round(3).T.tolist())
    for a, b, c in (("king", "man", "woman"), ("uncle", "man", "woman"), ("stallion", "man", "woman"), ("waiter", "man", "woman"), ("actor", "man", "woman"), ("dog", "cat", "kitten"), ("prince", "man", "woman")):
        i, j, k = (pos[at[w + ".n.01"]] for w in (a, b, c)); s = sum(v * np.asarray((M[[i]] @ M.T).todense() if sparse.issparse(M) else M[i] @ M.T).ravel() for q, v in best[0].items() for M in [B[q]]); d = Z[k] - Z[j]; r = sure(d, (null[k] | null[j]) * 9e3 + np.sqrt(V[k] + V[j]), best[2]); s = np.where(pl, s - best[1] * (((Z - Z[i] - d) ** 2) @ r), -9e9); d = d * r; s[[i, j, k]] = -9e9; print(a, "-", b, "+", c, [S[noun[t]].split(".")[0] for t in np.argsort(-s)[:5]], "by", [(names[ax[t]], round(float(d[t]), 1)) for t in np.argsort(-abs(d))[:4]])
