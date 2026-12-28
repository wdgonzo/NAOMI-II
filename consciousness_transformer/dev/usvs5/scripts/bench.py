"""How much of the meaning the readable dimensions hold BY THEMSELVES: the same questions for any table of places.   from bench import Bench
sums: open half of our own pairs; BATS (Gladkova et al. 2016, CC BY 4.0), the relations that are a step on a quality, open half (hash of the pair); practice pairs. likeness: SimLex, SimVerb, MEN, open halves. Locked halves only by part="locked"."""
import glob, hashlib, json, pickle, random
from collections import defaultdict
from scipy.stats import spearmanr
from usvs5 import *
from check_usvs5 import half, FILE
QUAL = {"E07": "young", "E10": "male-female", "L09": "gradable", "L10": "binary", "E05": None}
class Bench:
    def __init__(self, U, part="dev"):
        self.U = U; at, wn = U.at, U.wn; J = json.loads(FILE.read_text()); self.part = part
        def quest(P, many=None): return [t for t in [(q, x, y) for q, x in P for q2, y in P if q == q2 and x != y and not set(x) & set(y)] if len({U.pos[i] for i in t[1] + t[2]}) == 1]
        self.sets = {}
        if part == "dev":
            pr = quest([(q, tuple(p)) for q, p in pickle.load(open(TMP / "practice.pkl", "rb"))]); random.Random(0).shuffle(pr); self.sets["practice"] = pr[:900]
            self.sets["ours"] = quest([(q, tuple(at[w] for w in p)) for q, d in J["qualities"].items() for p in d["pairs"] if half(q, *p) == "dev" and all(w in at for w in p)])
        B = []
        for f in glob.glob("/home/claude/sources/bats/x/**/*.txt", recursive=True):
            n = f.split("/")[-1]; k = next((v for k, v in {"male - female": "male-female", "animal - young": "young", "antonyms - gradable": "gradable", "antonyms - binary": "binary"}.items() if k in n), None)
            if k:
                for l in open(f):
                    a, bs = l.split(); b = bs.split("/")[0]; tag = "n" if k in ("male-female", "young") else "a"; i, j = U.ids(a, tag), U.ids(b, tag)
                    if k in ("male-female", "young") and i and j and i[0] != j[0] and (hashlib.md5(f"bats|{a}|{b}".encode()).digest()[0] % 2 == 0) == (part == "dev"): B.append((k, (i[0], j[0])))
        self.sets["BATS"] = quest(B); self.like = {}
        for name, tag in (("SIMLEX-999", None), ("SimVerb-3500", "v"), ("MEN-TR-3k", None)):
            G = []
            for l in open(f"/tmp/res/ewv/data/word-sim/EN-{name}.txt"):
                if l.strip():
                    x, y, r = l.split()[:3]; a, b = U.ids(x, tag), U.ids(y, tag)
                    if half(*sorted((x, y))) == part and a and b: G.append((a[0], b[0], float(r)))
            self.like[name] = [np.array(c) for c in zip(*G)]
    def sums(self, P, W, null, Q, pull, C=None, detail=False):
        """P places, W widths; C: unit rows for likeness (P itself bent and made unit, if not given)"""
        U = self.U; C = unit(np.sign(P) * np.abs(P) ** .5).astype(np.float32) if C is None else C; rec = defaultdict(list); every = np.array(sorted({i for _q, x, y in Q for i in x + y}))
        for sort in "nva":
            q_ = [t for t in Q if U.pos[t[1][0]] == sort]
            if not q_: continue
            pool = np.union1d(np.flatnonzero(U.met & (U.pos == sort)), every[U.pos[every] == sort]); wh = {int(p): n for n, p in enumerate(pool)}; Pp, Cp = P[pool], C[pool]; Pp2 = Pp ** 2; memo = {}; X = {}
            for q, x, y in q_: X.setdefault(x, []).append((q, y))
            for x, ys in X.items():
                d = P[x[1]] - P[x[0]]; s = W[x[0]] ** 2 + W[x[1]] ** 2; r = (d * d / (d * d + 4 * s)) ** 3 * ~(null[x[0]] | null[x[1]]); g = np.array([P[y[0]] for _q, y in ys]) + d; far = (Pp2 @ r)[:, None] - 2 * (Pp * r) @ g.T + ((g * g) @ r)[None]; L = Cp @ C[[y[0] for _q, y in ys]].T
                for n, (q, y) in enumerate(ys):
                    k = []
                    for s_ in (L[:, n] - pull * far[:, n], L[:, n]): e = s_[wh[y[1]]]; s_ = s_.copy(); s_[[wh[i] for i in (*x, y[0])]] = -np.inf; k.append(int((s_ > e + 1e-6).sum()))
                    rec[q, y].append(k)
        R = np.array([np.mean([[[a < 1, a < 5, 1 / (1 + a)] for a in k] for k in v], 0) for v in rec.values()])
        if detail: return R, [k[0] for k in rec]
        return R.mean(0)
    def all(self, P, W, null, name="", pulls=(.005, .01, .02, .04), C=None):
        pull = max(pulls, key=lambda p: self.sums(P, W, null, self.sets["practice"], p, C)[0, 2]) if len(pulls) > 1 else pulls[0]; o = {}
        for k, Q in self.sets.items(): m = self.sums(P, W, null, Q, pull, C); o[k] = m
        C = unit(np.sign(P) * np.abs(P) ** .5) if C is None else C; l = {k: spearmanr((C[a] * C[b]).sum(1), g)[0] for k, (a, b, g) in self.like.items()}
        print(f"{name:40s} {P.shape[1]:5d} dims pull {pull} | five (without): " + "  ".join(f"{k} {m[0, 1]:.3f} ({m[1, 1]:.3f}) first {m[0, 0]:.3f}" for k, m in o.items()) + " | like: " + " ".join(f"{v:.3f}" for v in l.values()), flush=True); return o, l, pull
if __name__ == "__main__":
    U = USVS5(); B = Bench(U); print({k: len(v) for k, v in B.sets.items()}); B.all(U.place, U.width, U.null, "433 qualities")
    F = np.hstack([U.B["facts"] * 1., U.B["web"] * 2.]); B.all(U.place, U.width, U.null, "with facts (1200 more, unreadable folds)", (.04 / 6,), unit(F).astype(np.float32))
