"""The places themselves, out of the evidence of place.py.   python scripts/settle.py -> tmp/space.npz: mean and spread of each noun meaning on each axis
Gaussian passing of messages up and down the tree of kinds: exact for a tree. A second kind (a man is an adult and a male) is heard as one more witness."""
import csv, json, math, pickle, sys
import numpy as np
from collections import Counter, defaultdict
from scipy.stats import norm, spearmanr
from build_axes import *
from place import SRC

class Space:
    def __init__(self, least=6):
        seen, self.why, self.turn, self.group, self.axis, self.names = pickle.load(open(TMP / "seen.pkl", "rb"))
        self.wn, self.N = wordnet_as_named(); self.S = sorted(self.N); self.at = {s: i for i, s in enumerate(self.S)}
        self.noun = np.arange(len(self.S)); self.pos = {int(x): i for i, x in enumerate(self.noun)}; n = len(self.noun)
        c = defaultdict(lambda: [0, 0])
        for (x, a), m in seen.items():
            if self.S[x].rsplit('.', 2)[1] != 'n': continue             # an axis has to tell THINGS apart
            v = m[0] + m[1]
            if v[0] != v[1]: c[a][int(v[1] > v[0])] += 1
        self.ax = sorted((a for a in c if min(c[a]) >= least), key=lambda a: -min(c[a])); self.col = {a: j for j, a in enumerate(self.ax)}; m = len(self.ax); self.count = c
        self.E = np.zeros((len(SRC), 2, n, m), np.float32)
        for (x, a), e in seen.items():
            if a in self.col: self.E[:, :, self.pos[x], self.col[a]] = e
        # kinds: the first as the road, others as witnesses
        ps = [[self.pos[self.at[h.name()]] for h in self.N[self.S[x]].hypernyms() + self.N[self.S[x]].instance_hypernyms()] for x in self.noun]
        self.par = np.array([p[0] if p else -1 for p in ps]); self.more = [(i, q) for i, p in enumerate(ps) for q in p[1:]]
        for x, ws in self.turn.items():                          # "a female MONARCH": what the definition turns on, if it is no kind of it yet
            pass
        d = np.zeros(n, int); order = []
        kids = defaultdict(list)
        for i, p in enumerate(self.par): kids[p].append(i)
        lev, self.lev = kids[-1], []
        while lev: self.lev.append(np.array(lev)); lev = [k for i in lev for k in kids[i]]
    def witness(self, trust, use=None, scale=2.):
        """(precision, precision x place) out of the counts"""
        E = self.E; P = np.zeros(E.shape[2:], np.float32); M = np.zeros_like(P)
        for s in range(len(SRC)):
            if use is not None and s not in use: continue
            a, b = E[s]; t = a + b; h = t > 0
            if s < 2: y = np.sign(a - b)
            else:
                # against what is said of things on the average: few words move it little, and words that all say one side never move it to the other
                y = np.zeros_like(a)
                for j in range(a.shape[1]):
                    k = h[:, j]
                    if k.any():
                        q = np.minimum(t[k, j], 10); p = float(np.clip((a[k, j] / t[k, j] * q).sum() / q.sum(), .1, .9)); y[k, j] = (np.log((a[k, j] + 4 * p) / (b[k, j] + 4 * (1 - p))) - math.log(p / (1 - p))) / scale
            w = h / trust[s] ** 2 * (1 if s < 2 else t / (t + 4)); P += w; M += w * y
        return P, M
    def spread(self, P, M, sig, turns=2):
        """places and their variances; sig: how far a thing strays from its kind on each axis"""
        s2 = (sig ** 2).astype(np.float32); P0, M0 = P, M; mean = var = None
        for r in range(turns):
            P1, M1 = P0.copy(), M0.copy()
            if mean is not None:
                for i, q in self.more:
                    w = 1 / (s2 + var[q]); P1[i] += w; M1[i] += w * mean[q]
            up_p, up_m = P1.copy(), M1.copy(); mp, mm = np.zeros_like(P1), np.zeros_like(P1)
            for L in reversed(self.lev[1:]):
                f = 1 / (1 + s2 * up_p[L]); mp[L] = up_p[L] * f; mm[L] = up_m[L] * f; p = self.par[L]; np.add.at(up_p, p, mp[L]); np.add.at(up_m, p, mm[L])
            bp, bm = up_p.copy(), up_m.copy(); bp[self.lev[0]] += 1.                      # the topmost kind stands about the average
            for L in self.lev[1:]:
                p = self.par[L]; cp, cm = bp[p] - mp[L], bm[p] - mm[L]; f = 1 / (1 + s2 * cp); bp[L] += cp * f; bm[L] += cm * f
            var = 1 / bp; mean = bm / bp
        return mean, var
def judges(Z, mean):
    """people's ratings, never used in the build"""
    at, pos, out = Z.at, Z.pos, {}
    col = lambda *w: next(((Z.col[Z.axis[k][0]], Z.axis[k][1] * (1 if v > 0 else -1)) for k, v in side[at[w[0]]].items() if Z.axis[k][0] in Z.col), None)
    side = pickle.load(open(TMP / "ax_R.pkl", "rb"))["side"]
    def usual(w):
        q = Z.wn.synsets(w.replace(" ", "_")); n = [s for s in q if s.pos() == "n"]
        f = lambda s: sum(l.count() for l in s.lemmas() if l.name().lower() == w)
        return pos[at[max(n, key=f).name()]] if n and max(map(f, q)) == max(map(f, n)) else None
    g = list(csv.reader(open("/home/claude/sources/glasgow/glasgow.csv", encoding="latin1"))); h = {c: i for i, c in enumerate(g[0]) if c}
    W = list(csv.DictReader(open("/home/claude/sources/judge/warriner.csv")))
    for nm, rows, pole in [("size", [(r[0], r[h["SIZE"]]) for r in g[2:] if "(" not in r[0]], "large.a.01"), ("gender", [(r[0], r[h["GEND"]]) for r in g[2:] if "(" not in r[0]], "male.a.01"), ("good", [(r["Word"], r["V.Mean.Sum"]) for r in W], "good.a.01"), ("pleasant", [(r["Word"], r["V.Mean.Sum"]) for r in W], "pleasant.a.01"), ("strong/dominance", [(r["Word"], r["D.Mean.Sum"]) for r in W], "strong.a.01")]:
        c = col(pole)
        if not c: out[nm] = None; continue
        q = [(usual(w), float(v)) for w, v in rows]; q = [(i, v) for i, v in q if i is not None]; i, v = map(np.array, zip(*q)); m = mean[i, c[0]] * c[1]; own = (Z.E[:, :, i, c[0]].sum((0, 1)) > 0)
        out[nm] = round(float(spearmanr(m, v)[0]), 2), len(v), "with evidence of their own", round(float(spearmanr(m[own], v[own])[0]), 2), int(own.sum())
    return out
if __name__ == "__main__":
    Z = Space(); m = len(Z.ax); print(len(Z.noun), "nouns", m, "axes", [Z.names[a] for a in Z.ax][:60])
    trust = np.array([1 / norm.ppf(p) for p in (.95, .95, .83, .93, .76, .78)])
    # how far things stray from their kind: hide a fifth of what definitions say, foretell it from the rest
    rng = np.random.default_rng(0); D = Z.E[0] + Z.E[1]; known = np.argwhere(D[0] != D[1]); hid = known[rng.random(len(known)) < .2]; keep = Z.E[:2].copy(); Z.E[:, :, hid[:, 0], hid[:, 1]] = 0 if False else Z.E[:, :, hid[:, 0], hid[:, 1]]
    y = np.sign(D[0] - D[1])[hid[:, 0], hid[:, 1]]; Z.E[:2, :, hid[:, 0], hid[:, 1]] = 0; Z.E[3, :, hid[:, 0], hid[:, 1]] = 0        # ConceptNet mostly repeats Wiktionary
    grid = (.1, .2, .4, .7, 1.2); P, M = Z.witness(trust); score = np.zeros((len(grid), m)); nn = np.bincount(hid[:, 1], minlength=m); allp = {}
    for g, s in enumerate(grid):
        mean, var = Z.spread(P, M, np.full(m, s)); z = mean[hid[:, 0], hid[:, 1]]; v = var[hid[:, 0], hid[:, 1]]; p = norm.cdf(y * z / np.sqrt(v + trust[0] ** 2)); allp[s] = z; np.add.at(score[g], hid[:, 1], np.log(p))
        print("stray", s, "hidden definitions foretold right", round(float(np.mean(y * z > 0)), 3), "of", len(y), "how well", round(float(np.log(p).mean()), 3), flush=True)
    pooled = score.sum(1) / nn.sum(); best = (score + 30 * pooled[:, None]).argmax(0); sig = np.array(grid)[best]; print("chosen per axis", Counter(sig.tolist()))
    mean, var = Z.spread(P, M, sig); print("with its own for each axis:", round(float(np.mean(y * mean[hid[:, 0], hid[:, 1]] > 0)), 3))
    Z.E[:2] = keep; print("places from definitions alone, judged:", judges(Z, Z.spread(*Z.witness(trust, (0,)), sig)[0]))
    P, M = Z.witness(trust); mean, var = Z.spread(P, M, sig); print("all sources, judged:", judges(Z, mean))
    np.savez(TMP / "space.npz", mean=mean.astype(np.float32), var=var.astype(np.float32), sig=sig, ax=np.array(Z.ax), noun=Z.noun, own=(P > 0))
