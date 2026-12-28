"""How strong a word stands on its side of a quality: small, tiny, minuscule.   python scripts/strength.py -> tmp/strength.pkl
Learned from pairs of words of one side that people rated (Glasgow norms): which of two is further out, foretold by   what stands between them in running text ("good, even great" - WHICH words tell it is learned, none is written here),
the adverb by which a dictionary defines the one through the other, and how common each is. Then every word gets the strength that agrees best with all its pairs (least squares on the web of pairs: Jiang et al. 2011)."""
import csv, re, sys
from collections import Counter, defaultdict
from usvs5 import *
from build_axes import *
from scipy.sparse.linalg import lsqr
U = USVS5(); S, at = U.S, U.at; A = Axes(); F = pickle.load(open(TMP / "adv.pkl", "rb"))
grp = {l.split()[0]: set(l.split()[1:]) for l in open(TMP / "bt_words.txt")}
R = {}; g = list(csv.reader(open("/home/claude/sources/glasgow/glasgow.csv", encoding="latin1"))); h = {c: i for i, c in enumerate(g[0]) if c in ("SIZE", "VAL", "AROU")}
for r in g[2:]:
    if "(" not in r[0] and r[0].lower() in grp: R[r[0].lower()] = np.array([float(r[i]) for i in h.values()])
allr = np.array([[float(r[i]) for i in h.values()] for r in g[2:]]); mu, sd = allr.mean(0), allr.std(0); R = {w: (v - mu) / sd for w, v in R.items()}
C = defaultdict(Counter)
for l in open(TMP / "bt_out.tsv", encoding="utf8", errors="ignore"):
    p = l.rstrip("\n").split("\t")
    if len(p) == 3: C[p[0], p[1]][p[2]] += 1
freq = Counter(); 
for (a, b), c in C.items(): n = sum(c.values()); freq[a] += n; freq[b] += n
from nltk.corpus import wordnet as wn0
# how common: counts of the text itself, if at hand, else the pairs
W = json.load(open("/home/claude/sources/counts/things.json")); 
adv = defaultdict(Counter)
for x, w, y in set(F):
    for a in U.N[S[x]].lemma_names():
        for b in U.N[S[y]].lemma_names(): adv[a.lower(), b.lower()][w] += 1
df = Counter(c for q in C.values() for c in q); names = [c for c, n in df.items() if n >= 40]; ci = {c: i for i, c in enumerate(names)}; an = Counter(w for q in adv.values() for w in q); anames = [w for w, n in an.items() if n >= 3]; ai = {w: i for i, w in enumerate(anames)}
m = len(names) + len(anames) + 2
def feat(a, b):
    """what tells that b is further out than a; turned round it is the same with the other sign"""
    v = np.zeros(m)
    for (x, y), s in (((a, b), 1), ((b, a), -1)):
        for c, n in C.get((x, y), {}).items():
            if c in ci: v[ci[c]] += s * np.log1p(n)
        for w, n in adv.get((y, x), {}).items():                  # y is defined as "very x"
            if w in ai: v[len(names) + ai[w]] += s
        v[-2] += s * (len(adv.get((y, x), {})) > 0)
    v[-1] = np.log1p(freq[a]) - np.log1p(freq[b]); return v
def fit(P, al=10.):
    X = np.array([feat(a, b) for a, b, _d in P]); X[:, len(names):-1] = 0; y = np.array([d for *_p, d in P], float); scale = np.ones(m); scale[-1] = .1; G = X.T @ X + al * np.diag(scale); return np.linalg.solve(G, X.T @ y)
# the teacher: the dictionary itself. "tiny: VERY small" - which adverbs make more of a word and which less is known from people's ratings of the words so defined, against words defined without an adverb (tmp/adv3.py)
grow = {w: v for w, v in pickle.load(open(TMP / "adverbs.pkl", "rb")).items()}
T = defaultdict(float)
for (x, y), q in adv.items():
    for w, n in q.items():
        if w in grow and " " not in x + y and x in grp and y in grp and x != y: T[y, x] += n * grow[w]
P = [(a, b, float(np.sign(v))) for (a, b), v in T.items() if abs(v) > 0]; test_words = {w.strip() for blk in open("/tmp/dm/testset.txt", encoding="latin1").read().split("=== ")[1:] for l in blk.strip().split("\n")[1:] for w in l.split(",")}
P = [p for p in P if not (p[0] in test_words and p[1] in test_words)]; print(len(P), "pairs that dictionaries order, none of them a pair of the test;", sum((p[0], p[1]) in C or (p[1], p[0]) in C for p in P), "met together in text")
rng = np.random.default_rng(0); fold = rng.integers(0, 5, len(P)); ok = []
for f_ in range(5): b = fit([p for p, k in zip(P, fold) if k != f_]); ok += [(feat(x, y) @ b) * d > 0 for (x, y, d), k in zip(P, fold) if k == f_]
print("left-out pairs ordered right:", round(float(np.mean(ok)), 3)); beta = fit(P); o = np.argsort(-beta[:len(names)]); print("says the second is stronger:", [names[i] for i in o[:12]], "| weaker:", [names[i] for i in o[::-1][:12]], "| common", round(float(beta[-1]), 3)); beta[len(names):-1] = 0
# strengths out of all pairs
al = {w: i for i, w in enumerate(sorted(grp))}; rows, cols, val, rhs = [], [], [], []; n = 0; fr = beta[-1]
for a, b in {tuple(sorted(p)) for p in list(C) + list(adv) if p[0] in grp and p[1] in grp and grp[p[0]] & grp[p[1]]}:
    v = feat(a, b); e = float(np.clip(v @ beta - v[-1] * fr + 1.5 * np.sign(T.get((a, b), 0) - T.get((b, a), 0)), -2, 2)); w = min(1., np.sqrt(sum(C.get((a, b), {}).values()) + sum(C.get((b, a), {}).values()) + 4 * len(adv.get((a, b), {})) + 4 * len(adv.get((b, a), {}))) / 4); rows += [n, n]; cols += [al[b], al[a]]; val += [w, -w]; rhs.append(w * e); n += 1
pr = {w: -fr * np.log1p(freq[w]) for w in al}; mean = np.mean(list(pr.values()))
for w, i in al.items(): rows.append(n); cols.append(i); val.append(.5); rhs.append(.5 * (pr[w] - mean)); n += 1
X = sparse.csr_matrix((val, (rows, cols)), (n, len(al))); st = lsqr(X, np.array(rhs), damp=.05)[0]; STR = {w: float(st[i]) for w, i in al.items()}; pickle.dump(STR, open(TMP / "strength.pkl", "wb"))
got = np.zeros(3); near = np.zeros(2)
for blk in open("/tmp/dm/testset.txt", encoding="latin1").read().split("=== ")[1:]:
    TT = [(t, w.strip()) for t, l in enumerate(blk.strip().split("\n")[1:]) for w in l.split(",")]
    for t, a in TT:
        for u, b in TT:
            if t < u:
                if a in STR and b in STR: d = STR[b] - STR[a]; got += [d > 0, d < 0, d == 0]; near += [freq[a] > freq[b], freq[a] < freq[b]]
print("TEST weaker before stronger (scales of de Melo & Bansal, not used above): right", round(got[0] / got.sum(), 3), "of", int(got.sum()), "| by how common alone", round(near[0] / near.sum(), 3))
told = [(STR[b] - STR[a]) for blk in open("/tmp/dm/testset.txt", encoding="latin1").read().split("=== ")[1:] for T_ in [[(t, w.strip()) for t, l in enumerate(blk.strip().split("\n")[1:]) for w in l.split(",")]] for t, a in T_ for u, b in T_ if t < u and a in STR and b in STR and ((a, b) in T or (b, a) in T)]; print("   of these, where a dictionary orders them:", round(float(np.mean(np.array(told) > 0)), 3), len(told))
import os
for conn in (0, 1):                                             # with and without what stands between them in text
    for fw in (0, .15, .4):
        rows, cols, val, rhs, n = [], [], [], [], 0; q = {w: np.log1p(freq[w]) for w in al}; mq = np.mean(list(q.values()))
        for a, b in {tuple(sorted(p)) for p in list(T) + (list(C) if conn else []) if p[0] in grp and p[1] in grp and grp[p[0]] & grp[p[1]]}:
            e = 1.5 * np.sign(T.get((a, b), 0) - T.get((b, a), 0)); w = 1.
            if conn: v = feat(a, b); e += float(np.clip(v[:len(names)] @ beta[:len(names)], -1, 1))
            rows += [n, n]; cols += [al[b], al[a]]; val += [w, -w]; rhs.append(e); n += 1
        for w, i in al.items(): rows.append(n); cols.append(i); val.append(.7); rhs.append(-.7 * fw * (q[w] - mq)); n += 1
        z = lsqr(sparse.csr_matrix((val, (rows, cols)), (n, len(al))), np.array(rhs))[0]; d = np.array([z[al[b]] - z[al[a]] for blk in open("/tmp/dm/testset.txt", encoding="latin1").read().split("=== ")[1:] for T_ in [[(t, w.strip()) for t, l in enumerate(blk.strip().split("\n")[1:]) for w in l.split(",")]] for t, a in T_ for u, b in T_ if t < u and a in al and b in al and grp[a] & grp[b]])
        print("   text between:", conn, "commonness", fw, "right", round(float(np.mean(d > 1e-9)), 3), "wrong", round(float(np.mean(d < -1e-9)), 3))
        if conn and fw == .15: pickle.dump({w: float(z[i]) for w, i in al.items()}, open(TMP / "strength.pkl", "wb")); STR = {w: float(z[i]) for w, i in al.items()}
for g_ in ("small little tiny minuscule microscopic", "big large huge enormous gigantic", "good great excellent superb", "bad awful terrible horrible", "warm hot scorching", "cool cold freezing"): print("  ", sorted([(round(STR[w], 2), w) for w in g_.split() if w in STR]))
