"""Does the space pass the marks that were set before it was built (data/usvs3/axes_marks.json)?   python scripts/check_axes.py"""
import sys, json, random
from collections import defaultdict, Counter
from build_axes import *

A = Axes(); at, S = A.at, A.S
ph = A.stand(A.photo)
print(A.K, "pairs ->", len(A.group), "axes,", sum(len(g) > 1 for g in A.group.values()), "of several pairs; middles", [(S[m], [A.name(k) for k in v]) for m, v in A.middle.items()][:12]); print("families, not axes:", sorted(A.family)); print("clashes", A.clash)
for g in sorted(A.group.values(), key=len, reverse=True):
    if len(g) > 1: print("  ", sorted({q for k in g for q in A.q[k]} - A.family)[:3], [A.name(k) + ("" if A.axis[k][1] > 0 else " (turned)") for k in g][:12])
# 1
y = n = 0; bad = []
for g in A.group.values():
    for i, k in enumerate(g):
        for l in g[i + 1:]:
            t = A.agree(ph, k, l, 5)
            if t:
                s = t[0] if A.axis[k][1] == A.axis[l][1] else 1 - t[0]; y += s * t[1]; n += t[1]; bad.append((round(s, 2), t[1], A.name(k), A.name(l)))
print("1 one quality:", round(y / max(n, 1), 3), "of", n, sorted(bad))
rng = random.Random(5); ks = [k for k in ph if len(ph[k]) > 60 and k not in A.gone]; r = [max(t[0], 1 - t[0]) for t in (A.agree(ph, *rng.sample(ks, 2), 20) for _ in range(3000)) if t]; print("   two pairs by chance, best way round:", round(float(np.mean(r)), 3))
# 2
two = []; c2 = 0
for i, k in enumerate(ks):
    for l in ks[i + 1:]:
        if A.axis[k][0] != A.axis[l][0]:
            t = A.agree(ph, k, l, 20)
            if t: c2 += 1; (t[0] >= .9 or t[0] <= .1) and two.append((round(t[0], 2), t[1], A.name(k), A.name(l)))
print("2 two axes that are one:", len(two), "of", c2, two[:20]); print("3 contradictions left inside:", len(A.clash))
# 5, 6
kept = tot = apart = away = right = seen = 0
P = {(k, l) for g in A.group.values() for k in g for l in g if k < l}
for seed in range(5):
    B = Axes(.2, seed); Q = {(k, l) for g in B.group.values() for k in g for l in g if k < l}
    kept += len(P & Q); tot += len(P); away += len(Q - P)
    for (k, l), v in B.hidden.items():
        if B.axis[k][0] == B.axis[l][0]: seen += 1; right += (B.axis[k][1] * B.axis[l][1]) == v[0]
print("5 together stays together", round(kept / tot, 3), "; newly together", away, "| 6 hidden links with a road left:", seen, "right side", round(right / max(seen, 1), 3))
# 7
K = {x: {a: sum(v for v, _ in e) for a, e in A.known(x).items()} for x in range(len(S)) if S[x].rsplit(".", 2)[1] in "nv" and (x in A.says or x in A.told)}
ends = defaultdict(lambda: [0, 0])
for q in K.values():
    for a, v in q.items():
        if v: ends[a][v < 0] += 1
live = [a for a in A.group if min(ends[a]) > 0]; print("7 axes with things at both ends:", len(live), "of", len(A.group), "; 5+ at both", sum(min(ends[a]) >= 5 for a in A.group))
print("   fullest:", [(A.name(a), ends[a]) for a in sorted(live, key=lambda a: -min(ends[a]))[:40]])
# 8
def ax(w): return {A.axis[k][0] for k in A.side[at[w]]}
def one(a, b):
    f = lambda w: {A.axis[k][0]: A.axis[k][1] * (1 if v > 0 else -1) for k, v in A.side[at[w]].items() if k not in A.gone}
    u, v = f(a), f(b); return "apart" if not set(u) & set(v) else "same side" if all(u[q] == v[q] for q in set(u) & set(v)) else "OPPOSITE SIDES"
print("side, tried on pairs with the same words (all, answered, right):", A.side_right)
for a, b in (("old.a.01", "old.a.02"), ("near.a.01", "close.a.01"), ("hot.a.01", "warm.a.01"), ("rich.a.01", "wealthy.s.01"), ("dirty.a.01", "unsanitary.a.01"), ("fast.a.01", "quick.s.01"), ("strong.a.01", "rugged.a.01"), ("heavy.a.01", "weighty.a.02")):
    if a in at and b in at: print("  ", a, b, one(a, b))
print("8 tall+high", one("tall.a.01", "high.a.02"), "| experienced+big", one("experienced.a.01", "large.a.01"), "| hot+hot temper", one("hot.a.01", "hot.a.03"), "| height+weight", one("high.a.02", "heavy.a.01"))
for a, b in (("poor_person.n.01","rich_person.n.01"),("tree.n.01", "shrub.n.01"), ("millionaire.n.01", "pauper.n.01"), ("king.n.01", "queen.n.02"), ("giant.n.01", "dwarf.n.01"), ("wealth.n.01", "poverty.n.01")):
    u, v = A.known(at[a]), A.known(at[b]); print("  ", a, b, "apart on", [(A.name(q), u[q][0], v[q][0]) for q in u if q in v and sum(t[0] for t in u[q]) * sum(t[0] for t in v[q]) < 0], "|| only first", [(A.name(q), u[q][0][1]) for q in u if q not in v][:4], "only second", [(A.name(q), v[q][0][1]) for q in v if q not in u][:4])
# 9
from check_usvs5 import half
J = json.load(open(ROOT / "data/usvs3/pairs_v5.json"))
dev = [(q, tuple(at[w] for w in p)) for q, d in J["qualities"].items() for p in d["pairs"] if half(q, *p) == "dev"]; dev = [t for t in dev if all(S[x].rsplit(".", 2)[1] == "n" for x in t[1])]
A.memo = {}; kn = {x: {a: sum(v for v, _ in e) for a, e in A.known(x).items()} for _q, p in dev for x in p}
def ready(M, one=False):
    # one: a side of which nothing is said stands at 0, the average, so that a pair is told apart if either of the two is said to be something the other is not
    ap = {(q, p): {b: 1 if d > 0 else -1 for b in {*M[p[0]], *M[p[1]]} for u, v in [(M[p[0]].get(b, 0), M[p[1]].get(b, 0))] for d in [u - v] if d and (u * v < 0 or one and not u * v)} for q, p in dev}; n = t = 0; by = defaultdict(lambda: [0, 0])
    for q, x in dev:
        for q2, y in dev:
            if q == q2 and x != y: n += 1; hit = any(ap[q, y].get(b) == v for b, v in ap[q, x].items()); t += hit; by[q][0] += hit; by[q][1] += 1
    return t, n, "pairs told apart", sum(bool(v) for v in ap.values()), len(ap), {q: tuple(v) for q, v in by.items() if v[0]}
print("9 definitions alone, axes:", ready(kn)); print("   one side said, the other average:", ready(kn, True))
# the same with every pair of opposites an axis of its own, and with pairs put together at random into groups of the same sizes
import copy
def regroup(axis):
    B = copy.copy(A); B.axis = axis; B.carriers(); B.memo = {}
    M = {x: {a: sum(v for v, _ in e) for a, e in B.known(x).items()} for _q, p in dev for x in p}; return ready(M)[0], ready(M, True)[0]
print("   each pair of opposites its own axis:", regroup({k: (k, 1) for k in range(A.K)}))
ks = [k for k in range(A.K) if k not in A.gone]; r = []
for seed in range(5):
    m = ks[:]; random.Random(seed).shuffle(m); m = dict(zip(ks, m)); r.append(regroup({**{k: (k, 1) for k in A.gone}, **{m[k]: A.axis[k] for k in ks}}))
print("   put together at random:", r)
def cross(M):
    ap = {(q, p): {b: 1 if d > 0 else -1 for b in {*M[p[0]], *M[p[1]]} for u, v in [(M[p[0]].get(b, 0), M[p[1]].get(b, 0))] for d in [u - v] if d and not u * v > 0} for q, p in dev}
    f = lambda same: np.mean([any(ap[q2, y].get(b) == v for b, v in ap[q, x].items()) for q, x in dev for q2, y in dev if (q == q2) == same and x != y]); return round(float(f(True)), 3), round(float(f(False)), 3)
print("   control, one side said: pairs of one quality / of two different ones:", cross(kn))
live_ = [a for a in A.group if min(ends[a]) > 0]; print("axes that tell things apart:", len(live_), "holding", sum(len(A.group[a]) for a in live_), "pairs")
