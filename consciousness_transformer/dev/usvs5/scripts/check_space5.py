"""The finished space, asked everything at once.   python scripts/check_space5.py [--locked "who ordered it and why"]
Beside it stand GloVe (6 billion words of text) and Numberbatch (ConceptNet + text) on the same questions. The locked half is run once; the look is written down in data/usvs3/pairs_v5_looks.jsonl."""
import argparse, datetime, gzip
from collections import defaultdict
from scipy.stats import spearmanr
from usvs5 import *
from check_usvs5 import half, ROOT, FILE
ap = argparse.ArgumentParser(); ap.add_argument("--locked", default=""); arg = ap.parse_args(); PART = "locked" if arg.locked else "dev"
if arg.locked: open(ROOT / "data/usvs3/pairs_v5_looks.jsonl", "a").write(json.dumps({"when": datetime.datetime.now().isoformat(timespec="minutes"), "what": "USVS 5, check_space5.py", "why": arg.locked}) + "\n")
U = USVS5(); J = json.loads(FILE.read_text()); rng = np.random.default_rng(0); G = {}
g = pickle.load(open("/home/claude/sources/yard/glove_words.pkl", "rb")); G["GloVe"] = dict(zip(g, np.load("/home/claude/sources/yard/glove.vectors.npy", mmap_mode="r"))); V = {}
for l in gzip.open("/home/claude/sources/yard/numberbatch-en-19.08.txt.gz", "rt"):
    p = l.rstrip().split(" ")
    if len(p) > 10: V[p[0]] = np.array(p[1:], np.float32)
G["Numberbatch"] = V; at, S, N = U.at, U.S, U.N
def vec(V, i):
    for l in sorted(N[S[i]].lemmas(), key=lambda l: -l.count()):
        for w in (l.name().lower(), l.name().lower().replace("_", "-")):
            if w in V: return V[w]
# ---- 1 sums, things and doings and qualities, each within its own sort
print("1. SUMS,", PART, "half")
Q = [(q, tuple(at[w] for w in x), tuple(at[w] for w in y)) for q, d in J["qualities"].items() for P in [[p for p in d["pairs"] if half(q, *p) == PART and all(w in at for w in p)]] for x in P for y in P if x != y and not set(x) & set(y)]
Q = [t for t in Q if len({U.pos[i] for i in t[1] + t[2]}) == 1]; every = np.array(sorted({i for _q, x, y in Q for i in x + y})); rec = defaultdict(list)
for sort in "nva":
    q_ = [t for t in Q if U.pos[t[1][0]] == sort]
    if not q_: continue
    pool = np.union1d(np.flatnonzero(U.met & (U.pos == sort)), every[U.pos[every] == sort]); where = {int(p): n for n, p in enumerate(pool)}; base = {c: sum(U.mix.values()) * U.like([c], pool)[0] for c in {y[0] for _q, _x, y in q_}}; W = {}
    for name, V in G.items():
        M = [vec(V, i) for i in pool]; W[name] = (unit(np.array([m if m is not None else np.zeros(300) for m in M], np.float32)), np.array([m is not None for m in M]))
    for q, x, y in q_:
        c, t, bar = y[0], where[y[1]], [where[i] for i in (*x, y[0])]; d, r = U.step(*x); s0 = base[c]; s1 = s0 - U.pull * (((U.place[pool] - U.place[c] - d) ** 2) @ r); out = [s1, s0]
        for name, (M, has) in W.items(): out += [M @ (M[where[c]] + M[where[x[1]]] - M[where[x[0]]]), M @ M[where[c]]]
        k = []
        for s in out: e = s[t]; s = s.copy(); s[bar] = -np.inf; k.append(int((s > e + 1e-6).sum()) if e != 0 else 99999)
        rec[q, y].append(k)
R = np.array([np.mean([[[a < 1, a < 5, 1 / (1 + a)] for a in k] for k in v], 0) for v in rec.values()]); qs = np.array([k[0] for k in rec]); n = sum(map(len, rec.values()))
for m, nm in enumerate(("USVS 5", "GloVe", "Numberbatch")):
    a, b = R[:, 2 * m], R[:, 2 * m + 1]; bs = np.percentile([(a - b)[rng.integers(0, len(a), len(a))].mean(0) for _ in range(2000)], [2.5, 97.5], axis=0)
    print(f"   {nm:12s} right first {a[:, 0].mean():.3f} (without the sum {b[:, 0].mean():.3f})  in five {a[:, 1].mean():.3f} ({b[:, 1].mean():.3f})  gain in five 95%: {bs[0, 1]:+.3f} to {bs[1, 1]:+.3f}; by rank {(a - b)[:, 2].mean():+.3f}: {bs[0, 2]:+.3f} to {bs[1, 2]:+.3f}")
print("   of", n, "questions;", len(R), "pairs; in five by quality (sum, without):", {q: (round(float(R[qs == q, 0, 1].mean()), 2), round(float(R[qs == q, 1, 1].mean()), 2)) for q in dict.fromkeys(qs)})
# ---- 2 do the steps of one quality point the same way
P = [(q, tuple(at[w] for w in p)) for q, d in J["qualities"].items() for p in d["pairs"] if half(q, *p) == PART and all(w in at for w in p)]; D = []
for q, p in P: d, r = U.step(*p); D.append(np.sign(d) * r)
D = np.array(D); cos = unit(D) @ unit(D).T; same = np.array([[a[0] == b[0] for b in P] for a in P]); up = np.triu(np.ones_like(same), 1).astype(bool); a, b = cos[same & up], cos[~same & up]
auc = lambda a, b: float(np.mean([np.mean(x > b) + .5 * np.mean(x == b) for x in a])); print("2. steps of one quality point the same way (.5 is chance)", round(auc(a, b), 3))
for nm, V in G.items():
    X = [(q, vec(V, p[0]), vec(V, p[1])) for q, p in P]; X = [(q, unit(v) - unit(u)) for q, u, v in X if u is not None and v is not None]; E = unit(np.array([x[1] for x in X])); c = E @ E.T; s = np.array([[a[0] == b[0] for b in X] for a in X]); u = np.triu(np.ones_like(s), 1).astype(bool); print("  ", nm, round(auc(c[s & u], c[~s & u]), 3))
# ---- 3 known orders
got = np.zeros(3); gl = {k: np.zeros(2) for k in G}
for g in J["siblings"]:
    e = [at[w] for w in J["qualities"][g["quality"]]["ends"]]; d, r = U.step(*e); w = r * np.sign(d) * np.minimum(abs(d), 3); in_ = [(t, at[s]) for t, l in enumerate(g["order"]) for s in l if half(g["quality"], s) == PART and s in at]
    for t, i in in_:
        for u, j in in_:
            if t < u:
                f = float((U.place[j] - U.place[i]) @ w); got += [f > 1e-6, f < -1e-6, abs(f) <= 1e-6]
                for k, V in G.items():
                    A, B, x, y = vec(V, e[0]), vec(V, e[1]), vec(V, i), vec(V, j)
                    if all(z is not None for z in (A, B, x, y)): h = (unit(y) - unit(x)) @ (unit(B) - unit(A)); gl[k] += [h > 0, h < 0]
print("3. members of a kind in their known order, right | wrong | cannot tell", (got / got.sum()).round(3), int(got.sum()), "pairs;", {k: round(float(v[0] / v.sum()), 3) for k, v in gl.items()})
# ---- 4 opposites that the wordnet does not list
PL = unit(np.sign(U.place) * np.abs(U.place) ** .5); print("4. OPPOSITES not listed by the wordnet, against near ones and against random ones (area; .5 is chance)")
def clash(i, j): z = U.place[i] * U.place[j]; s = 1 + U.width[i] ** 2 + U.width[j] ** 2; return -float(np.minimum(z / s, 0).min())      # the hardest quality on which they stand on two sides
for word, tag in (("adjective", "a"), ("noun", "n"), ("verb", "v")):
    c = defaultdict(list); side = []
    for f in (("train",) if PART == "dev" else ("val", "test")):
        for l in open(f"/tmp/res/AntSynNET/dataset/{word}-pairs.{f}").read().splitlines():
            x, y, o = l.split(); a, b = U.ids(x, tag), U.ids(y, tag)
            if not a or not b or set(a) & set(b): continue
            ant = lambda s: {q.synset().name() for m in N[S[s]].lemmas() for q in m.antonyms()}; near = lambda ss: {S[s] for s in ss} | {t.name() for s in ss for t in N[S[s]].similar_tos()}
            if o == "1" and any({q.synset().name() for m in N[s].lemmas() for q in m.antonyms()} & near(b) for s in near(a)): continue
            c["opposite" if o == "1" else "near"].append((a, b)); side.append((a, b))
    c["random"] = [(side[i][0], side[j][1]) for i, j in rng.integers(len(side), size=(1500, 2))]; v = {}
    for k, ps in c.items():
        ps = [ps[i] for i in rng.permutation(len(ps))[:1500]]; v[k] = np.array([max(((float(PL[i] @ PL[j])) ** 2 , clash(i, j)) for i in a[:6] for j in b[:6])[1] for a, b in ps])
    print(f"   {word}s", {k: len(x) for k, x in c.items()}, "opposites clash more than near ones", round(auc(v["opposite"], v["near"]), 3), "| than random", round(auc(v["opposite"], v["random"]), 3))
# ---- 5 likeness
print("5. LIKENESS as people rate it: readable axes alone | with facts | GloVe | Numberbatch")
for name, tag in (("EN-SIMLEX-999", None), ("EN-SimVerb-3500", "v"), ("EN-MEN-TR-3k", None), ("EN-WS-353-SIM", None)):
    F = []
    for l in open(f"/tmp/res/ewv/data/word-sim/{name}.txt"):
        if l.strip():
            x, y, r = l.split()[:3]
            if half(*sorted((x, y))) == PART:
                a, b = U.ids(x, tag), U.ids(y, tag)
                if a and b and all(w in V for V in G.values() for w in (x, y)): F.append((float(r), float(PL[a[0]] @ PL[b[0]]), float(U.like([a[0]], [b[0]])[0, 0]), *(float(unit(V[x]) @ unit(V[y])) for V in G.values())))
    F = np.array(F); print(f"   {name[3:]:14s} {len(F):5d}", " | ".join(f"{spearmanr(F[:, k], F[:, 0])[0]:.3f}" for k in range(1, 5)))
