"""Pairs of nouns that differ in one quality, to tune on: opposites and sister words of ConceptNet and Wiktionary, sorted by the axis that parts them most by their own evidence. No word of the test file (either half) and no kind-sister of the pairs is
in it; the test file is only used to throw out, nothing of it is printed.   -> tmp/practice.pkl [(axis, (minus, plus))]"""
import json, pickle, random
from settle import *
Z = Space(); at, S, N, wn = Z.at, Z.S, Z.N, Z.wn; J = json.load(open(ROOT / "data/usvs3/pairs_v5.json")); K = pickle.load(open(TMP / "know.pkl", "rb"))
def words(o):
    if isinstance(o, str): yield o
    elif isinstance(o, dict):
        for v in o.values(): yield from words(v)
    elif isinstance(o, list):
        for v in o: yield from words(v)
bad = {l.lower().replace("_", " ") for w in words({k: v for k, v in J.items() if k != "_doc"}) if w in N for l in N[w].lemma_names()} | {"king", "queen", "man", "woman", "uncle", "aunt", "stallion", "mare", "waiter", "waitress", "actor", "actress", "dog", "cat", "kitten", "puppy"}
def usual(w):
    q = wn.synsets(w.replace(" ", "_")); n = [s for s in q if s.pos() == "n"]; f = lambda s: sum(l.count() for l in s.lemmas() if l.name().lower() == w.replace(" ", "_"))
    return at[max(n, key=f).name()] if n and max(map(f, q)) == max(map(f, n)) else None
P = {}
for w, q in K["net"].items():
    for r, o, b, *_ in q:
        if r in ("Antonym", "DistinctFrom") and o == "out": P[frozenset((w, b))] = "opposite"
for (w, pos), ss in K["wik"].items():
    if pos == "n":
        for s in ss[:3]:
            for b in s["ant"] + s.get("word_ant", []): P[frozenset((w, b))] = "opposite"
            for b in s["coord"] + s.get("word_coord", []): P.setdefault(frozenset((w, b)), "sister")
trust = np.array([1 / norm.ppf(p) for p in (.95, .95, .83, .93, .76, .78)]); Pr, M = Z.witness(trust); Y = np.where(Pr > 0, M / np.maximum(Pr, 1e-6), 0); out = []
for p, how in P.items():
    if len(p) < 2 or p & bad: continue
    a, b = sorted(p); x, y = usual(a), usual(b)
    if x is None or y is None or x == y: continue
    i, j = Z.pos[x], Z.pos[y]; e = np.where((Pr[i] > 1) & (Pr[j] > 1), Y[i] - Y[j], 0); k = int(np.argmax(abs(e)))
    if abs(e[k]) > 1.2 and Y[i, k] * Y[j, k] < 0: out.append((k, (x, y) if e[k] > 0 else (y, x), how))
g = defaultdict(list)
for k, p, how in sorted(out): g[k].append((p, how))
rng = random.Random(0); res = []
for k, v in g.items():
    if len(v) >= 3: rng.shuffle(v); res += [(k, p) for p, _h in v[:40]]
print(len(P), "pairs,", len(out), "parted by one axis;", len(res), "kept over", len({k for k, _ in res}), "axes"); r = rng.sample(res, 25); print([(Z.names[Z.ax[k]], S[p[0]], S[p[1]]) for k, p in r]); print(Counter(Z.names[Z.ax[k]] for k, _ in res).most_common(25))
pickle.dump(res, open(TMP / "practice.pkl", "wb"))
