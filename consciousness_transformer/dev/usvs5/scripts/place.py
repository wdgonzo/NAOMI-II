"""USVS 5: where each thing stands on each quality, and how sure that is.   python scripts/place.py
A thing stands where its kind stands, moved by what is said of it (diffusion down the tree of kinds: Kemp & Tenenbaum 2009). How far things stray from their kind is learned for each quality; how far a source can be
believed is learned by how it agrees with the others (Dawid & Skene 1979). 0 is the average of all things, nothing caps a place. Every place can be asked for its reasons (tmp/seen.pkl).
Sources: definitions of the wordnet and of Wiktionary read by the project's reader, AscentKB, ConceptNet, photos (Visual Genome), general sentences (GenericsKB). People's ratings are NOT used: they judge."""
import json, pickle, sys, re
from collections import Counter, defaultdict
import numpy as np
from build_axes import *

SRC = ["definition", "wiktionary", "web facts", "conceptnet", "photos", "sentences"]
class Senses:
    """the sense of an adjective that fits the kind it is said of (see read_sides.py)"""
    def __init__(self, A):
        self.A = A; sides, fit = pickle.load(open(TMP / "sides.pkl", "rb")); self.said_of(sides); self.n, self.all = defaultdict(Counter), Counter()
        for x, q in sides.items():
            for t, who, road, _w in q:
                if who == "man" and A.S[t].rsplit(".", 2)[1] in "as":
                    for a in self.q(t):
                        self.all[a] += 1
                        for h in A.above(A.S[x]): self.n[h][a] += 1
        self.sum = {h: sum(c.values()) for h, c in self.n.items()}; self.tot = sum(self.all.values()); self.memo, self.sm, self.pm, self.pk = {}, {}, {}, {}
    def said_of(self, sides):
        """what each sense is said of, on the average: the things that people tagged it with, by their kinds and facts (never by the words of their definitions). A sense seldom met leans on the others of its quality. 85 in 100 right on tags left out,
        79 by the kind of thing alone, 64 by the usual sense (tmp/sense2.py)"""
        from scipy import sparse
        A = self.A; F = json.load(open(TMP / "facts_of.json")); keep = np.flatnonzero([f.split(":")[0] not in ("def", "wik", "wiki", "is", "look") and not f.startswith("net:") for f in F]); X = np.asarray(sparse.load_npz(TMP / "table.npz").tocsc()[:, keep] @ np.load(TMP / "fold.npz")["V"][keep]); self.X = (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)).astype(np.float32)
        self.use, C, Q = Counter(), defaultdict(lambda: np.zeros(X.shape[1])), defaultdict(lambda: np.zeros(X.shape[1])); g = np.zeros(X.shape[1])
        for x, q in sides.items():
            for t, who, _r, _w in q:
                if who == "man" and A.S[t].rsplit(".", 2)[1] in "as":
                    C[t] += self.X[x]; self.use[t] += 1; g += self.X[x]
                    for a in self.q(t): Q[a] += self.X[x]
        Q = {a: v / np.linalg.norm(v) for a, v in Q.items() if v.any()}; g = g / np.linalg.norm(g); self.mid = {}
        for t in range(len(A.S)):
            if A.S[t].rsplit(".", 2)[1] in "as": b = [Q[a] for a in self.q(t) if a in Q]; v = (C[t] if t in C else 0) + 3 * (np.mean(b, 0) if b else g); self.mid[t] = (v / np.linalg.norm(v)).astype(np.float32)
    def score(self, x, s): return {t: .3 * math.log(c) + 8 * float(self.X[x] @ self.mid[t]) + math.log(self.use[t] + .3) for t, c in s.items()}
    def q(self, t): return {self.A.axis[k][0] for k in self.A.side[t] if k not in self.A.gone} or {-1 - t}
    def senses(self, w):
        if w not in self.sm:
            self.sm[w] = {self.A.at[s.name()]: sum(l.count() for l in s.lemmas() if l.name().lower() == w.replace(" ", "_")) + .5 for s in self.A.wn.synsets(w.replace(" ", "_")) if s.pos() in "as"}
        return self.sm[w]
    def p(self, x, a, kappa=30):
        up = self.memo.get(x) or self.memo.setdefault(x, [h for h, _ in sorted(self.A.above(self.A.S[x]).items(), key=lambda t: -t[1]) if h in self.n])
        p = (self.all[a] + .5) / (self.tot + 1500)
        for h in up: p = (self.n[h][a] + kappa * p) / (self.sum[h] + kappa)
        return p
    def shares(self, x, w):
        if (x, w) not in self.pm:
            s = self.senses(w); l = self.score(x, s) if len(s) > 1 else {t: 0. for t in s}; z = max(l.values(), default=0); l = {t: math.exp(v - z) for t, v in l.items()}; z = sum(l.values()); self.pm[x, w] = [(t, v / z) for t, v in l.items() if v / z >= .15]
        return self.pm[x, w]
    def pick(self, x, w):
        if (x, w) not in self.pk:
            s = self.senses(w); self.pk[x, w] = None if not s else max(self.score(x, s).items(), key=lambda t: t[1])[0]
        return self.pk[x, w]

def see(A):
    """{(thing, axis): [[plus, minus] a source]} and the reasons"""
    S, at = A.S, A.at; P = Senses(A); noun = range(len(S)); seen, why = defaultdict(lambda: np.zeros((len(SRC), 2), np.float32)), defaultdict(list)
    def put(x, a, v, s, n, reason):
        if v and n > 0:
            seen[x, a][s][0 if v > 0 else 1] += n
            if len(why[x, a]) < 12: why[x, a].append((SRC[s], 1 if v > 0 else -1, round(float(n), 2), reason))
    def word(x, w, s, n, reason):
        for t, sh in P.shares(x, w):                              # a word with several meanings is shared among those that fit
            for a, (v, _y) in A.carry.get(t, {}).items(): put(x, a, v, s, n * sh, f"{reason} ({S[t]})")
    for x in noun:
        for a, e in A.own(x).items():
            for v, y in e: put(x, a, v, 0, 1, y)
        n = A.N[S[x]]
        for t in ({q.synset().name() for l in n.lemmas() for q in l.pertainyms()} if n.pos() == "r" else {q.synset().name() for l in n.lemmas() for q in l.derivationally_related_forms() if q.synset().pos() in "as"} if n.pos() == "v" else ()):
            for a, (v, y) in A.carry.get(at[t], {}).items(): put(x, a, v, 0, 1, f"{S[x]} comes from {t}: {y}")
    turn = {}                                                    # what Wiktionary says a thing is, where that is a word we know: a kind of it too
    for k in "01":
        for l in open(TMP / f"rw{k}.jsonl"):
            d = json.loads(l); x = at[d["x"]]
            for w, lem, tag, road in d["on"]:
                r = [q for q in road.split() if not q.startswith("COORDINATION")]
                if r in (["DESCRIPTION/down"], ["SUBORDINATION/down", "COMPLEMENT/down"]):
                    if tag == "ADJ" or tag == "NOUN" and P.senses(lem): word(x, lem, 1, 1, f'Wiktionary, {d["w"]}: "{w}"')
            turn.setdefault(x, []).append(d["kind"])
    # sources that speak of words: shared among the word's meanings as often as each is meant
    share = {}
    def of(w):
        if w not in share:
            q = [(at[s.name()], sum(l.count() for l in s.lemmas() if l.name().lower() == w.replace(" ", "_")) + (1. if n == 0 else .2)) for n, s in enumerate(A.wn.synsets(w.replace(" ", "_"), "n"))]; z = sum(c for _x, c in q); share[w] = [(x, c / z) for x, c in q if c / z > .15]
        return share[w]
    K = pickle.load(open(TMP / "know.pkl", "rb"))
    for w, q in K["ascent"].items():
        c = Counter()
        for r, b, n in q:
            if r == "HasProperty":
                b = b.split(" ")
                if len(b) == 1 or len(b) == 2 and A.wn.synsets(b[1], "n"): c[b[0]] += n
        for b, n in c.items():
            if P.senses(b):
                for x, sh in of(w): word(x, b, 2, n * sh, f'web, {w}: "{b}" {n} times')
    for w, q in K["net"].items():
        for b in {b for r, o, b, *_ in q if r in ("HasProperty", "RelatedTo") and o == "out" and " " not in b}:
            if P.senses(b) and not (A.wn.synsets(b, "n") and sum(l.count() for s in A.wn.synsets(b, "n") for l in s.lemmas() if l.name().lower() == b) > sum(P.senses(b).values())):
                for x, sh in of(w): word(x, b, 3, sh, f"ConceptNet, {w}: {b}")
    for s, F in ((4, A.photo), (5, A.text)):
        for x, c in F.items():
            if x in at:
                for w, n in c.items():
                    if P.senses(w): word(at[x], w, s, n, f'{SRC[s]}: "{w}" {n} times')
    return dict(seen), dict(why), turn

if __name__ == "__main__":
    A = Axes(); seen, why, turn = see(A); pickle.dump((seen, why, turn, {a: g for a, g in A.group.items()}, A.axis, {a: A.name(a) for a in A.group}), open(TMP / "seen.pkl", "wb"), protocol=4)
    c = Counter(); 
    for (x, a), m in seen.items():
        for s in range(len(SRC)): c[SRC[s]] += m[s].sum() > 0
    print(len(seen), "places with evidence;", c)
    # how do sources agree with one another
    for s in range(len(SRC)):
        print(SRC[s].ljust(12), [(SRC[t], round(float(np.mean(z)), 2), len(z)) for t in range(len(SRC)) if t != s for z in [[(m[s][0] > m[s][1]) == (m[t][0] > m[t][1]) for m in seen.values() if m[s][0] != m[s][1] and m[t][0] != m[t][1]]] if z])
    for w in ("lake.n.01", "queen.n.02", "poodle.n.01"):
        print(w, [(A.name(a), [(s, v, n, r[:40]) for s, v, n, r in e[:2]]) for (x, a), e in why.items() if x == A.at[w]][:14])
