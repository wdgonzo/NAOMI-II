"""USVS 5, pilot: an axis is a QUALITY (height, age, wealth); a pair of opposites is two places on it.   python scripts/build_axes.py [hide=share seed]

Which pairs of opposites speak of one quality is not written here. A merge needs two witnesses that know nothing of each other:
  noun     the wordnet files what the two pairs are called as nouns under one quality ("tallness" and "highness" are both height), or names one quality for both
  meaning  the definitions of their ends (and of those nouns) speak of the same, end by end, more than chance has it
  things   what texts call the one, they call the other as well - counted on different words
The side comes from meaning and things; if they contradict each other there is no merge. Photos are not used: they are the judge (check_axes.py)."""
import json
import math
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from read_glosses3 import wordnet_as_named          # noqa: E402

TMP = ROOT.parent / "tmp"


class Axes:
    def __init__(self, hide=0., seed=0, chance=.01, only=None):
        self.wn, self.N = wordnet_as_named()
        r = pickle.load(open(TMP / "ax_R.pkl", "rb"))
        self.S, self.end, self.side, self.says = r["S"], r["end"], r["side"], r["says"]
        self.at = {s: i for i, s in enumerate(self.S)}
        self.text, self.photo = pickle.load(open(TMP / "facts_w.pkl", "rb"))
        self.rng, self.hide, self.chance = random.Random(seed), hide, chance
        self.K = len(self.end)
        self.qualities()
        self.meanings()
        self.sayings(D_=None)
        self.words()
        self.tx = self.stand(self.text)
        self.middles()
        self.links()
        self.join()

    name = lambda self, k: "/".join(self.S[x].rsplit(".", 2)[0] for x in self.end[k])

    # ---- noun
    def above(self, n):
        out, todo = {n: 0}, [n]
        for y in todo:
            for h in self.N[y].hypernyms():
                if h.name() not in out:
                    out[h.name()] = out[y] + 1
                    todo.append(h.name())
        return out

    def nouns(self, s):
        return {d.synset().name() for l in self.N[s].lemmas() for d in l.derivationally_related_forms() if d.synset().pos() == "n" and "attribute.n.02" in self.above(d.synset().name())}

    def qualities(self):
        """{pair: {quality noun}}: those the wordnet names, and the noun under which it files what both ends are called, if it stands right above"""
        self.q, self.called = {}, {}
        for k, (i, j) in enumerate(self.end):
            a, b = self.S[i], self.S[j]
            q = {x.name() for s in (a, b) for x in self.N[s].attributes()}
            self.called[k] = na, nb = self.nouns(a), self.nouns(b)
            best = min(((u[h] + v[h], h) for x in na for y in nb for u, v in [(self.above(x), self.above(y))] for h in set(u) & set(v)), default=None)
            if best and best[0] <= 2:
                q.add(best[1])
            self.q[k] = q
        # a noun with more qualities filed beneath it than pairs on it (trait, condition, quality) is a family of qualities, not one: it bears no witness
        on, under = defaultdict(set), defaultdict(set)
        for k, q in self.q.items():
            for a in q:
                on[a].add(k)
        for k, q in self.q.items():
            for a in q:
                for h, d in self.above(a).items():
                    if d and k not in on.get(h, ()):
                        under[h].add(a)
        self.family = {a for a in on if len(on[a]) > 1 and len(under[a]) > len(on[a])}

    # ---- meaning
    def meanings(self):
        """each end as the words of its definition and of its noun's, weighed by how rare they are; the words by which the two ends of many pairs differ (great, little ...) tell the side, not the quality"""
        from build_usvs3 import definitions
        D = definitions(self.at)
        df = Counter(w for x in D for w in {t for t, *_ in D[x][1]})
        n = len(D)
        self.told = {x: {t for t, *_ in D[x][1] if self.S[t].rsplit('.', 2)[1] == 'n'} for x in D}

        def bag(s, extra):
            c = Counter()
            for y in {s, *extra}:
                for t in {t for t, *_ in D.get(self.at[y], ((), ()))[1]}:
                    c[t] += math.log(n / df[t])
            c[self.at[s]] += math.log(n)
            for e in extra:
                c[self.at[e]] += math.log(n)
            return c
        self.bag = {}
        for k, (i, j) in enumerate(self.end):
            na, nb = self.called[k]
            self.bag[k] = bag(self.S[i], na), bag(self.S[j], nb)
        cos = lambda a, b: sum(v * b[t] for t, v in a.items() if t in b) / math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
        self.cos = cos
        rng = random.Random(1)
        self.by_chance = np.sort([self.alike(*rng.sample(range(self.K), 2))[0] for _ in range(40000)])

    def alike(self, k, l):
        """(how alike the two pairs are as a whole, which way round: + the first ends belong together)"""
        (a, b), (c, d) = self.bag[k], self.bag[l]
        same, turned = self.cos(a, c) + self.cos(b, d), self.cos(a, d) + self.cos(b, c)
        return max(same, turned), same - turned

    # ---- which way round
    def sayings(self, D_):
        """each end as what its definition SAYS on every scale, a turning word ("not") in front turning it: tall is great and high, low is small. Tried on pairs that have the same words on both ends
        (hot and cold of weather, of temper), where the words tell the side: the rougher likeness of content counts only from where it is right 95 times in 100"""
        from build_usvs3 import definitions, in_front, joining, turners, wordnet
        E, D, J = wordnet()[1], definitions(self.at), joining()
        T = turners(E, D, J)
        self.prof = {}
        for x in {x for e in self.end for x in e}:
            w, l = D.get(x, ((), ()))
            f, best, p = in_front(w, l, J), {}, Counter(self.side[x])
            for t, c, _who, i, _n in l:
                if c > best.get(i, (0, 0))[0]:
                    best[i] = c, t
            for i, (_c, t) in best.items():
                for k, v in self.side[t].items():
                    p[k] += -v if any(z in T for z in f.get(i, ())) else v
            self.prof[x] = p
        use = Counter(q for p in self.prof.values() for q in p)
        self.weigh = {q: 1 / math.log(2 + n) for q, n in use.items()}
        lem = [{l.name().lower() for l in self.N[s].lemmas()} for s in self.S]
        self.lem = lem
        idx, self.tried = defaultdict(list), {}
        for k, (i, j) in enumerate(self.end):
            for a in lem[i]:
                for b in lem[j]:
                    idx[tuple(sorted((a, b)))].append(k)
        for ks in idx.values():
            for k in ks:
                for l in ks:
                    if k < l and not set(self.end[k]) & set(self.end[l]) and (w := self.by_word(k, l)):
                        self.tried[k, l] = w
        q = sorted(((abs(v), (v > 0) == (s > 0)) for (k, l), s in self.tried.items() if (v := self.alike(k, l)[1])), reverse=True)
        self.sure = min((v for n, (v, _r) in enumerate(q) if np.mean([r for _v, r in q[:n + 1]]) >= .95), default=9)
        r = [(w, s) for (k, l), s in self.tried.items() if (w := self.way(k, l, word=False)[0])]
        self.side_right = len(self.tried), len(r), float(np.mean([w == s for w, s in r]))

    def by_word(self, k, l):
        (i, j), (u, v), L = self.end[k], self.end[l], self.lem
        same, turned = len(L[i] & L[u]) + len(L[j] & L[v]), len(L[i] & L[v]) + len(L[j] & L[u])
        return 0 if bool(same) == bool(turned) else 1 if same else -1

    def way(self, k, l, word=True):
        """(+1 the first ends belong together / -1 / 0 not known, why)"""
        (a, b), (c, d) = [[self.prof[x] for x in self.end[y]] for y in (k, l)]
        s = sum((a[q] - b[q]) * (c[q] - d[q]) * self.weigh[q] for q in (set(a) | set(b)) & (set(c) | set(d)))
        if abs(s) > 1e-9:
            return (1 if s > 0 else -1), "what they are said to be"
        v = self.alike(k, l)[1]
        if abs(v) >= self.sure:
            return (1 if v > 0 else -1), "content"
        w = self.by_word(k, l) if word else 0
        return w, "the same word" if w else ""

    # ---- things
    def words(self):
        usual = {}
        for s in self.S:
            if self.N[s].pos() in "as":
                for n, l in enumerate(self.N[s].lemmas()):
                    w = l.name().lower().replace("_", " ")
                    usual[w] = max(usual.get(w, (-1, 0, "")), (l.count(), -int(s.rsplit(".", 1)[1]), s))
        self.word = {w: u[2] for w, u in usual.items()}
        self.of = defaultdict(list)                             # word -> [(pair, side)]
        for w, s in self.word.items():
            for k, v in self.side[self.at[s]].items():
                self.of[w].append((k, 1 if v > 0 else -1))

    def stand(self, facts):
        """{pair: {thing: {word: signed times}}}"""
        out = defaultdict(lambda: defaultdict(dict))
        for x, c in facts.items():
            for w, n in c.items():
                for k, v in self.of.get(w, ()):
                    out[k][x][w] = v * n
        return out

    def agree(self, st, k, l, least=8):
        """(share of things that stand on the same side of both, how many, how unlikely), by different words, 0 being the average of all things. None if too few"""
        A, B = st.get(k, {}), st.get(l, {})
        wa, wb = {w for c in A.values() for w in c}, {w for c in B.values() for w in c}
        both = wa & wb
        x = []
        for t in set(A) & set(B):
            p = []
            for M in (A, B):
                c = [n for w, n in M[t].items() if w not in both]
                p.append((sum(n for n in c if n > 0), -sum(n for n in c if n < 0)))
            if all(sum(q) for q in p):
                x.append([math.log((q[0] + .5) / (q[1] + .5)) for q in p])
        if len(x) < least:
            return None
        x = np.array(x)
        x = x - np.median(x, 0)
        s = x[:, 0] * x[:, 1]
        s = s[s != 0]
        if len(s) < least:
            return None
        n, y = len(s), int((s > 0).sum())
        return y / n, n, 2 * min(sum(math.comb(n, i) for i in range(y, n + 1)), sum(math.comb(n, i) for i in range(0, y + 1))) / 2 ** n

    # ---- three-way sets
    lean = staticmethod(lambda c: abs(c[0] - c[1]) / (sum(c) or 1))

    def middles(self):
        """a, b and c, each the opposite of the others (early, middle, late): the one as near to the one as to the other stands between them, and only the outer pair is a pair"""
        near = defaultdict(set)
        pair = {}
        for k, (i, j) in enumerate(self.end):
            near[i].add(j), near[j].add(i)
            pair[i, j] = pair[j, i] = k
        one = {}
        for k, (i, j) in enumerate(self.end):
            one[i], one[j] = self.bag[k]
        self.middle, self.gone = {}, set()                      # middle word -> [pair it stands in the middle of]
        for a, b in sorted(pair):
            for c in near[a] & near[b]:
                if a < b < c:
                    m = min((a, b, c), key=lambda x: (self.lean([self.cos(one[x], one[y]) for y in (a, b, c) if y != x]), x))
                    o = [y for y in (a, b, c) if y != m]
                    self.middle.setdefault(m, []).append(pair[o[0], o[1]])
                    self.gone |= {pair[m, y] for y in o}
        for m in self.middle:
            self.middle[m] = [k for k in self.middle[m] if k not in self.gone]

    # ---- joining
    def links(self):
        g = defaultdict(set)
        for k, q in self.q.items():
            for a in q:
                g[a].add(k)
        cand = {(k, l) for v in g.values() for k in v for l in v if k < l}
        inv = defaultdict(set)                                  # pairs whose definitions share a rare meaning at all
        for k, (a, b) in self.bag.items():
            for t, v in (a + b).items():
                inv[t].add(k)
        cand |= {(k, l) for t, v in inv.items() if len(v) < 40 for k in v for l in v if k < l}
        self.link = {}
        for k, l in sorted(cand):
            if k in self.gone or l in self.gone:
                continue
            noun = sorted((self.q[k] & self.q[l]) - self.family)
            m, (way, how) = self.alike(k, l)[0], self.way(k, l)
            pm = 1 - np.searchsorted(self.by_chance, m) / len(self.by_chance)
            t = self.agree(self.tx, k, l)
            wm = way
            wt = 0 if t is None or t[2] > self.chance else 1 if t[0] > .5 else -1
            mean = pm < self.chance and wm
            if bool(noun) + bool(mean) + bool(wt) < 2 or mean and wt and wm != wt:
                continue
            if noun or m > .5:                                  # without a noun in common they have to say much the same
                self.link[k, l] = wm if mean else wt, noun, round(float(m), 2), t, how
        if self.hide:
            hid = self.rng.sample(sorted(self.link), int(len(self.link) * self.hide))
            self.hidden = {e: self.link.pop(e) for e in hid}

    def join(self):
        """pairs that hang together are one axis; a link that would make a pair its own opposite is left out and written down"""
        top, sg = list(range(self.K)), [1] * self.K

        def find(k):
            s = 1
            while top[k] != k:
                s *= sg[k]
                k = top[k]
            return k, s
        self.clash = []
        for (k, l), v in sorted(self.link.items(), key=lambda t: (-len(t[1][1]), -t[1][2])):
            (a, s), (b, u) = find(k), find(l)
            if a != b:
                top[b], sg[b] = a, s * u * v[0]
            elif s * u != v[0]:
                self.clash.append((self.name(k), self.name(l), v))
        self.axis = {k: find(k) for k in range(self.K)}         # pair -> (axis, side)
        self.group = defaultdict(list)
        for k, (a, _s) in self.axis.items():
            if k not in self.gone:
                self.group[a].append(k)
        self.carriers()

    # ---- who carries a side
    def carriers(self):
        """{meaning: {axis: (side, because)}}: the ends, what the wordnet puts beside them, and what they and theirs are called as nouns ("tallness", and under it ...)"""
        self.carry = defaultdict(dict)

        def give(x, k, v, why):
            a, s = self.axis[k]
            if a in self.carry[x] and self.carry[x][a][0] * v * s < 0:
                self.carry[x][a] = 0, "both"                    # it is called so on either side: it tells none
            else:
                self.carry[x].setdefault(a, (v * s, why))
        for x, q in enumerate(self.side):
            for k, v in q.items():
                if k not in self.gone:
                    give(x, k, 1 if v > 0 else -1, self.S[x] + " is " + self.S[self.end[k][v < 0]])
        kids = defaultdict(list)
        for x, s in enumerate(self.S):
            if self.N[s].pos() == "n":
                for h in self.N[s].hypernyms():
                    kids[h.name()].append(s)
        for k in range(self.K):
            if k in self.gone:
                continue
            for v, ns in zip((1, -1), self.called[k]):
                for n in ns:
                    if n in self.q[k]:
                        continue                                # height is what tallness is called as well: it names the axis, not a side
                    todo = [n]
                    for y in todo:
                        give(self.at[y], k, v, f"{y} is the noun of {self.S[self.end[k][v < 0]]}")
                        todo += [z for z in kids[y] if z not in todo and z not in self.q[k]]
        for x, q in enumerate(self.side):                       # and the nouns of the words beside it (wealthy: wealth)
            if self.N[self.S[x]].pos() == "s":
                for l in self.N[self.S[x]].lemmas():
                    for d in l.derivationally_related_forms():
                        if d.synset().pos() == "n":
                            for k, v in q.items():
                                if k not in self.gone and d.synset().name() not in self.q[k]:
                                    give(self.at[d.synset().name()], k, 1 if v > 0 else -1, f"{d.synset().name()} is the noun of {self.S[x]}")
        # a noun filed under the quality whose own definition says a side ("the state of being rich")
        beneath = defaultdict(set)
        for k, q in self.q.items():
            if k not in self.gone:
                for a in q - self.family:
                    beneath[a].add(k)
        for x, s in enumerate(self.S):
            if self.N[s].pos() == "n" and x in self.says:
                up = self.above(s)
                for a in set(up) & set(beneath):
                    for k, v, t in self.says[x]:
                        if k in beneath[a]:
                            give(x, k, 1 if v > 0 else -1, f"{s} is a {a} said to be {self.S[t]}")

    def own(self, x):
        """{axis: [(side, because)]} of a thing by its own definition: what stands before the word for its kind, and what the project's reader finds hanging on that word (sides.pkl, senses chosen by
        what fits the kind). Only what hangs on the kind itself is said of the thing: "having large leaves" makes no large plant"""
        if not hasattr(self, "sides"):
            self.sides, self.fit = pickle.load(open(TMP / "sides.pkl", "rb"))
            self.memo = {}
            # the word a definition turns on, where it is not the kind the wordnet files the thing under ("fiancee: a WOMAN who is engaged"), in the sense people tagged or the usual one
            from build_usvs3 import definitions
            D, self.turns = definitions(self.at), {}
            for l in open(TMP / "rk_root.jsonl"):
                d = json.loads(l)
                y = self.at[d["x"]]
                t = [(c, t) for t, c, _w, i, _n in D.get(y, ((), ()))[1] if D[y][0][i].lower() in d["top"] and self.S[t].rsplit(".", 2)[1] == "n" and t != y]
                if t:
                    self.turns[y] = max(t)[1]
        out, met = defaultdict(list), set()

        def say(t, how):
            if t not in met:
                met.add(t)
                for a, (v, why) in self.carry.get(t, {}).items():
                    if v:
                        out[a].append((v, f"{how} {self.S[t]}: {why}"))
        for k, v, t in self.says.get(x, ()):
            f = self.fit.get((x, t), t)
            if v * self.side[t].get(k, 0) > 0:
                say(f, "said to be")
            elif k not in self.gone and f == t:                 # "not", "lacking" stood before it
                out[self.axis[k][0]].append(((1 if v > 0 else -1) * self.axis[k][1], f"said not to be {self.S[t]}"))
        for t, _who, road, _w in self.sides.get(x, ()):
            r = [q for q in road.split() if not q.startswith("COORDINATION") and q != "DESCRIPTION/up"]
            adj = self.S[t].rsplit(".", 2)[1] in "as"
            if adj and r in ([], ["DESCRIPTION/down"], ["SUBORDINATION/down", "COMPLEMENT/down"], ["SUBORDINATION/down"]):
                say(t, "said to be")
            elif not adj and r in (["SUBORDINATION/down", "OBJECT/down"], ["SUBORDINATION/down", "SUBJECT/down"], ["MODIFICATION/down", "PREPOSITION/down"]):
                say(t, "its definition speaks of")
        for a, (v, why) in self.carry.get(x, {}).items():
            if v:
                out[a].append((v, why))
        return out

    def known(self, x):
        """its own, and all that its kinds have on axes where it says nothing itself, the nearest kind first; a thing named to say what sort it is ("a woman waiter") is a kind of it as well"""
        if hasattr(self, "memo") and x in self.memo:
            return self.memo[x]
        out = dict(self.own(x))
        self.memo[x] = out
        side = [t for t, _w, r, _l in self.sides.get(x, ()) if r == "DESCRIPTION/down" and self.S[t].rsplit(".", 2)[1] == "n" and t != x]
        above = [self.at[h.name()] for h in self.N[self.S[x]].hypernyms() + self.N[self.S[x]].instance_hypernyms()]
        if x in self.turns:
            side = side + [self.turns[x]]
        got = defaultdict(list)
        for h, via in [(h, "its kind") for h in above] + [(h, "it is said to be a") for h in side]:
            for a, e in self.known(h).items():
                v = sum(t[0] for t in e)
                if a not in out and v:
                    got[a].append((1 if v > 0 else -1, f"{via} {self.S[h]}: {e[0][1]}"))
        out.update({a: e for a, e in got.items() if len({v for v, _ in e}) == 1})
        return out


if __name__ == "__main__":
    A = Axes()
    G = sorted(A.group.values(), key=len, reverse=True)
    print(A.K, "pairs,", len(G), "axes,", sum(len(g) > 1 for g in G), "of several pairs,", len(A.link), "links, clashes", len(A.clash), A.clash[:6])
    for g in G:
        if len(g) > 1:
            print(len(g), sorted({q for k in g for q in A.q[k]})[:4], [A.name(k) + ("" if A.axis[k][1] > 0 else " (turned)") for k in g][:14])
