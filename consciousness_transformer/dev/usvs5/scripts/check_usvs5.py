"""One page about any built space, the only judge of the next version:   python scripts/check_usvs5.py FOLDER [--tests /tmp/res] [--json OUT]

What is asked and why it cannot be had cheaply:
1. sums (b - a + c = d) on the pairs of data/usvs3/pairs_v5.json. The senses are fixed in the file, every meaning of the file is among the answers whether or not it was
   met in text, and a meaning that the space lacks counts as wrong instead of being left out. Beside each sum stands what one gets without reckoning (c alone, b alone) and
   what the step of ANOTHER quality gives (it must do worse). Only the gain counts. Its range is over pairs, for questions that share a pair are not independent.
   A pair counts as free if the wordnet has no link between its two and neither stands in the definition of the other. The headline is the free pairs.
2. overlap: what a meaning has beyond its kind, how much of it other meanings outside that kind have too, and whether members of a kind can be put in order on a common scale.
3. opposites that the wordnet does not list.   4. three- and two-word sums.   5. kind of.   6. likeness as people rate it, beside the bare tree of kinds.
Every dimension is weighted by how rare it is (log of meanings / holders), as in the older checks.

Half of all material is locked. ``--locked "who ordered it and why"`` runs that half instead and writes the look down in data/usvs3/pairs_v5_looks.jsonl: once, for a finished version."""
import argparse, datetime, gzip, hashlib, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from check_sums3 import load
from check_usvs3 import auc
from read_glosses3 import wordnet_as_named
FILE, MARKS = ROOT / "data/usvs3/pairs_v5.json", ROOT / "data/usvs3/marks_v5.json"
POINTERS = "hypernyms instance_hypernyms member_holonyms substance_holonyms part_holonyms attributes entailments causes also_sees verb_groups similar_tos topic_domains region_domains usage_domains".split()
CLASH = -.02            # a cosine below this is a clash, as in check_usvs3.py


def half(*words):
    return "dev" if hashlib.md5("|".join(("usvs5",) + words).encode()).digest()[0] % 2 else "locked"


class Judge:
    def __init__(self, folder, part, tests):
        self.M, self.ids, self.axes = load(Path(folder))
        self.M = self.M.tocsr()
        self.wn, self.syn = wordnet_as_named()
        self.at = {s: i for i, s in enumerate(self.ids)}
        self.df = np.bincount(self.M.indices, minlength=self.M.shape[1])
        self.w = np.log((len(self.ids) + 1) / (self.df + 1))
        self.W = (self.M @ sparse.diags(self.w)).tocsr()
        self.nothing = sparse.csr_matrix((1, self.M.shape[1]))
        self.data, self.part, self.tests, self.rng, self.out = json.loads(FILE.read_text()), part, Path(tests), np.random.default_rng(0), {}
        self.num = {}           # the figures that have marks
        self.links = defaultdict(set)
        for s in self.syn.values():
            for t in [t for p in POINTERS for t in getattr(s, p)()] + [x.synset() for l in s.lemmas() for x in l.antonyms() + l.derivationally_related_forms() + l.pertainyms()]:
                self.links[s.name()].add(t.name()); self.links[t.name()].add(s.name())
        self.named = defaultdict(set)
        with gzip.open(ROOT / "data/usvs3/gloss_links.json.gz", "rt") as f:
            for l in f:
                d = json.loads(l)
                for t in d["links"]:
                    self.named[d["of"]].add(t[0]); self.named[t[0]].add(d["of"])

    def say(self, what, v):
        self.out[what] = v
        print(f"  {what:74s} {v}", flush=True)

    def rows(self, senses, m=None):
        """Points of meanings; one that the space lacks is nothing at all."""
        m = self.W if m is None else m
        return sparse.vstack([m[self.at[s]] if s in self.at else self.nothing for s in senses]).tocsr()

    def unit(self, senses):
        m = self.rows(senses)
        return (sparse.diags(1 / np.maximum(np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel()), 1e-12)) @ m).tocsr()

    def marks(self):
        """The figures that count, beside the marks set for them."""
        d = json.loads(MARKS.read_text())
        print("MARKS (" + d["_doc"].split(".")[0] + ")")
        for name, way, mark, why in d["marks"]:
            if name in self.num:
                v = float(self.num[name])
                print(f"  {'met   ' if (v >= mark if way == 'at least' else v <= mark) else 'MISSED'} {name:44s} {v:9.3f}   {way} {mark:<5}  {why}")

    def link(self, a, b):
        return "linked" if b in self.links[a] else "named" if b in self.named[a] else "free"

    # ------------------------------------------------------------------------------------------------------------------ 1
    def sums(self):
        from naomi.words import GIVEN
        often, every = GIVEN.of("en").in_text(), {s for q in self.data["qualities"].values() for p in q["pairs"] + [q["ends"]] for s in p}
        pool = sorted(every | {n for n, s in self.syn.items() if any(l.count() or often.get(l.name(), 0) for l in s.lemmas())})
        where = {s: i for i, s in enumerate(pool)}
        Q = {k: [p for p in q["pairs"] if half(k, *p) == self.part] for k, q in self.data["qualities"].items()}
        said = sorted({s for k, ps in Q.items() for p in ps + [self.data["qualities"][k]["ends"]] for s in p})
        S = dict(zip(said, (self.unit(pool) @ self.rows(said).T).toarray().T))         # how near every answer lies to each meaning asked about: a sum of points is a sum of these
        kinds = [self.link(*p) for ps in Q.values() for p in ps]
        print(f"1. SUMS, {len(kinds)} pairs of the {self.part} half ({', '.join(f'{kinds.count(k)} {k}' for k in ('free', 'named', 'linked'))}); {len(pool)} answers to choose from; lacking in this space: {[s for s in said if s not in self.at] or 'none'}")

        def rank(v, d, out):
            """At which place the right answer comes, those of the question left out; ties share their places."""
            x = v[where[d]]
            o = v[[where[s] for s in out]]
            return 1 + int((v > x).sum()) - int((o > x).sum()) + (int((v == x).sum()) - 1 - int((o == x).sum())) / 2
        step = lambda k, i, turn: Q[k][i][::-1] if turn else Q[k][i]
        rec, best, names = [], [], list(Q)
        for n, k in enumerate(names):
            others = [(o, i) for o in names[n + 1:] + names[:n] for i in range(len(Q[o]))]
            for j in range(len(Q[k])):
                for turn in (0, 1):
                    c, d = step(k, j, turn)
                    e = self.data["qualities"][k]["ends"][::-1 if turn else 1]
                    told = rank(S[e[1]] - S[e[0]] + S[c], d, {c, *e})
                    more = [step(k, i, turn) for i in range(len(Q[k])) if i != j]
                    mean = rank(sum(S[b] - S[a] for a, b in more) / len(more) + S[c], d, {c})
                    for i in range(len(Q[k])):
                        a, b = step(k, i, turn)
                        if i == j or a.split(".")[-2] not in ("as" if c.split(".")[-2] in "as" else c.split(".")[-2]) or {a, b} & {c, d}:
                            continue
                        o, x = others[(i * 7 + j * 13 + turn) % len(others)]
                        u, w = step(o, x, turn)
                        out = {a, b, c}
                        alone = rank(S[c], d, out)
                        v = S[b] - S[a] + S[c]
                        r = rank(v, d, out)
                        rec.append((n, i, j, self.link(c, d), r, alone, rank(S[b], d, out), rank(S[w] - S[u] + S[c], d, out | {u, w} - {d}), told, mean))
                        best.append((k, a, b, c, d, r, alone, out))
        link = np.array([r[3] for r in rec])
        R = np.array([r[4:] for r in rec])
        n, i, j = (np.array([r[x] for r in rec]) for x in range(3))

        def score(use, w, five=False):
            """Every quality counts alike: share right of sum, c alone, b alone, step of another quality, told by the quality's own two ends, step meant over all other pairs of the quality."""
            h = R[use] <= (5 if five else 1)
            g = [(h[n[use] == q] * w[use][n[use] == q, None]).sum(0) / w[use][n[use] == q].sum() for q in np.unique(n[use]) if w[use][n[use] == q].sum() > 0]
            return np.mean(g, 0)
        gain = lambda s: s[0] - max(s[1], s[2])
        for name, use in (("free", link == "free"), ("named in a definition", link == "named"), ("linked", link == "linked")):
            if not use.any():
                continue
            draws = []
            for _ in range(400):
                w = np.ones(len(rec))
                for q in range(len(names)):
                    m = len(Q[names[q]])
                    t, at_ = np.bincount(self.rng.integers(m, size=m), minlength=m), n == q
                    w[at_] = t[i[at_]] * t[j[at_]]
                draws.append([gain(score(use, w, f)) for f in (False, True)])
            lo, hi = np.percentile(draws, (2.5, 97.5), axis=0)
            for f, word in enumerate(("first", "in five")):
                s = score(use, np.ones(len(rec)), bool(f))
                self.say(f"{name}, {word}: sum | c alone | b alone | other quality's step", " | ".join(f"{x:.3f}" for x in s[:4]))
                self.say(f"{name}, {word}: GAIN of the sum (range over pairs)", f"{gain(s):+.3f} ({lo[f]:+.3f} to {hi[f]:+.3f})")
                if name == "free":
                    self.num[f"gain {word}, free pairs"] = gain(s)
                    self.num[f"gain {word}, low end of the range"] = lo[f]
                    self.num[f"sum over another quality's step, {word}"] = s[0] - s[3]
        use = link == "free"
        up = lambda x: float(np.mean([(np.sign(R[use, 1] - R[use, x])[n[use] == q]).mean() for q in np.unique(n[use])]))
        self.say("free: right answer comes nearer than with c alone, less further off", f"own step {up(0):+.2f}, other quality's step {up(3):+.2f} (0 = the step tells nothing)")
        self.num["own step brings the right answer nearer"] = up(0)
        s = score(use, np.ones(len(rec)), True)
        self.say("free, in five: told by the quality itself (dog + young - grown)", f"{s[4]:.3f} against {max(s[1], s[2]):.3f}")
        self.say("free, in five: with the mean step of all the other pairs of the quality", f"{s[5]:.3f} against {max(s[1], s[2]):.3f}")
        one = {names[q]: [round(float((R[use & (n == q)][:, x] <= 5).mean()), 2) for x in (0, 1, 2)] for q in np.unique(n[use])}
        self.say("free, in five, each quality: sum, c alone, b alone", "")
        for q in range(0, len(one), 5):
            print("     ", "   ".join(f"{k} {v[0]:.2f} {v[1]:.2f} {v[2]:.2f}" for k, v in list(one.items())[q:q + 5]))
        self.out["each quality"] = one
        self.num["qualities with a gain of .05 or more, share"] = np.mean([v[0] - max(v[1:]) >= .05 for v in one.values()])
        # does one quality step the same way everywhere?
        al = [(q, p) for q, k in enumerate(names) for p in Q[k] if self.link(*p) == "free"]
        D = self.unit([p[1] for _q, p in al]) - self.unit([p[0] for _q, p in al])
        D = sparse.diags(1 / np.maximum(np.sqrt(np.asarray(D.multiply(D).sum(1)).ravel()), 1e-12)) @ D
        C, q = (D @ D.T).toarray(), np.array([x for x, _p in al])
        a, b = np.triu_indices(len(al), 1)
        self.num["steps of one quality point the same way"] = auc(C[a, b][q[a] == q[b]], C[a, b][q[a] != q[b]])
        self.say("free: steps of one quality point the same way (area against others; .5 = no)", round(self.num["steps of one quality point the same way"], 3))
        pick = [best[x] for x in np.where(link == "free")[0]]
        good = [x for x in pick if x[5] <= 1 < x[6]]
        for word, l in (("right, and not by c alone", good), ("wrong", [x for x in pick if x[5] > 5])):
            for x in [l[int(y)] for y in np.linspace(0, len(l) - 1, 5)] if l else ():
                top = [pool[y] for y in np.argsort(-(S[x[2]] - S[x[1]] + S[x[3]]))[:8] if pool[y] not in x[7]][:3]
                print(f"      {word}: {x[2]} - {x[1]} + {x[3]} = {', '.join(top)}" + ("" if x[5] <= 1 else f"; should be {x[4]}, at place {x[5]:.0f}"))

    # ------------------------------------------------------------------------------------------------------------------ 2
    def overlap(self):
        print("2. OVERLAP: what sets a meaning apart from its kind")
        nouns = [n for n, s in self.syn.items() if s.pos() == "n" and n in self.at and any(h.name() in self.at for h in s.hypernyms()) and any(l.count() for l in s.lemmas())]
        nouns = [nouns[x] for x in self.rng.permutation(len(nouns))[:3000]]
        C, below, keep, none, some, tally, value = self.M.tocsc(), {}, [], 0, 0, np.zeros(3), np.zeros(3)

        def under(s):
            if s not in below:
                below[s] = {self.at[x.name()] for x in self.syn[s].closure(lambda y: y.hyponyms() + y.instance_hyponyms()) if x.name() in self.at} | {self.at[s]}
            return below[s]
        for s in nouns:
            ups = [h.name() for h in self.syn[s].hypernyms() if h.name() in self.at]
            mine = {int(k): v for k, v in zip(self.M[self.at[s]].indices, self.M[self.at[s]].data) if v}
            kind = {}
            for h in ups:
                kind.update({int(k): v for k, v in zip(self.M[self.at[h]].indices, self.M[self.at[h]].data) if v})
            keep.append(np.mean([mine.get(k, 0) * v > 0 for k, v in kind.items()]) if kind else 1)
            more = {k: v for k, v in mine.items() if kind.get(k, 0) * v <= 0}
            none += not more
            own, mine_only = under(s), False
            kin = set().union(*(under(h) for h in ups), {self.at[x.name()] for x in self.syn[s].closure(lambda y: y.hypernyms()) if x.name() in self.at})
            for k, v in more.items():
                have = [] if self.df[k] > len(kin) + 3 else C.indices[C.indptr[k]:C.indptr[k + 1]]
                away = 9 if self.df[k] > len(kin) + 3 else sum(int(x) not in kin for x in have)
                kindly = 0 if away >= 3 else 1 if any(int(x) not in own for x in have) else 2
                tally[kindly] += 1
                value[kindly] += (v * self.w[k]) ** 2
                mine_only |= kindly == 2
            some += mine_only
        self.say("has all that its kind has (mean share of the kind's dimensions kept)", round(float(np.mean(keep)), 3))
        self.say("adds nothing to its kind (share of meanings)", round(none / len(nouns), 3))
        self.say("of what is added: shared with 3+ outside the kind | kin or 1-2 | PRIVATE", " | ".join(f"{x:.2f}" for x in tally / tally.sum()))
        self.say("the same by what reckoning sees of it (squared length, rare ones weigh more)", " | ".join(f"{x:.2f}" for x in value / value.sum()))
        self.num.update({"kept of the kind": np.mean(keep), "private, share of the length added": value[2] / value.sum(), "meanings with a private dimension": some / len(nouns), "dimensions held by one meaning only": (self.df == 1).sum()})
        self.say("dimensions held by one meaning only", f"{int((self.df == 1).sum())} of {int((self.df > 0).sum())}")
        self.say("meanings that have a private dimension", round(some / len(nouns), 3))
        pairs = []
        for s in nouns[:1500]:
            sis = [y.name() for h in self.syn[s].hypernyms() for y in h.hyponyms() if y.name() != s and y.name() in self.at]
            if sis:
                pairs.append((s, sis[self.rng.integers(len(sis))]))
        a, b = (self.rows(x, self.M) for x in zip(*pairs))
        both = (a != 0).multiply(b != 0)
        self.say("any two sisters have a value of different size on some common dimension", round(float((np.asarray(both.multiply(a != b).sum(1)).ravel() > 0).mean()), 3))
        T, rows = np.zeros(3), []
        for g in self.data["siblings"]:
            e = [x.toarray().ravel() for x in self.rows(self.data["qualities"][g["quality"]]["ends"])]
            axis, ends = e[1] / max(np.linalg.norm(e[1]), 1e-12) - e[0] / max(np.linalg.norm(e[0]), 1e-12), e[0] * e[1] < 0
            in_ = [(t, s) for t, l in enumerate(g["order"]) for s in l if half(g["quality"], s) == self.part]
            V = self.rows([s for _t, s in in_]).toarray()
            got = np.zeros(3)
            for x, (t, _s) in enumerate(in_):
                for y, (u, _z) in enumerate(in_):
                    if t < u:
                        common = bool((V[x][ends] * V[y][ends] != 0).any())
                        far = (V[y] - V[x]) @ axis
                        got += [far > 1e-9, far < -1e-9, common]
                        T += [far > 1e-9, far < -1e-9, common]
            n = sum(t < u for t, _s in in_ for u, _z in in_)
            rows.append((g["kind"].split(".")[0], g["quality"], n, *got.astype(int)))
        n = sum(r[2] for r in rows)
        self.say(f"members of a kind in a known order ({n} pairs): right | wrong | cannot tell", " | ".join(f"{x / n:.2f}" for x in (T[0], T[1], n - T[0] - T[1])))
        self.num.update({"known order right": T[0] / n, "known order wrong": T[1] / n})
        self.say("   both have a value on the quality's own scale", round(float(T[2] / n), 3))
        print("      right-wrong of all:", "  ".join(f"{k}/{q} {r}-{w} of {m}" for k, q, m, r, w, _c in rows))

    # ------------------------------------------------------------------------------------------------------------------ 3
    def clash(self):
        print("3. OPPOSITES THAT THE WORDNET DOES NOT LIST (words; of all their meanings the two that have most to do with each other)")
        ids = lambda w, tag: [s.name() for s in self.wn.synsets(w, tag) if s.name() in self.at]
        for word, tag in (("adjective", "a"), ("noun", "n"), ("verb", "v")):
            got, sides = defaultdict(list), []
            for f in (("train",) if self.part == "dev" else ("val", "test")):
                for l in (self.tests / "AntSynNET/dataset" / f"{word}-pairs.{f}").read_text().splitlines():
                    x, y, opposite = l.split()
                    a, b = ids(x, tag), ids(y, tag)
                    if not a or not b or set(a) & set(b):
                        continue
                    ant = lambda s: {q.synset().name() for m in self.syn[s].lemmas() for q in m.antonyms()}
                    near = lambda ss: set(ss) | {t.name() for s in ss for t in self.syn[s].similar_tos()}
                    listed = any(ant(s) & near(b) for s in near(a))
                    if opposite == "0" or not listed:
                        got["near" if opposite == "0" else "unlisted"].append((a, b))
                        sides += [(a, b)]
            got["random"] = [(sides[x][0], sides[y][1]) for x, y in self.rng.integers(len(sides), size=(3000, 2)) if not set(sides[x][0]) & set(sides[y][1])]
            c = {}
            for k, ps in got.items():
                used = sorted({s for p in ps for q in p for s in q})
                U, at = self.unit(used), {s: x for x, s in enumerate(used)}
                c[k] = []
                for a, b in ps:
                    m = (U[[at[s] for s in a]] @ U[[at[s] for s in b]].T).toarray()
                    c[k].append(m.flat[abs(m).argmax()])
                c[k] = np.array(c[k])
            self.say(f"{word}s: clash among unlisted opposites ({len(c['unlisted'])}) | near ones | random", " | ".join(f"{(c[k] < CLASH).mean():.3f}" for k in ("unlisted", "near", "random")))
            self.num.update({f"{word}s: {t} clash": (c[k] < CLASH).mean() for k, t in (("unlisted", "unlisted opposites"), ("near", "near ones"), ("random", "random ones"))})
            self.say(f"{word}s: opposites lie lower than near ones | than random (area)", f"{auc(-c['unlisted'], -c['near']):.3f} | {auc(-c['unlisted'], -c['random']):.3f}")
        P = [(k, *p) for k, q in self.data["qualities"].items() for p in q["pairs"] if half(k, *p) == self.part and self.link(*p) == "free"]
        def against(ps):
            m = self.rows([p[0] for p in ps]).multiply(self.rows([p[1] for p in ps])).tocsr()
            return float((np.asarray((m < 0).sum(1)).ravel() > 0).mean())
        same = [(p[1], q[1]) for p in P for q in P if p[0] == q[0] and p[1] < q[1]] + [(p[2], q[2]) for p in P for q in P if p[0] == q[0] and p[2] < q[2]]
        other = [(p[1], q[2]) for p in P for q in P if p[0] != q[0]]
        self.say("our free pairs: the two ends differ in sign somewhere | same end | random", f"{against([p[1:] for p in P]):.3f} | {against(same):.3f} | {against([other[x] for x in self.rng.integers(len(other), size=2000)]):.3f}")

    # ------------------------------------------------------------------------------------------------------------------ 4
    def blends(self):
        print("4. SUMS OF WORDS, taken apart again among all usual meanings of their kind (easier with private dimensions: must not fall, proves little)")
        use = [n for n, s in self.syn.items() if n in self.at and any(l.count() for l in s.lemmas())]
        A, N = [s for s in use if s.split(".")[-2] in "as"], [s for s in use if s.split(".")[-2] == "n"]
        UA, UN = self.unit(A), self.unit(N)
        for word, k in (("two words (red ball)", 1), ("three words (big red ball)", 2)):
            a, n = np.array([self.rng.permutation(len(A))[:k] for _ in range(300)]), self.rng.integers(len(N), size=300)
            q = (self.rows([N[x] for x in n]) + sum(self.rows([A[x] for x in a[:, c]]) for c in range(k))).T
            top, thing = np.argsort(-(UA @ q).toarray(), axis=0)[:k].T, (UN @ q).toarray().argmax(0)
            found = np.mean([set(t) == set(x) and y == z for t, x, y, z in zip(top, a, thing, n)])
            self.num["big red ball" if k == 2 else "red ball"] = found
            self.say(f"{word}: all found first", round(float(found), 3))
        q = sum(self.rows([s]) for s in ("large.a.01", "red.s.01", "ball.n.01")).T
        print("      big red ball =", [A[x] for x in np.argsort(-(UA @ q).toarray().ravel())[:3]], [N[x] for x in np.argsort(-(UN @ q).toarray().ravel())[:2]])

    # ------------------------------------------------------------------------------------------------------------------ 5
    def kinds(self):
        print("5. KIND OF (built from the same links: shows only that it can be read off)")
        def held(a, b):
            """How much of what b is, by strength, a is too."""
            A, B = self.rows(a), self.rows(b)
            A, B = A.multiply(A > 0).tocsr(), B.multiply(B > 0).tocsr()
            return np.asarray(A.minimum(B).sum(1)).ravel() / np.maximum(np.asarray(B.sum(1)).ravel(), 1e-12)
        for tag, word in (("n", "things"), ("v", "doings")):
            use, T = [n for n, s in self.syn.items() if s.pos() == tag and n in self.at and s.hypernyms() and any(l.count() for l in s.lemmas())], []
            for s in (use[x] for x in self.rng.permutation(len(use))[:2000]):
                ups = {x.name() for x in self.syn[s].closure(lambda y: y.hypernyms())}
                up = sorted(u for u in ups if u in self.at)
                if not up:
                    continue
                u = up[self.rng.integers(len(up))]
                wrong = [y.name() for h in self.syn[u].hypernyms() for y in h.hyponyms() if y.name() not in ups | {s} and y.name() in self.at]
                if wrong:
                    T.append((s, u, wrong[self.rng.integers(len(wrong))]))
            s, u, w = zip(*T)
            right, wrong, back = held(s, u), held(s, w), held(u, s)
            self.say(f"{word} ({len(T)}): is a real kind of it rather than that kind's sister", round(float((right > wrong).mean()), 3))
            self.num[f"kind of, {word}"] = (right > wrong).mean()
            self.say(f"{word}: a dog is an animal more than an animal is a dog | what is held of each", f"{(right > back).mean():.3f} | {right.mean():.2f} {back.mean():.2f}")

    # ------------------------------------------------------------------------------------------------------------------ 6
    def likeness(self):
        print("6. LIKENESS as people rate it (order agreement; first meanings | best of all meanings | the bare tree of kinds, first meanings)")
        for name, tag in (("EN-SIMLEX-999", None), ("EN-SimVerb-3500", "v"), ("EN-WS-353-SIM", None), ("EN-WS-353-REL", None), ("EN-MEN-TR-3k", None)):
            first, best, tree, gold, lost = [], [], [], [], 0
            for l in (self.tests / "ewv/data/word-sim" / f"{name}.txt").read_text().splitlines():
                if not l.strip():
                    continue
                x, y, r = l.split()[:3]
                if half(*sorted((x, y))) != self.part:
                    continue
                far = lambda w: sorted(self.wn.synsets(w, tag), key=lambda s: -max([m.count() for m in s.lemmas() if m.name().lower() == w.lower()] or [0]))
                a, b = ([s for s in far(w) if s.name() in self.at] for w in (x, y))
                if not a or not b:
                    lost += 1
                    continue
                c = (self.unit([s.name() for s in a]) @ self.unit([s.name() for s in b]).T).toarray()
                first.append(c[0, 0]); best.append(c.max()); gold.append(float(r)); tree.append(a[0].path_similarity(b[0]) or 0)
            self.num[f"{name[3:]}, first meanings"] = spearmanr(first, gold)[0]
            self.say(f"{name[3:]} ({len(gold)} pairs, {lost} not in the space)", " | ".join(f"{spearmanr(v, gold)[0]:.3f}" for v in (first, best, tree)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--tests", default="/tmp/res")
    ap.add_argument("--json", default="")
    ap.add_argument("--only", default="sums overlap clash blends kinds likeness")
    ap.add_argument("--locked", default="", metavar="WHO AND WHY")
    a = ap.parse_args()
    print_ = hashlib.sha256((Path(a.folder) / "usvs.npz").read_bytes()).hexdigest()[:12]
    if a.locked:
        with (FILE.parent / "pairs_v5_looks.jsonl").open("a") as f:
            f.write(json.dumps({"when": datetime.datetime.now().isoformat(timespec="seconds"), "space": str(a.folder), "sha256": print_, "why": a.locked}) + "\n")
    J = Judge(a.folder, "locked" if a.locked else "dev", a.tests)
    nnz = np.diff(J.M.indptr)
    print(f"USVS JUDGE  {a.folder}  {print_}  half: {J.part}\n{len(J.ids)} meanings, {len(J.axes)} dimensions, values in a meaning: half have {int(np.median(nnz))} or fewer, mean {nnz.mean():.1f}")
    for part in a.only.split():
        getattr(J, part)()
    J.marks()
    if a.json:
        Path(a.json).write_text(json.dumps({"space": str(a.folder), "sha256": print_, "half": J.part, **J.out, "figures with marks": J.num}, indent=1, default=str))


if __name__ == "__main__":
    main()
