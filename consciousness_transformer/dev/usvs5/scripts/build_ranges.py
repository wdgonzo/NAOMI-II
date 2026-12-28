"""USVS 5, pilot: a scale is a line without ends, and a meaning has a PLACE and a WIDTH on it - or nothing, which is not the same as the middle.   python scripts/build_ranges.py

A scale is a pair of opposites of the wordnet: the one end word stands at +1, the other at -1, and nothing stops at them (tiny stands beyond small).
Where a place comes from (each is kept with its reason, see ``why``):
  rated     people rated the word (Glasgow norms, Scott et al. 2019, CC BY 4.0)
  measured  a mass, a height ... (Wikidata, CC0), laid onto the scale by the things that were rated as well
  said      its definition calls it so ("a very small dog"): that is meant among its kind, so it is so many widths from the middle of its kind
  kind      nothing is known but what kind it is: the place and the whole width of the kind
Which column of ratings speaks of which scale is not written here: it is the scale whose two sides, as definitions and opposites have them, the column tells apart best."""
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import linregress, spearmanr, ttest_ind

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from build_usvs3 import definitions, in_front, joining          # noqa: E402
from read_glosses3 import wordnet_as_named                      # noqa: E402

SOURCES = ROOT.parents[2] / "../sources"


class Ranges:
    def __init__(self, sources):
        self.wn, self.named = wordnet_as_named()
        self.S = sorted(self.named)
        self.at = {s: i for i, s in enumerate(self.S)}
        self.sources = Path(sources)
        self.up = [[self.at[h.name()] for h in self.named[s].hypernyms() + self.named[s].instance_hypernyms()] for s in self.S]
        self.down = defaultdict(list)
        for i, hs in enumerate(self.up):
            for h in hs:
                self.down[h].append(i)
        self.scales()
        self.said()
        self.rated()
        self.measured()

    def above(self, x):
        out, todo = {}, [(x, 0)]
        for y, n in todo:
            for h in self.up[y]:
                if h not in out:
                    out[h] = n + 1
                    todo.append((h, n + 1))
        return out

    def scales(self):
        """Pairs of opposites; those that share a word are one scale only if all of them fit on two sides."""
        S, near = self.named, defaultdict(set)
        for s in self.S:
            if S[s].pos() == "a":
                for l in S[s].lemmas():
                    for a in l.antonyms():
                        near[self.at[s]].add(self.at[a.synset().name()])
        self.end, self.side = [], [{} for _ in self.S]          # side: meaning -> {scale: sign}
        for i in sorted(near):
            for j in sorted(near[i]):
                if i < j:
                    self.end.append((j, i))                     # one scale for each pair: joining pairs that share a word is what mixed "experienced" into size
                    self.side[j][len(self.end) - 1], self.side[i][len(self.end) - 1] = 1, -1
        for s in self.S:
            if S[s].pos() == "s":
                for h in S[s].similar_tos():
                    for k, v in self.side[self.at[h.name()]].items():
                        if S[h.name()].pos() == "a":
                            self.side[self.at[s]].setdefault(k, v * .999)          # its side is known, how far out it stands is not

    def said(self):
        """{meaning: [(scale, sign, quality)]} from its own definition, up to the word that closes what it IS (see build_usvs4.closers)."""
        from build_usvs3 import turners, wordnet
        from build_usvs4 import closers
        S, E, _out, _met = wordnet()
        assert S == self.S
        D, joins = definitions(self.at), joining()
        shut, turns = closers(E, D), turners(E, D, joins)
        self.D, self.says = D, defaultdict(list)
        for x, (words, links) in D.items():
            stop = next((i for i, w in enumerate(words) if i and w in shut), len(words))
            front = in_front(words, links, joins)
            best = {}
            # "an old breed of tiny short-haired dog": what stands right before the word for its kind is said of it as well
            above, kind = self.above(x), {}
            for t, _c, _who, i, _w in links:
                if t in above:
                    kind[i] = t
            last = max(kind, default=-1)
            since = max((i for t, _c, _who, i, _w in links if i < last and self.S[t].split(".")[-2] == "n"), default=-1)
            for t, c, _who, i, _w in links:
                if (i < stop or since < i < last) and c > best.get(i, (0, 0))[0]:
                    best[i] = c, t
            for i, (_c, t) in best.items():
                for k, v in self.side[t].items():
                    self.says[x].append((k, -v if any(w in turns for w in front.get(i, ())) else v, t))

    def rated(self):
        rows = list(csv.reader(open(self.sources / "glasgow" / "glasgow.csv", encoding="latin1")))
        cols = {h: i for i, h in enumerate(rows[0]) if h and h not in ("Words", "Length")}
        self.columns, self.rate = list(cols), {}
        for r in rows[2:]:
            if "(" in r[0]:
                continue                                        # a word with its meaning told in brackets: still to be tied to a meaning
            of = sorted(((sum(l.count() for l in s.lemmas() if l.name().lower() == r[0].lower()), -n, s.name()) for n, s in enumerate(self.wn.synsets(r[0].replace(" ", "_")))), reverse=True)
            if of:
                self.rate.setdefault(self.at[of[0][2]], (r[0], {c: (float(r[i]), float(r[i + 1])) for c, i in cols.items()}))

    def match(self, column, hold=()):
        """The scale that a column speaks of, and the ratings at which its two ends stand. -> (how clearly, scale, middle, half)"""
        two = defaultdict(lambda: ([], []))
        for x, (_w, r) in self.rate.items():
            if x in hold:
                continue
            v = r[column][0]
            for k, s in {**{k: s for k, s, _t in self.says.get(x, ())}, **self.side[x]}.items():
                two[k][s < 0].append(v)
        found, tried = [], 0
        for k, (a, b) in two.items():
            if len(a) > 2 and len(b) > 2:
                p = ttest_ind(a, b, equal_var=False).pvalue             # how likely by chance: few words that differ much say less than many
                tried += 1
                if p < .01:
                    found.append((p, k, (np.mean(a) + np.mean(b)) / 2, (np.mean(a) - np.mean(b)) / 2, len(a), len(b)))
        out = []
        for p, k, mid, half, na, nb in sorted(q for q in found if q[0] * tried * len(self.columns) < .01):
            i, j = self.end[k]
            if i in self.rate and j in self.rate and i not in hold and j not in hold:
                a, b = self.rate[i][1][column][0], self.rate[j][1][column][0]
                if (a - b) * half > 0:
                    mid, half = (a + b) / 2, (a - b) / 2                # the end words themselves were rated
            out.append((p, k, mid, half, na, nb))
        return out

    def pairing(self, hold=()):
        """{scale: (column, middle, half)}: each column goes to one scale and each scale has one column, the surest first."""
        every, out = sorted((m[0], c, *m[1:4]) for c in self.columns for m in self.match(c, hold)), {}
        for _p, c, k, mid, half in every:
            if k not in out and c not in {v[0] for v in out.values()}:
                out[k] = c, mid, half
        return out

    # ---- measured
    def measured(self):
        """{measure: {meaning: [log of the number in the common unit]}}. Wikidata's numbers of the wordnet are of version 3.1: of the word's meanings the one whose number lies nearest is taken."""
        self.measure = {}
        for f in sorted((self.sources / "wikidata").glob("si_*.tsv")):
            got = defaultdict(list)
            for line in f.read_text(encoding="utf-8").splitlines()[1:]:
                _q, w, l, v = line.split("\t")
                m = self.wn.synsets(l.rsplit("@", 1)[0].strip('"').lower().replace(" ", "_"), "n")
                if m and w.endswith('-n"') and float(v.strip('"').split('"')[0]) > 0:
                    off = int(w.strip('"').split("-")[0])
                    got[self.at[min(m, key=lambda s: abs(s.offset() - off)).name()]].append(math.log(float(v.strip('"').split('"')[0])))
            self.measure[f.stem[3:]] = dict(got)

    # ---- places
    def known(self, column, mid, half, hold=()):
        """{meaning: (place, width, reason)} from people's ratings and from measures; a measure is laid onto the scale by the things that were rated as well."""
        out = {x: ((r[column][0] - mid) / half, abs(r[column][1] / half), f"rated: {w}") for x, (w, r) in self.rate.items() if x not in hold}
        self.laid, rated = {}, dict(out)
        for f, m in self.measure.items():
            both = [x for x in m if x in rated]
            if len(both) >= 8:
                u, v = [float(np.mean(m[x])) for x in both], [rated[x][0] for x in both]
                fit = linregress(u, v)
                if fit.pvalue * len(self.measure) * len(self.columns) < .01:
                    off = float(np.std([fit.slope * a + fit.intercept - b for a, b in zip(u, v)]))
                    self.laid[f] = len(both), round(fit.rvalue, 2), round(off, 2)
                    for x, q in m.items():
                        if x not in rated and x not in hold and (x not in out or out[x][1] > off):
                            out[x] = fit.slope * float(np.mean(q)) + fit.intercept, max(off, abs(fit.slope) * (max(q) - min(q)) / 2), f"measured: {f}"
        return out

    def place(self, k, column=None, mid=0., half=1., hold=()):
        """{meaning: (place, width, reason)} on a scale.

        A kind stands where its known members stand, drawn towards the kind above it the more, the fewer they are. What definitions say is said of what is unusual: the members of which nothing is said
        count as usual, so that one good angel does not make all spirits good."""
        sure, order = self.known(column, mid, half, hold) if column else {}, self.order()
        says = {x: q[0] for x, q in ((x, [(v, t) for kk, v, t in q if kk == k]) for x, q in self.says.items()) if q}
        far = lambda v, t: sure[t][0] if t in sure and sure[t][0] * v > 0 else v
        N, T, Q, W, G = [np.zeros(len(self.S)) for _ in range(5)]        # known members, their sum, sum of squares; all members; what is said of them
        for x in order:
            W[x] += 1
            if x in sure:
                N[x] += 1
                T[x] += sure[x][0]
                Q[x] += sure[x][0] ** 2
            if x in says:
                G[x] += far(*says[x])
            for h in set(self.up[x]):
                for A in (N, T, Q, W, G):
                    A[h] += A[x] / len(set(self.up[x]))
        # how many known members weigh as much as the kind above: what foretells each known one best from all the others
        def missed(kappa):
            e = 0.
            for x in sure:
                if self.up[x]:
                    way, h = [], self.up[x][0]
                    while True:
                        way.append(h)
                        if not self.up[h]:
                            break
                        h = self.up[h][0]
                    c = 0.
                    for h in reversed(way):
                        c = (T[h] - sure[x][0] + kappa * c) / max(N[h] - 1 + kappa, kappa)
                    e += (sure[x][0] - c) ** 2
            return e
        kappa = float(minimize_scalar(lambda v: missed(math.exp(v)), bounds=(-3, 6), method="bounded").x) if sure else 0.
        kappa = math.exp(kappa)
        self.lam, self.kappa = 1., kappa
        for _round in range(3 if sure else 1):
            out, fit = {}, []
            for x in reversed(order):
                hs = [out[h] for h in self.up[x] if h in out]
                c0, w0 = (float(np.mean([h[0] for h in hs])), float(np.mean([h[1] for h in hs]))) if hs else (T[x] / N[x], math.sqrt(max(Q[x] / N[x] - (T[x] / N[x]) ** 2, 1e-6))) if N[x] > 1 else (0., 1.)
                up = [h for h in self.up[x] if h in out]
                if x in says:
                    move = self.lam * w0 * far(*says[x])
                    if x in sure and hs:
                        fit.append((w0 * far(*says[x]), sure[x][0] - c0))
                else:
                    move = self.lam * w0 * (G[x] / W[x] - (float(np.mean([G[h] / W[h] for h in up])) if up else 0.)) if self.down.get(x) else 0.
                c = (T[x] + kappa * (c0 + move)) / (N[x] + kappa)
                w = math.sqrt(max((Q[x] - 2 * c * T[x] + N[x] * c * c + kappa * w0 ** 2) / (N[x] + kappa), 1e-6))
                if x in sure:
                    out[x] = sure[x][0], max(sure[x][1], w) if self.down.get(x) else sure[x][1], sure[x][2]
                elif x in says:
                    out[x] = c, w, f"said: {self.S[says[x][1]]}"
                elif N[x] or self.down.get(x) and G[x]:
                    out[x] = c, w, "its members"
                elif up:
                    r = out[up[0]][2]
                    out[x] = c, w, r if r[:5] == "kind:" else f"kind: {self.S[up[0]]}"
            if len(fit) > 10:
                self.lam = max(0., sum(a * b for a, b in fit) / sum(a * a for a, _b in fit))
        return out

    def order(self):
        """Every noun, members before their kinds."""
        if not hasattr(self, "_order"):
            seen, out = set(), []
            for r in range(len(self.S)):
                todo = [(r, False)] if self.S[r].split(".")[-2] == "n" else []
                while todo:
                    x, done = todo.pop()
                    if done:
                        out.append(x)
                    elif x not in seen:
                        seen.add(x)
                        todo += [(x, True)] + [(y, False) for y in self.down.get(x, ()) if y not in seen]
            self._order = out
        return self._order

    def null(self, k):
        """The nouns to which a scale does not apply: of so many of their kind nobody says anything on it, though of the kind above that somebody would have. The rate looked for is that of the
        kind above and not of everything: a king's size is seldom told, but so is any person's."""
        order, told = self.order(), {x for x, q in self.says.items() if any(kk == k for kk, _v, _t in q)}
        rate, n, c, out = len(told & set(order)) / len(order), {}, {}, {}
        for x in order:
            d = self.down.get(x, ())
            n[x], c[x] = 1 + sum(n[y] for y in d), (x in told) + sum(c[y] for y in d)
        for x in reversed(order):
            up = [out[h] for h in self.up[x] if h in out]
            of = min((c[h] / n[h] for h in self.up[x] if h in n), default=rate)
            out[x] = not c[x] and (math.exp(-n[x] * of) < .05 or bool(up) and all(up))
        return {x for x, v in out.items() if v}, rate

    def name(self, k):
        return "/".join(self.S[i].rsplit(".", 2)[0] for i in self.end[k])


def unseen(R, k, c, folds=5):
    """Ratings of a fifth of the nouns are hidden and their places worked out from the rest."""
    xs = sorted(x for x in R.rate if R.S[x].split(".")[-2] == "n")
    np.random.default_rng(0).shuffle(xs)
    rows = []
    for f in range(folds):
        hold = set(xs[f::folds])
        p = R.pairing(hold)
        if k not in p:
            print("   the scale was not found again in part", f)
            continue
        mid, half = p[k][1:]
        P = R.place(k, c, mid, half, hold)
        rows += [((R.rate[x][1][c][0] - mid) / half, P[x][0], P[x][1], P[x][2].split(":")[0]) for x in hold if x in P]
    for why in ("said", "its members", "kind", "all"):
        r = [q for q in rows if why in ("all", q[3])]
        if len(r) > 20:
            t, g = np.array([q[0] for q in r]), np.array([q[1] for q in r])
            clear = abs(t) > .5
            print(f"   hidden, {why:12s} {len(r):5d}  order agrees {spearmanr(t, g)[0]:.2f}   right side of the middle {np.mean(t * g > 0):.2f}, where people are clear {np.mean((t * g > 0)[clear]):.2f} of {clear.sum()} (always the commoner side: {max(np.mean(t[clear] > 0), np.mean(t[clear] < 0)):.2f})   within its width {np.mean([abs(q[0] - q[1]) <= q[2] for q in r]):.2f}")


def siblings(R, k, P, N):
    """Members of one kind in the order that everybody knows (dev half of data/usvs3/pairs_v5.json); only for the scale whose ends the list names."""
    import json
    from check_usvs5 import half
    T, tot = json.loads((ROOT / "data" / "usvs3" / "pairs_v5.json").read_text()), Counter()
    ends = {R.S[i] for i in R.end[k]}
    for q in T["siblings"]:
        if set(T["qualities"][q["quality"]]["ends"]) == ends:
            s = 1 if T["qualities"][q["quality"]]["ends"][0] == R.S[R.end[k][0]] else -1
            t = [[R.at[m] for m in tier if m in R.at and half(q["quality"], m) == "dev"] for tier in q["order"]]
            c = Counter()
            for i in range(len(t)):
                for j in range(i + 1, len(t)):
                    for a in t[i]:
                        for b in t[j]:
                            c["unknown" if a not in P or b not in P or a in N or b in N or abs(P[a][0] - P[b][0]) < 1e-9 else "right" if (P[a][0] - P[b][0]) * s > 0 else "wrong"] += 1
            print("   in order:", q["kind"], q["quality"], dict(c), [(R.S[a].split(".")[0], round(P[a][0], 2), P[a][2]) for tier in t for a in tier if a in P][:9])
            tot += c
    if tot:
        print("   in order, all:", dict(tot))


def pairs(R):
    """Do the two of a pair (dev half) lie on the sides of the scale that their quality names? Ratings are used where a column speaks of the scale."""
    import json
    from check_usvs5 import half
    T, tot, col = json.loads((ROOT / "data" / "usvs3" / "pairs_v5.json").read_text()), Counter(), R.pairing()
    for q, d in T["qualities"].items():
        e = [R.at[x] for x in d["ends"]]
        k = next((k for k, v in enumerate(R.end) if set(v) == set(e)), None)
        ps = [p for p in d["pairs"] if half(q, *p) == "dev"]
        if k is None:
            print(f"   {q:14s} no such scale ({len(ps)} pairs)")
            tot["no scale"] += len(ps)
            continue
        s, P, (N, _r), c = 1 if R.end[k][0] == e[0] else -1, R.place(k, *col.get(k, ())), R.null(k), Counter()
        P.update({x: (float(v[k]), 0., "itself") for x, v in enumerate(R.side) if k in v and x not in P})
        for a, b in ps:
            a, b = R.at[a], R.at[b]
            c["unknown" if a not in P or b not in P or a in N or b in N or abs(P[a][0] - P[b][0]) < 1e-9 else "right" if (P[a][0] - P[b][0]) * s > 0 else "wrong"] += 1
        tot += c
        print(f"   {q:14s} {'rated' if k in col else 'words only':10s}", dict(c), [(R.S[R.at[a]].split(".")[0], round(P[R.at[a]][0], 2), R.S[R.at[b]].split(".")[0], round(P[R.at[b]][0], 2)) for a, b in ps if R.at[a] in P and R.at[b] in P][:3])
    print("   pairs, all:", dict(tot))


if __name__ == "__main__":
    R = Ranges(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/sources")
    print(len(R.end), "scales;", sum(map(bool, R.says.values())), "meanings whose definition says something on one;", len(R.rate), "rated")
    show = "chihuahua.n.03 poodle.n.01 corgi.n.01 great_pyrenees.n.01 great_dane.n.01 dog.n.01 mouse.n.01 elephant.n.01 king.n.01 queen.n.02 uncle.n.01 aunt.n.01 stallion.n.01 mare.n.01 justice.n.01 eleven.n.01 tuesday.n.01".split()
    for k, (c, mid, half) in R.pairing().items():
        P, (N, rate) = R.place(k, c, mid, half), R.null(k)
        print("\n==", c, "->", R.name(k), f"| middle {mid:.2f} half {half:+.2f} | a said quality stands {R.lam:.2f} widths out | {R.kappa:.1f} members weigh as much as the kind above | measures {R.laid} | spoken of in {rate:.4f} | null {len(N)}", Counter(v[2].split(":")[0] for x, v in P.items() if x not in N).most_common())
        if c in ("SIZE", "GEND"):
            for n in show:
                x = R.at.get(n)
                print(f"   {n:20s}", "null" if x in N else f"{P[x][0]:+.2f}  ({P[x][0]-P[x][1]:+.2f} to {P[x][0]+P[x][1]:+.2f})  {P[x][2]}" if x in P else "unknown")
        unseen(R, k, c)
        if "--siblings" in sys.argv:
            siblings(R, k, P, N)
    if "--siblings" in sys.argv:
        pairs(R)
