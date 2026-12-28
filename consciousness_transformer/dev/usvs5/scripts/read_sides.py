"""What definitions say of things, read by the project's own reader, each word in the sense that fits.   python scripts/read_sides.py
-> tmp/sides.pkl {meaning: [(meaning of the word, sure or guessed, road, word it hangs beside)]} ; prints how often the sense is right where people have tagged it"""
import json, math, pickle, random, sys
from collections import Counter, defaultdict
from build_axes import *
from build_usvs3 import definitions

A = Axes(); S, at, N = A.S, A.at, A.N; D = definitions(at)
up = lambda s: sorted(A.above(s).items(), key=lambda t: t[1])
rows = []
for k in "01":
    for l in open(TMP / f"rk{k}.jsonl"):
        d = json.loads(l); x = at[d["x"]]; on = d["on"]
        # "woody plant" is one word of the wordnet: its last word is the kind
        if on and on[0][3] == "DESCRIPTION/up" and N.get and A.wn.synsets(d["kind"] + "_" + on[0][1]):
            on = [(w, l_, t, r[len("DESCRIPTION/up "):]) for w, l_, t, r in on if r.startswith("DESCRIPTION/up ")]
        tag = defaultdict(list)
        for t, c, who, i, _n in D[x][1]: tag[D[x][0][i].lower()].append((t, c, who))
        for w, l_, t, r in on:
            if w in tag: s, c, who = max(tag[w], key=lambda q: q[1]); rows.append((x, w, l_, t, r, s, who))
adj = [r for r in rows if S[r[5]].rsplit(".", 2)[1] in "as"]; print(len(rows), "words on roads,", len(adj), "adjectives")
# which qualities are told of a kind: from what people tagged, right on the kind's word
quality = lambda t: {A.axis[k][0] for k in A.side[t] if k not in A.gone} or {-1 - t}
class Fit:
    def __init__(self, rs, kappa):
        self.n, self.all, self.kappa, self.memo = defaultdict(Counter), Counter(), kappa, {}
        for x, *_r, s, who in rs:
            for a in quality(s):
                self.all[a] += 1
                for h, _d in up(S[x]): self.n[h][a] += 1
        self.sum = {h: sum(c.values()) for h, c in self.n.items()}; self.tot = sum(self.all.values())
    def p(self, x, a):
        p = (self.all[a] + .5) / (self.tot + .5 * 3000)
        for h, _d in reversed(up(S[x])):
            if h in self.n: p = (self.n[h][a] + self.kappa * p) / (self.sum[h] + self.kappa)
        return p
def senses(w): 
    out = {}
    for s in A.wn.synsets(w):
        if s.pos() in "as" : out[at[s.name()]] = sum(l.count() for l in s.lemmas() if l.name().lower() == w) + .5
    return out
man = [r for r in adj if r[6] == "man" and len(senses(r[2])) > 1 and r[5] in senses(r[2])]; random.Random(0).shuffle(man)
print("adjectives with several senses, tagged by people:", len(man)); te, tr = man[:4000], man[4000:]; one = [r for r in adj if r[6] == "man" and r not in set(man)] if False else [r for r in adj if r[6] == "man" and len(senses(r[2])) <= 1]
best = None
for kappa in (1, 3, 10, 30):
    F = Fit(tr + one, kappa)
    for g in (0, .3, .6, 1):
        ok = np.mean([max(senses(r[2]).items(), key=lambda t: math.log(t[1]) + g * math.log(max(F.p(r[0], a) for a in quality(t[0]))))[0] == r[5] for r in te[:2000]])
        if best is None or ok > best[0]: best = ok, kappa, g
        if g == 0 and kappa == 1: print("the usual sense is right:", round(ok, 3))
F = Fit(tr + one, best[1]); g = best[2]
pick = lambda x, w: max(senses(w).items(), key=lambda t: math.log(t[1]) + g * math.log(max(F.p(x, a) for a in quality(t[0]))))[0]
print("chosen on 2000:", best, "| on 2000 others: usual", round(np.mean([max(senses(r[2]).items(), key=lambda t: t[1])[0] == r[5] for r in te[2000:]]), 3), "what fits", round(np.mean([pick(r[0], r[2]) == r[5] for r in te[2000:]]), 3))
F = Fit(man + one, best[1]); out = defaultdict(list); ch = 0
for x, w, l_, t, r, s, who in rows:
    if who == "usual" and S[s].rsplit(".", 2)[1] in "as" and senses(l_):
        n = pick(x, l_); ch += n != s; s = n
    out[x].append((s, who, r, l_))
print("guessed senses changed:", ch); # the same choice for every guessed adjective of a noun's definition, read or not
fit = {}
for x in D:
    if S[x].rsplit(".", 2)[1] == "n":
        for t, c, who, i, _n in D[x][1]:
            if who == "usual" and S[t].rsplit(".", 2)[1] in "as" and senses(D[x][0][i].lower()): fit[x, t] = pick(x, D[x][0][i].lower())
pickle.dump((dict(out), fit), open(TMP / "sides.pkl", "wb"))
for x in "shrub.n.01 pauper.n.01 dwarf.n.01 millionaire.n.01 rich_person.n.01".split(): print(x, [(S[s], who, r) for s, who, r, _l in out[at[x]]])
# what is a road worth: does what stands at its end agree with what photos and texts call the thing
fact = defaultdict(dict)
for F_ in (A.photo, A.text):
    for k, q in A.stand(F_).items():
        if k in A.gone: continue
        a, sg = A.axis[k]
        for x, c in q.items():
            if x in at: fact[at[x]][a] = fact[at[x]].get(a, 0) + sg * sum(c.values())
road = defaultdict(lambda: [0, 0, 0])
for x, q in out.items():
    for s, who, r, _l in q:
        road[r][2] += bool(A.side[s])
        for k, v in A.side[s].items():
            if k in A.gone: continue
            a, sg = A.axis[k]; f = fact.get(x, {}).get(a, 0)
            if f: road[r][(f * v * sg > 0)] += 1
print("roads:"); [print("  ", r, "agrees", round(b / (a + b), 2), "of", a + b, "| used", n) for r, (a, b, n) in sorted(road.items(), key=lambda t: -t[1][2])[:22] if a + b]
