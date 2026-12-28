"""What each noun meaning IS and is said to do, have and be: one sparse table, each column a fact with a name.   -> tmp/facts_of.npz, tmp/facts_of.json
kind:x  its kinds;  def:x  meanings its definition names;  wik:w  words of its Wiktionary definition;  is:w / does:w / has:w ...  web facts (AscentKB);  net:r:w  ConceptNet;  look:w  photos.  No nearby words."""
import json, math, pickle, re
from collections import Counter, defaultdict
import numpy as np
from scipy import sparse
from build_axes import *
from build_usvs3 import definitions
wn, N = wordnet_as_named(); S = sorted(N); at = {s: i for i, s in enumerate(S)}; noun = list(range(len(S))); pos = {x: i for i, x in enumerate(noun)}
F = {}; R, C, V = [], [], []
def put(i, f, v): R.append(i); C.append(F.setdefault(f, len(F))); V.append(v)
def above(s):
    out, todo = {s: 0}, [s]
    for y in todo:
        for h in over(y):
            if h not in out: out[h] = out[y] + 1; todo.append(h)
    return out
def over(y):
    """what stands above a meaning: its kinds; for an adjective the one it is like; for an adverb its adjective"""
    n = N[y]; h = [z.name() for z in n.hypernyms() + n.instance_hypernyms()]
    if n.pos() == "s": h += [z.name() for z in n.similar_tos()]
    if n.pos() == "r": h += [q.synset().name() for l in n.lemmas() for q in l.pertainyms()]
    return h
D = definitions(at); tok = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*").findall; stem = lambda w, c={}: c.setdefault(w, wn.morphy(w) or w)
for i, x in enumerate(noun):
    for h in above(S[x]): put(i, "kind:" + h, 1.)
    for t in {t for t, *_ in D.get(x, ((), ()))[1]}: put(i, "def:" + S[t], 1.)
K = pickle.load(open(TMP / "know.pkl", "rb"))
M = pickle.load(open(TMP / "wikmatch.pkl", "rb"))
for q, (n, v) in M.items():
    t, w = q.split("|")
    if True:
        s = K["wik"][w, "a" if N[t].pos() == "s" else N[t].pos()][n]
        for z in {stem(z) for z in tok(s["gloss"].lower())}: put(pos[at[t]], "wik:" + z, 1.)
# what its definitions CALL it ("a female MONARCH") is a kind of it as well, half as sure: the usual meaning of the word, unless it is a mere holder that says nothing (one, any, kind - they stand above half of everything or have no noun)
def called(t, w):
    q = wn.synsets(w, "n")
    if not q: return
    s = max(q, key=lambda s: sum(l.count() for l in s.lemmas() if l.name().lower() == w)).name()
    if s != t and t not in above(s):
        mine = above(t)
        for h in above(s):
            if h not in mine: put(pos[at[t]], "kind:" + h, .5)
for k in "01":
    for l in open(TMP / f"rw{k}.jsonl"): d = json.loads(l); called(d["x"], d["kind"])
for l in open(TMP / "rk_root.jsonl"): d = json.loads(l); called(d["x"], d["top"][1])
for w, (t, q) in json.load(open(TMP / 'wiki.json')).items():
    if t:
        for z in q: put(pos[at[t]], 'wiki:' + z, 1.)
share = {}
def every(w, only):
    """the meanings of a word of any sort, by how often each is meant; only: the sort the source names, if it does"""
    q = [(pos[at[s.name()]], sum(l.count() for l in s.lemmas() if l.name().lower() == w.replace(" ", "_")) + (1. if n == 0 else .2)) for n, s in enumerate(wn.synsets(w.replace(" ", "_"))) if not only or (s.pos().replace("s", "a") == only)]; z = sum(c for _x, c in q); return [(x, c / z) for x, c in q if c / z > .1]
def of(w):
    if w not in share:
        q = [(pos[at[s.name()]], sum(l.count() for l in s.lemmas() if l.name().lower() == w.replace(" ", "_")) + (1. if n == 0 else .2)) for n, s in enumerate(wn.synsets(w.replace(" ", "_"), "n"))]; z = sum(c for _x, c in q); share[w] = [(x, c / z) for x, c in q if c / z > .15]
    return share[w]
short = {"HasProperty": "is", "CapableOf": "does", "HasAspect": "has", "HasA": "has", "AtLocation": "at", "MadeOf": "of", "ObjectUse": "for", "UsedFor": "for", "PartOf": "part", "Desires": "wants", "Causes": "causes"}
for w, q in K["ascent"].items():
    c = Counter()
    for r, b, n in q:
        for z in {stem(z) for z in tok(b.lower())}: c[short.get(r, r) + ":" + z] += n
    for x, sh in of(w):
        for f, n in c.items():
            if n * sh >= 1.5: put(x, f, math.log(1 + n * sh))
for w, q in K["net"].items():
    by = defaultdict(Counter)
    for r, o, b, wt, sort, _w in q:
        if r in ("FormOf", "DerivedFrom", "EtymologicallyRelatedTo", "HasContext"): continue
        c = by[sort if sort in ("n", "v", "a", "r") else ""]
        if " " in b and r not in ("RelatedTo", "IsA", "Synonym", "Antonym", "AtLocation"):
            for z in tok(b): c[f"net:{r}:{stem(z)}"] += wt / 2
        else: c["net:" + (r if r in ("Antonym", "IsA") else "") + ":" + b] += wt
    for sort, c in by.items():
        for x, sh in every(w, sort):
            for f, n in c.items(): put(x, f, math.log(1 + n) * sh)
for s, c in json.load(open("/home/claude/sources/genome/said.json")).items():
    if s in at and at[s] in pos:
        for w, n in c.items():
            if n > 1: put(pos[at[s]], "look:" + w.lower(), math.log(1 + n) / 2)
X = sparse.csr_matrix((np.array(V, np.float32), (R, C)), (len(noun), len(F))); X.sum_duplicates(); X.data = np.minimum(X.data, 8)
df = np.asarray((X > 0).sum(0)).ravel(); keep = np.flatnonzero(df >= 2); X = X[:, keep]; names = [None] * len(F)
for f, j in F.items(): names[j] = f
names = [names[j] for j in keep]; print(X.shape, X.nnz, Counter(f.split(":")[0] for f in names).most_common())
sparse.save_npz(TMP / "facts_of.npz", X); json.dump(names, open(TMP / "facts_of.json", "w"))
