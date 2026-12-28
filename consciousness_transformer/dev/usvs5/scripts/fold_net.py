"""All facts as one web of words, each tie weighed by how much more often it holds than chance (positive pointwise mutual information; Levy, Goldberg & Dagan 2015), folded.   -> tmp/net.npz, tmp/net.json
Ties: ConceptNet, Wiktionary (words of the first meanings, links, synonyms, opposites, sister words), the wordnet (lemma - lemma of kinds, definitions), AscentKB. Not one tie is mere nearness in running text."""
import json, math, pickle, re, sys, time
from collections import Counter, defaultdict
import numpy as np
from scipy import sparse
from build_axes import *
from build_usvs3 import definitions
wn, N = wordnet_as_named(); K = pickle.load(open(TMP / "know.pkl", "rb")); I = {}; R, C, V, Ty = [], [], [], []
stem = lambda w, c={}: c.setdefault(w, wn.morphy(w) or w); tok = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*").findall; ix = lambda w: I.setdefault(w, len(I))
def tie(a, b, v):
    if a != b: R.extend((ix(a), ix(b))); C.extend((ix(b), ix(a))); V.extend((v, v))
for w, q in K["net"].items():
    for r, o, b, wt, *_ in q:
        if o == "out" and r not in ("FormOf", "HasContext", "EtymologicallyRelatedTo", "DerivedFrom"):
            if " " in b and b not in I and r not in ("IsA", "Synonym", "RelatedTo", "Antonym"):
                z = tok(b); [tie(w, stem(t), wt / len(z)) for t in z]
            else: tie(w, b, wt)
        elif o == "out" and r == "FormOf" : pass
for (w, pos), ss in K["wik"].items():
    for n, s in enumerate(ss[:6]):
        for t in {stem(t) for t in tok(s["gloss"].lower())}: tie(w, t, 1 / (n + 1))
        for t in s["links"]: tie(w, stem(t), .5 / (n + 1))
        for t in s["syn"] + s["ant"] + s["coord"] + s["up"]: tie(w, t, 1.)
    for k in ("word_ant", "word_coord", "word_syn"):
        for t in ss[0].get(k, ()) if ss else (): tie(w, t, 1.)
S = sorted(N); at = {s: i for i, s in enumerate(S)}; D = definitions(at); one = [N[s].lemma_names()[0].lower().replace("_", " ") for s in S]
for s in S:
    c = {l.name().lower().replace("_", " "): (l.count() + .5) for l in N[s].lemmas()}
    for w in c:
        n = [y.name() for y in wn.synsets(w.replace(" ", "_"))]; g = 1 / (1 + (n.index(s) if s in n else 3))
        for h in N[s].hypernyms() + N[s].instance_hypernyms(): tie(w, one[at[h.name()]], g)
        for t in {t for t, *_ in D.get(at[s], ((), ()))[1]}: tie(w, one[t], g)
        for u in c: w < u and tie(w, u, g)
for w, q in K["ascent"].items():
    c = Counter()
    for r, b, n in q:
        for t in {stem(t) for t in tok(b.lower())}: c[t] += n
    for t, n in c.most_common(400): n > 1 and tie(w, t, math.log(n) / 3)
for w, (_t, q) in json.load(open(TMP / 'wiki.json')).items():
    for t in q: tie(w, t, .7)
n = len(I); M = sparse.csr_matrix((np.array(V, np.float32), (R, C)), (n, n)); M.sum_duplicates(); deg = np.asarray(M.sum(1)).ravel(); print(n, "words", M.nnz // 2, "ties", flush=True)
M = M.tocoo(); con = deg ** .75; con /= con.sum(); pmi = np.log(M.data * 1 / (deg[M.row] * con[M.col])); keep = pmi > 0; P = sparse.csr_matrix((pmi[keep] * np.minimum(1, M.data[keep]) ** .25, (M.row[keep], M.col[keep])), (n, n), np.float32)
sparse.save_npz(TMP / "net_ties.npz", P); json.dump(list(I), open(TMP / "net.json", "w"))
t = time.time(); r = 640; rng = np.random.default_rng(0); PT = P.T.tocsr(); Q = np.linalg.qr(P @ rng.standard_normal((n, r), np.float32))[0]
for _ in range(4): Q = np.linalg.qr(P @ (PT @ Q))[0]
B = (PT @ Q).T; val, W = np.linalg.eigh(B @ B.T); W = W[:, ::-1][:, :600]; s = np.sqrt(val[::-1][:600]); np.savez(TMP / "net.npz", U=(Q @ W).astype(np.float32), s=s.astype(np.float32), Vt=(B.T @ W / s).astype(np.float32)); print("folded", round(time.time() - t))
