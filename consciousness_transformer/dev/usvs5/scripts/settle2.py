"""Places on every axis, from what a thing is said to be and from what its other facts foretell.   python scripts/settle2.py -> tmp/space2.npz
1. foretold: a weighted ridge regression of the evidence on the folded facts (closed form, each fact's share can be read off);  2. moved by the thing's own evidence, as far as that can be believed against the error of 1.
Width: what is left unsure. People's ratings are left out here and judge."""
import json, sys, time
from settle import *
from scipy import sparse
unit = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
def features(Z):
    X = sparse.load_npz(TMP / "table.npz"); U = unit(X @ np.load(TMP / "fold.npz")["V"]); z = np.load(TMP / "net.npz"); W = json.load(open(TMP / "net.json")); I = {w: i for i, w in enumerate(W)}; w = unit(z["U"] * z["s"] ** .5)
    G = np.zeros((len(Z.noun), w.shape[1]), np.float32); has = np.zeros(len(Z.noun), bool)
    for i, x in enumerate(Z.noun):                               # a meaning's words, each as much as it stands for this meaning
        for l in Z.N[Z.S[x]].lemmas():
            t = l.name().lower().replace("_", " ")
            if t in I:
                q = Z.wn.synsets(l.name()); c = [sum(m.count() for m in s.lemmas() if m.name().lower() == l.name().lower()) + .5 for s in q]; me = next((c[n] for n, s in enumerate(q) if s.name() == Z.S[x]), .5); G[i] += w[I[t]] * me / sum(c); has[i] = True
    return U, unit(G), has
def learn(F, y, w, alphas=(1, 3, 10, 30, 100, 300)):
    m = np.average(y, weights=w); r = np.sqrt(w); A = F * r[:, None]; G = A.T @ A; val, vec = np.linalg.eigh(G); b = vec.T @ (A.T @ ((y - m) * r)); T = A @ vec; best = None
    for a in alphas:
        d = 1 / (np.maximum(val, 0) + a); e = ((y - m) * r - T @ (d * b)) / (1 - (T ** 2) @ d); s = float(np.mean(e ** 2))
        if best is None or s < best[0]: best = s, a, vec @ (d * b), e / r
    return m, best[2], best[3], best[1]
def anchors(Z, mean, hold=.2):
    """people's ratings (Glasgow norms, Scott et al. 2019, CC BY 4.0) as one more witness, the only one that speaks of all things on one footing. Which column speaks of which axis is found by how they run together, each column one axis.
    A fifth of the words is held out (by the word's own hash, always the same) and only judges. -> [(axis, meanings, places, held)]"""
    import hashlib
    g = list(csv.reader(open("/home/claude/sources/glasgow/glasgow.csv", encoding="latin1"))); h = {c: i for i, c in enumerate(g[0]) if c and c not in ("Words", "Length", "FAM", "AOA", "IMAG", "GEND")}
    q = {}
    for r in g[2:]:
        if "(" in r[0]: continue
        w = r[0].lower(); c = [(sum(l.count() for l in s.lemmas() if l.name().lower() == w), -n, s.name()) for n, s in enumerate(Z.wn.synsets(w.replace(" ", "_")))]
        if c: q.setdefault(Z.at[max(c)[2]], (w, r))
    x = np.array(list(q)); held = np.array([hashlib.md5(q[k][0].encode()).digest()[0] < 256 * hold for k in x]); own = Z.E.sum((0, 1)); out = []; pairs = []
    for c, i in h.items():
        v = np.array([float(q[k][1][i]) for k in x]); v = (v - v.mean()) / v.std()
        for j in range(mean.shape[1]):
            k = own[x, j] > 0
            if k.sum() >= 60: r = np.corrcoef(v[k & ~held], mean[x[k & ~held], j])[0, 1]; pairs.append((abs(r) * math.sqrt(k.sum()), c, j, r, v))
    done, used = set(), set()
    for z, c, j, r, v in sorted(pairs, key=lambda t: -t[0]):
        if c not in done and j not in used: done.add(c); used.add(j); out.append((j, x, v * np.sign(r), held, c, round(float(r), 2)))
    return out
if __name__ == "__main__":
    Z = Space(); trust = np.array([1 / norm.ppf(p) for p in (.95, .95, .83, .93, .76, .78)]); U, G, has = features(Z); F = np.hstack([U, G]).astype(np.float32); n, m = len(Z.noun), len(Z.ax); rng = np.random.default_rng(0)
    D = Z.E[0] + Z.E[1]; known = np.argwhere(D[0] != D[1]); hid = known[rng.random(len(known)) < .1]; y0 = np.sign(D[0] - D[1])[hid[:, 0], hid[:, 1]]
    for test in (True, False):
        keep = Z.E.copy()
        if test: Z.E[:, :, hid[:, 0], hid[:, 1]] = 0
        P, M = Z.witness(trust); add = {}
        if not test:
            for j, x, v, held, c, r in anchors(Z, mean0):
                add[j], k, e = c, x[~held], r * r / (1 - r * r)     # believed as far as it agrees with the definitions, like every other source
                P[k, j] += e; M[k, j] += e * v[~held]; print(c, "->", Z.names[Z.ax[j]], r)
        mean, var = np.zeros((n, m), np.float32), np.zeros((n, m), np.float32); t = time.time()
        for j in range(m):
            i = np.flatnonzero(P[:, j] > 0); 
            if len(i) > 9000: i = np.sort(rng.choice(i, 9000, False, p=P[i, j] / P[i, j].sum()))
            y = M[i, j] / P[i, j]; mu, b, err, a = learn(F[i], y, np.minimum(P[i, j], 4)); f = F @ b + mu; v = max(float(np.average(err ** 2, weights=P[i, j]) - np.average(1 / P[i, j], weights=P[i, j])), .05)
            var[:, j] = 1 / (1 / v + P[:, j]); mean[:, j] = var[:, j] * (f / v + M[:, j])
        Z.E = keep; mean0 = mean if test else mean0
        if test: q = mean[hid[:, 0], hid[:, 1]]; print("hidden definitions foretold right", round(float(np.mean(q * y0 > 0)), 3), "of", len(y0), "| surest half", round(float(np.mean((q * y0 > 0)[np.argsort(-abs(q))[:len(q) // 2]])), 3), round(time.time() - t), "s", flush=True)
    print("judged by people:", judges(Z, mean))
    for j, x, v, held, c, r in anchors(Z, mean0): print("held out words,", c, "on", Z.names[Z.ax[j]], round(float(spearmanr(mean[x[held], j], v[held])[0]), 2), "before", round(float(spearmanr(mean0[x[held], j], v[held])[0]), 2), int(held.sum()))
    if 1: pass
    np.savez(TMP / "space2.npz", mean=mean, var=var, ax=np.array(Z.ax), noun=Z.noun, own=P > 0); np.savez(TMP / "feat.npz", U=U, G=G.astype(np.float32), has=has)
    for w in ("king.n.01", "queen.n.02", "waitress.n.01", "lake.n.01", "poodle.n.01", "elephant.n.01", "mouse.n.01"):
        v = mean[Z.pos[Z.at[w]]]; s = v / mean.std(0); print(w, [(Z.names[Z.ax[j]], round(float(v[j]), 2)) for j in np.argsort(-abs(s))[:8]], "size", round(float(v[Z.col[Z.axis[1345][0]]]), 2))
