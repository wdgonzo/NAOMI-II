"""USVS 5: a place for every meaning on every scale that can be told.   python scripts/build_places.py [--sources DIR]

Two ways of telling, both open sums:
  company   what text says without any teacher. A thing stands towards that end of a scale whose words stand beside it, and whose company is like its own. Six such readings (the end words alone or with those
            much like them; beside it, like it, like it in what is commoner than chance) are brought to one measure and averaged; none is picked.
  learned   the ridge sum of fit_ranges.py (kinds, definitions, words of text), with the company reading as one more feature. Taught by people's ratings where there are any, else by what definitions say.
A scale has the second where it foretells hidden meanings better than the first. It is kept if what it has foretells them better than chance (false finds held to 1 in 20, Benjamini and Hochberg).
States: 0 unknown, 1 does not apply, 2 worked out, 3 said by a definition, 4 rated by people."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from fit_ranges import Fit, ridge                       # noqa: E402
SRC = Path(sys.argv[sys.argv.index("--sources") + 1] if "--sources" in sys.argv else "/home/claude/sources")
F = Fit(SRC); R = F.R; n = len(R.S)
heard = np.flatnonzero(F.row >= 0)

def company():
    th = {t: i for i, t in enumerate(json.loads((SRC / "counts" / "things.json").read_text()))}
    P = [np.memmap(f, np.uint32, "r") for f in sorted((SRC / "counts").glob("part*.bin"))]; X, W = len(th), len(F.words)
    wi = {w: i for i, w in enumerate(F.words)}; tot = np.zeros(W)
    for a in range(0, X, 4000):
        tot += sum(np.asarray(p[X + a * W:X + min(X, a + 4000) * W]).reshape(-1, W).sum(0, dtype=np.float64) for p in P)
    tot /= tot.sum(); memo = {}
    def row(w):
        if w not in memo:
            i = th.get(w); r = None if i is None else sum(np.asarray(p[X + i * W:X + (i + 1) * W]).astype(np.float64) for p in P)
            if r is not None and r.sum() >= 50:
                v = np.log((r + .5) / (r.sum() * tot + .5)); memo[w] = (v / np.linalg.norm(v)).astype(np.float32)
            else: memo[w] = None
        return memo[w]
    names = lambda x: [l.name().lower() for l in R.named[R.S[x]].lemmas()]
    like = [([], []) for _ in R.end]
    for x, d in enumerate(R.side):
        for k, v in d.items():
            if x not in R.end[k]: like[k][v < 0].append(x)
    plain, above = np.zeros((W, 4 * len(R.end)), np.float32), np.zeros((W, 2 * len(R.end)), np.float32); ok = np.zeros(6 * len(R.end), bool)
    for k in range(len(R.end)):
        for near in (0, 1):
            ws = [[w for x in [R.end[k][i]] + (like[k][i] if near else []) for w in names(x)] for i in (0, 1)]
            v = [[u for u in map(row, q) if u is not None] for q in ws]; f = [[wi[w] for w in q if w in wi] for q in ws]
            if all(f):
                for s, q in zip((1, -1), f): plain[q, 4 * k + near] += s / len(q)
                ok[4 * k + near] = True
            if all(v):
                a, b = np.mean(v[0], 0), np.mean(v[1], 0); plain[:, 4 * k + 2 + near] = a - b; ok[4 * k + 2 + near] = True
                a, b = [np.mean(np.maximum(q, 0), 0) for q in v]; above[:, 2 * k + near] = a / np.linalg.norm(a) - b / np.linalg.norm(b); ok[4 * len(R.end) + 2 * k + near] = True
    C = np.zeros((len(heard), len(R.end)), np.float32); m = np.zeros(6 * len(R.end)); q2 = m.copy(); parts = []
    for turn in (0, 1):
        for a in range(0, len(heard), 6000):
            B = F.beside(heard[a:a + 6000]); Y = np.hstack([B @ plain, np.maximum(B, 0) @ above])
            if not turn: m += Y.sum(0); q2 += (Y.astype(np.float64) ** 2).sum(0)
            else:
                z = np.where(ok, (Y - mean) / sd, 0); K = len(R.end)
                C[a:a + 6000] = (z[:, :4 * K].reshape(len(B), K, 4).sum(2) + z[:, 4 * K:].reshape(len(B), K, 2).sum(2)) / np.maximum(ok[:4 * K].reshape(K, 4).sum(1) + ok[4 * K:].reshape(K, 2).sum(1), 1)
        if not turn: mean = m / len(heard); sd = np.sqrt(np.maximum(q2 / len(heard) - mean ** 2, 1e-12))
    out = np.full((n, len(R.end)), np.nan, np.float32); out[heard] = C / np.maximum(C.std(0), 1e-6); out[:, ~(ok[:4 * len(R.end)].reshape(-1, 4).any(1))] = np.nan
    return out

def balance(t, g):
    up = t > 0; return (np.mean(g[up] > 0) + np.mean(g[~up] < 0)) / 2 if up.any() and (~up).any() else .5

C = company(); print("company read for", int(np.isfinite(C).any(0).sum()), "scales", flush=True)
rated = R.pairing(); found = []
for k in range(len(R.end)):
    y, _ = F.known(k); xs = np.array(sorted(y)); t = np.array([y[x] for x in xs])
    a, b = int((t > 0).sum()), int((t < 0).sum()); h = np.isfinite(C[xs, k]) if len(xs) else np.array([], bool); th = t[h]; ends = ~np.isin(xs, R.end[k])
    u = h & ends; ca, cb = int((t[u] > 0).sum()), int((t[u] < 0).sum())
    if min(ca, cb) >= 1:
        v = balance(t[u], C[xs[u], k]); found.append([k, "company", v, float(norm.sf((v - .5) / np.sqrt((.25 / ca + .25 / cb) / 4))), ca, cb])
p = np.array([f[3] for f in found]); o = np.argsort(p); good = p[o] <= .05 * (np.arange(len(p)) + 1) / len(p); cut = np.flatnonzero(good).max() if good.any() else -1
keep = {found[i][0]: found[i] for i in o[:cut + 1]}
for k in rated: keep.setdefault(k, [k, "company", .5, 1., 0, 0])
print(len(found), "scales tried,", len(keep), "kept", flush=True)
ks = sorted(keep, key=lambda k: -keep[k][4] - keep[k][5]); Pl, St, info = [], [], []
for k in ks:
    col = rated.get(k); y, _ = F.known(k, *col) if col else F.known(k); xs = np.array(sorted(y)); t = np.array([y[x] for x in xs]); c = np.nan_to_num(C[:, k])
    X = F.rows(xs, None if col else k); K0 = sum(g * (B @ B.T if isinstance(B, np.ndarray) else (B @ B.T).toarray()) for g, B in zip((1, 1, 3), X)).astype(np.float64)
    mid = 0. if col else .5 * (t[t > 0].size and 1) - .5; wt = 0.
    def hidden(u, folds=5):
        K = K0 + u * np.outer(c[xs], c[xs]); g = np.zeros(len(xs)); f = np.random.default_rng(0).permutation(len(xs)) % folds
        for i in range(folds):
            te = f == i; w, m, _e = ridge(K[np.ix_(~te, ~te)], t[~te]); g[te] = K[np.ix_(te, ~te)] @ w + m
        return g
    small = min((t > 0).sum(), (t < 0).sum()) < 10
    trials = {} if small else {u: hidden(u) for u in ((.03, .3) if len(xs) > 2500 else (.01, .1, 1.))}
    err = {u: float(np.mean((g - t) ** 2)) for u, g in trials.items()}; u = min(err, key=err.get) if err else None
    use = np.isfinite(C[xs, k]) & ~np.isin(xs, R.end[k]); score = {}
    for q, g in (("company", c[xs]), ("learned", trials.get(u))):
        if g is not None:
            mi = float(np.median(g)) if col else (g[t > 0].mean() + g[t < 0].mean()) / 2 if q == "learned" else 0.
            score[q] = balance((t - (np.median(t) if col else 0))[use], (g - mi)[use])
    way = max(score, key=score.get) if use.any() else "learned"
    if way == "learned":
        g = trials[u]; w, m, _e = ridge(K0 + u * np.outer(c[xs], c[xs]), t); W = [np.asarray(B.T @ w).ravel() * s for B, s in zip(X, (1, 1, 3))]
        place = m + F.everywhere(W, None if col else k) + u * c * float(c[xs] @ w); at = 0. if col else (g[t > 0].mean() + g[t < 0].mean()) / 2; can = np.ones(n, bool)
    else: g, place, at, can = c[xs], c.copy(), 0., np.isfinite(C[:, k])
    # E[place | reading]: a shaky reading is drawn to the middle by just as much as it was wrong on the hidden
    zz = g - at; slope = max(float((zz * t).sum() / max((zz ** 2).sum(), 1e-9)), 0.) ; place = (place - at) * slope; hid = zz * slope
    up = t > (np.median(t) if col else 0); we = np.where(up, .5 / max(up.sum(), 1), .5 / max((~up).sum(), 1)); ordr = np.argsort(-abs(hid)); right = ((hid > (np.median(hid) if col else 0)) == up)[ordr] * we[ordr]; sh = np.cumsum(right) / np.cumsum(we[ordr]); far = np.flatnonzero(sh >= .8)
    lim = float(abs(hid)[ordr][far[-1]]) if len(far) and far[-1] >= 9 else np.inf
    state = np.where(can & (abs(place) >= lim), 2, 0).astype(np.int8); place = np.where(can, place, 0)
    for x, v in y.items(): place[x], state[x] = v, 4 if col else 3
    e = float(np.sqrt(np.mean((hid - t) ** 2))); Pl.append(place.astype(np.float32)); St.append(state)
    info.append({"scale": R.name(k), "ends": [R.S[i] for i in R.end[k]], "column": col[0] if col else None, "way": way, "known": len(xs), "right": round(float(score.get(way, 0)), 3), "error": round(e, 3), "limit": lim if np.isfinite(lim) else None})
    print(f"{R.name(k):30s} {len(xs):5d} {way:8s} right {({q: round(float(v), 2) for q, v in score.items()})} worked out {np.mean(state == 2):.2f}", flush=True)
out = ROOT / "data" / "usvs5"; out.mkdir(exist_ok=True)
np.savez_compressed(out / "places.npz", place=np.stack(Pl, 1), state=np.stack(St, 1)); (out / "scales.json").write_text(json.dumps({"meanings": R.S, "scales": info})); print("done", len(ks))
