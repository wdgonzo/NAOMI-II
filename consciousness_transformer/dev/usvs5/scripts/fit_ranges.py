"""USVS 5: a place for every meaning on every scale that something is known of.   python scripts/fit_ranges.py [--sources DIR]

place = middle + sum of what its features are worth. A meaning's features are
  kind   the kinds above it
  says   the meanings that its definition names, and those it is tied to (much like, from the same word, sees also)
  heard  the words beside it in text (see hear_text.py), for the meaning of a word that is met most
What a feature is worth on a scale is fitted by ridge regression, in closed form and without chance, on the meanings whose place is known: rated by people, or called so by their definition - then what
the definition says on that scale is hidden from the fit, or it would only learn to read it back. The sum is the whole model: ``why`` prints its terms. How well it foretells is always measured on places
that were hidden from it."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from build_ranges import Ranges                 # noqa: E402

ALPHAS = np.geomspace(.03, 30, 10)
USE = (1, 1, 1)


def ridge(K, y):
    """Weights of the known rows for the smallest error on each row when it is left out. -> (dual weights, middle, error)"""
    m = y.mean()
    val, vec = np.linalg.eigh(K)
    best = None
    for a in ALPHAS:
        inv = 1 / (np.maximum(val, 0) + a)
        c = vec @ (inv * (vec.T @ (y - m)))
        e = float(np.mean((c / ((vec ** 2) @ inv)) ** 2))
        if best is None or e < best[2]:
            best = c, m, e
    return best


class Fit:
    def __init__(self, sources):
        self.R = R = Ranges(sources)
        n = len(R.S)
        self.blocks, self.names = [], []
        def block(kind, rows, cols, vals, width, names):
            M = sparse.csr_matrix((vals, (rows, cols)), (n, width), dtype=np.float32)
            M.sum_duplicates()
            df = np.bincount(M.indices, minlength=width)
            keep = np.flatnonzero(df > 1)                           # what one meaning only has can tell nothing of another
            M = M[:, keep] @ sparse.diags(np.log(n / df[keep]).astype(np.float32))
            size = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
            self.blocks.append((sparse.diags(1 / np.maximum(size, 1e-9)) @ M).tocsr().astype(np.float32))
            self.names.append((kind, [names[i] for i in keep]))
        r, c, v = [], [], []
        for x in range(n):
            for h, d in R.above(x).items():
                r.append(x), c.append(h), v.append(1.)
            r.append(x), c.append(x), v.append(1.)
        block("kind", r, c, v, n, R.S)
        r, c, v = [], [], []
        for x, (_w, links) in R.D.items():
            for t, w, _who, _i, _f in links:
                if t != x:
                    r.append(x), c.append(t), v.append(w)
        for s, S in R.named.items():
            x = R.at[s]
            for t in S.similar_tos() + S.also_sees() + S.attributes() + S.verb_groups() + [y.synset() for l in S.lemmas() for y in l.derivationally_related_forms() + l.pertainyms()]:
                if t.name() != s:
                    r.append(x), c.append(R.at[t.name()]), v.append(1.)
        block("says", r, c, v, n, R.S)
        self.text = np.load(Path(sources) / "beside" / "beside.npy", mmap_mode="r")
        z = np.load(Path(sources) / "beside" / "beside_rows.npz")
        self.row = np.full(n, -1)
        self.row[z["meaning"]] = np.arange(len(z["meaning"]))
        self.words = (Path(sources) / "counts" / "words.txt").read_text().split("\n")[:-1]

    def beside(self, xs):
        """The words of text that stand beside some meanings; nothing where no text was heard."""
        out, r = np.zeros((len(xs), self.text.shape[1]), np.float32), self.row[np.asarray(xs)]
        o = np.flatnonzero(r >= 0)
        o = o[np.argsort(r[o])]
        out[o] = self.text[r[o]].astype(np.float32) / 64
        return out

    def everywhere(self, w, k=None):
        """The sum of all features for every meaning."""
        n = len(self.R.S)
        out = sum(B @ v for B, v in zip(self.rows(np.arange(n), k, text=False), w))
        for a in range(0, n, 8000):
            xs = np.arange(a, min(n, a + 8000))
            out[xs] += self.beside(xs) @ w[2]
        return out

    def known(self, k, column=None, mid=0., half=1.):
        """{meaning: place}, {meaning: its place is only what its definition says}"""
        R, y, told = self.R, {}, set()
        for x, d in enumerate(R.side):
            if k in d:
                y[x] = float(np.sign(d[k]))
        for x, q in R.says.items():
            for kk, v, _t in q:
                if kk == k and x not in y:
                    y[x] = float(np.sign(v))
                    told.add(x)
        if column:
            y = {x: (r[column][0] - mid) / half for x, (_w, r) in R.rate.items()}
            told = set()
        return y, told

    def rows(self, xs, k=None, text=True):
        """The features of some meanings; with k, without the qualities that stand on scale k."""
        out = [B[xs] for B in self.blocks] + ([self.beside(xs)] if text else [])
        if k is not None:
            on = np.array([k in self.R.side[self.R.at[t]] for t in self.names[1][1]]) if (k not in self.__dict__.setdefault("_on", {})) else self._on[k]
            self._on[k] = on
            out[1] = (out[1] @ sparse.diags((~on).astype(np.float32))).tocsr()
        return out

    def fit(self, k, y, hide, use=USE):
        xs = np.array(sorted(y))
        X = self.rows(xs, k if hide else None)
        K = sum(u * (B @ B.T if isinstance(B, np.ndarray) else (B @ B.T).toarray()) for u, B in zip(use, X) if u)
        c, m, e = ridge(K.astype(np.float64), np.array([y[x] for x in xs]))
        return [np.asarray(B.T @ c).ravel() * u for u, B in zip(use, X)], m, e

    def unseen(self, k, y, hide, use=USE, folds=5):
        xs = np.array(sorted(y))
        np.random.default_rng(0).shuffle(xs)
        got = np.zeros(len(xs))
        for f in range(folds):
            te = np.arange(len(xs)) % folds == f
            w, m, _e = self.fit(k, {x: y[x] for x in xs[~te]}, hide, use)
            got[te] = m + sum(B @ v for B, v in zip(self.rows(xs[te], k if hide else None), w))
        return xs, np.array([y[x] for x in xs]), got


def keep_and_join(F, least=5):
    """The scales that are worth having. A scale stays if it foretells the side of meanings hidden from it better than chance (and the many scales tried are allowed for). Two are one if each foretells the
    known sides of the other as well as the other does itself; the one more is said of stays."""
    R, rated = F.R, F.R.pairing()
    n = Counter(k for q in R.says.values() for k in {k for k, _v, _t in q})
    tried, kept = 0, []
    for k in [k for k, _c in n.most_common()]:
        c = rated.get(k)
        y, _t = F.known(k)
        a, b = sum(v > 0 for v in y.values()), sum(v < 0 for v in y.values())
        if min(a, b) < least:
            continue
        tried += 1
        xs, t, g = F.unseen(k, y, True)
        up, lo = int(np.sum(g[t > 0] > t.mean())), int(np.sum(g[t < 0] < t.mean()))
        bal = (up / a + lo / b) / 2
        z = (bal - .5) / np.sqrt((.25 / a + .25 / b) / 4)
        kept.append((k, a, b, bal, float(norm.sf(z)), dict(zip(xs.tolist(), t))))
    good = [q for q in kept if q[4] * tried < .05 or q[0] in rated]
    good.sort(key=lambda q: q[0] not in rated)                      # a scale that people rated is not given up for one that they did not
    print(f"{len(R.end)} scales, {tried} with {least} known on each side, {len(good)} foretell", flush=True)
    W, stay, joined = {}, [], {}
    for k, a, b, bal, _p, y in good:
        w, m, _e = F.fit(k, y, True)
        W[k] = w, m
        for q in stay:
            j, ybal, yj = q[0], q[3], q[5]
            def side(of, by):                                       # how well scale `by` tells the two sides of the known meanings of `of`
                xs = np.array([x for x in of if x not in by[2]])
                if len(xs) < 2 * least:
                    return 0., 1
                t, g = np.array([of[x] for x in xs]), sum(B @ v for B, v in zip(F.rows(xs), W[by[0]][0])) + W[by[0]][1] - by[1]
                if min((t > 0).sum(), (t < 0).sum()) < least:
                    return 0., 1
                v = (np.mean(g[t > 0] > 0) + np.mean(g[t < 0] < 0)) / 2
                sure = norm.sf(abs(v - .5) / np.sqrt((.25 / (t > 0).sum() + .25 / (t < 0).sum()) / 4)) * len(good) ** 2 < .05
                return max(v, 1 - v) if sure else 0., 1 if v >= .5 else -1
            v1, s1 = side(y, (j, np.mean(list(yj.values())), yj))
            v2, s2 = side(yj, (k, np.mean(list(y.values())), y))
            if s1 == s2 and v1 >= bal and v2 >= ybal and not (k in rated and j in rated):
                joined[k] = j, s1
                break
        else:
            stay.append((k, a, b, bal, _p, y))
    return stay, joined, W, rated


def applies(F, k, y, seed=0):
    """Does a scale apply to a meaning at all? What sets the meanings of which something is said on it apart from as many drawn by lot. -> (how much it applies, for all; the lowest that 19 in 20 of the hidden
    known ones reach; how often a known one is set above one drawn by lot)"""
    rng = np.random.default_rng(seed)
    xs = list(y)
    other = [int(x) for x in rng.permutation(len(F.R.S)) if x not in y][:max(len(xs), 200)]
    z = {**{x: 1. for x in xs}, **{x: 0. for x in other}}
    w, m, _e = F.fit(k, z, True)
    q, t, g = F.unseen(k, z, True)
    a, b = g[t > 0], np.sort(g[t == 0])
    return m + F.everywhere(w, k), float(np.quantile(a, .05)), float(np.mean(np.searchsorted(b, a) / len(b)))


if __name__ == "__main__":
    F = Fit(sys.argv[sys.argv.index("--sources") + 1] if "--sources" in sys.argv else "/home/claude/sources")
    R = F.R
    stay, joined, W, rated = keep_and_join(F)
    print(len(stay), "stay,", len(joined), "joined to another", [(R.name(k), R.name(j), s) for k, (j, s) in joined.items()][:40], flush=True)
    n, out, info = len(R.S), [], []
    for k, a, b, bal, _p, y in stay:
        col = rated.get(k)
        yy, told = F.known(k, *col) if col else (y, None)
        for kk, (j, s) in joined.items():
            if j == k and not col:
                yy = {**{x: v * s for x, v in F.known(kk)[0].items()}, **yy}
        w, m, _e = F.fit(k, yy, not col)
        g = m + F.everywhere(w)
        xs, t, h = F.unseen(k, yy, not col)
        mid = 0. if col else float(np.mean([h[t > 0].mean(), h[t < 0].mean()]))          # between the two sides: which side is commoner in definitions is no property of a meaning
        one = 1. if col else max(float(h[t > 0].mean() - h[t < 0].mean()) / 2, 1e-3)
        err = float(np.std((h - mid) / one - t))
        place = (g - mid) / one
        order = np.argsort(abs(h - mid))[::-1]
        up = t > (0 if not col else np.median(t))
        weigh = np.where(up, .5 / up.sum(), .5 / (~up).sum())       # both sides count alike, or the commoner side would look sure for free
        ok = ((h - mid > 0) == up)[order] * weigh[order]
        share = np.cumsum(ok) / np.cumsum(weigh[order])
        far = np.flatnonzero(share >= .8)
        cut = float(abs((h - mid) / one)[order][far[-1]]) if len(far) and far[-1] >= 9 else np.inf          # as far out as this the side is right four times in five
        rel, least, auc = applies(F, k, F.known(k)[0])
        state = np.where(rel < least, 1, np.where(abs(place) >= cut, 2, 0)).astype(np.int8)          # 0 unknown, 1 does not apply, 2 worked out, 3 said, 4 rated
        for x, v in yy.items():
            place[x], state[x] = v, 4 if col else 3
        out.append((place.astype(np.float32), state))
        info.append({"scale": R.name(k), "ends": [R.S[i] for i in R.end[k]], "column": col[0] if col else None, "known": len(yy), "hidden": round(float(bal), 3), "error": round(err, 3), "cut": round(cut, 3) if np.isfinite(cut) else None, "applies": round(auc, 3)})
        print(f"  {R.name(k):28s} known {len(yy):5d}  side right {bal:.2f}  applies right {auc:.2f}  | null {np.mean(state == 1):.2f} unknown {np.mean(state == 0):.2f} worked out {np.mean(state == 2):.2f}", flush=True)
    P, Z = np.stack([p for p, _s in out], 1), np.stack([s for _p, s in out], 1)
    folder = ROOT / "data" / "usvs5"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "places.npz", place=P, state=Z)
    (folder / "scales.json").write_text(json.dumps({"meanings": R.S, "scales": info}))
    pos = np.array([s.rsplit(".", 2)[1] for s in R.S])
    met = np.array([sum(l.count() for l in R.named[s].lemmas()) for s in R.S])
    for name, m in [("all", met >= 0), ("met in text", met > 0)] + [({"n": "things", "v": "doings", "a": "qualities", "s": "near qualities", "r": "adverbs"}[p], pos == p) for p in "nvasr"]:
        c = (Z[m] >= 2).sum(1)
        print(f"{name:15s} {m.sum():7d}  null {np.mean(Z[m] == 1):.2f} unknown {np.mean(Z[m] == 0):.2f}  on 1+ scales {np.mean(c >= 1):.3f}  3+ {np.mean(c >= 3):.3f}  10+ {np.mean(c >= 10):.3f}  middle one {np.median(c):.0f}")
