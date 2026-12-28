"""The table of facts folded to its 600 strongest directions. Nothing is lost to view: a place on any axis stays a sum over named facts (weights = V b), and so does a likeness of two things.
-> tmp/fold.npz: U (things x 600, unit rows kept apart), V (facts x 600), scale (weight of each fact)"""
import json, sys, time
import numpy as np
from scipy import sparse
from build_axes import TMP
BLOCK = {"kind": 1., "def": 1., "wik": 1., "is": .7, "does": .7, "net": 2., "look": .4}
def blocks(names):
    g = {**{k: k for k in ("kind", "def", "wik", "is", "net", "look")}, "wiki": "wik"}
    return np.array([g.get(f.split(":")[0], "does") for f in names])
if __name__ == "__main__":
    X = sparse.load_npz(TMP / "facts_of.npz").tocsc(); F = json.load(open(TMP / "facts_of.json")); b = blocks(F); n = X.shape[0]
    idf = np.log(n / np.asarray((X > 0).sum(0)).ravel()).astype(np.float32); Y = (X @ sparse.diags(idf)).tocsc(); parts, rn = [], np.zeros((n, len(BLOCK)), np.float32)
    for q, (k, w) in enumerate(BLOCK.items()):
        j = np.flatnonzero(b == k); M = Y[:, j].tocsr(); r = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()); rn[:, q] = np.sqrt(w) / np.maximum(r, np.percentile(r[r > 0], 25)); parts.append((j, sparse.diags(rn[:, q]) @ M))
    order = np.concatenate([p[0] for p in parts]); Z = sparse.hstack([p[1] for p in parts]).tocsr()[:, np.argsort(order)].astype(np.float32); sparse.save_npz(TMP / "table.npz", Z)
    t = time.time(); rng = np.random.default_rng(0); r = 660; ZT = Z.T.tocsr(); Q = np.linalg.qr(Z @ rng.standard_normal((Z.shape[1], r), np.float32))[0]
    for _ in range(4): Q = np.linalg.qr(Z @ (ZT @ Q))[0]
    B = (ZT @ Q).T; val, W = np.linalg.eigh(B @ B.T); W = W[:, ::-1][:, :600]; s = np.sqrt(val[::-1][:600]); V = (B.T @ W) / s
    np.savez(TMP / "fold.npz", V=V.astype(np.float32), s=s.astype(np.float32)); print("folded", round(time.time() - t), "s; strengths", s[[0, 10, 100, 300, 599]], "kept", round(float((s ** 2).sum() / Z.multiply(Z).sum()), 3))
