"""What data/usvs5 can do, on the open (dev) half of the judge's pairs.   python scripts/check_ranges.py"""
import gzip, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from check_usvs5 import half
from read_glosses3 import wordnet_as_named
z = np.load(ROOT / "data/usvs5/places.npz"); P, Z = z["place"], z["state"]
I = json.loads((ROOT / "data/usvs5/scales.json").read_text()); S, sc = I["meanings"], I["scales"]; at = {s: i for i, s in enumerate(S)}
T = json.loads((ROOT / "data/usvs3/pairs_v5.json").read_text()); wn, _ = wordnet_as_named()
by = {}
for i, s in enumerate(sc):
    for a, b, v in ((*s["ends"], 1), (*s["ends"][::-1], -1)): by[a, b] = i, v
tot = Counter()
for q, d in T["qualities"].items():
    k = by.get(tuple(d["ends"])); ps = [p for p in d["pairs"] if half(q, *p) == "dev"]
    if not k: tot["no scale"] += len(ps); print(q, "no scale", len(ps)); continue
    c = Counter()
    for a, b in ps:
        a, b = at[a], at[b]; c["unknown" if min(Z[a, k[0]], Z[b, k[0]]) == 0 else "null" if 1 in (Z[a, k[0]], Z[b, k[0]]) else "right" if (P[a, k[0]] - P[b, k[0]]) * k[1] > 1e-6 else "wrong" if (P[a, k[0]] - P[b, k[0]]) * k[1] < -1e-6 else "same"] += 1
        c["any state: right"] += (P[a, k[0]] - P[b, k[0]]) * k[1] > 1e-6
    tot += c; print(q, dict(c))
print("pairs", dict(tot))
k = by["large.a.01", "small.a.01"]; tot = Counter()
for g in T["siblings"]:
    if g["quality"] == "size":
        t = [[at[m] for m in l if m in at and half("size", m) == "dev"] for l in g["order"]]
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                for a in t[i]:
                    for b in t[j]: tot["right" if (P[a, k[0]] - P[b, k[0]]) * k[1] > 0 else "wrong"] += 1
print("size order", dict(tot))
# sums: places are compared where both apply; null is left out, unknown counts with its place and less
use = np.where(Z == 1, 0, np.where(Z == 0, .5, 1.)).astype(np.float32); V = np.clip(P, -4, 4) * use; V /= np.maximum(V.std(0), 1e-6)
noun = np.array([i for i, s in enumerate(S) if s.rsplit(".", 2)[1] == "n"])
U = V[noun] / np.maximum(np.linalg.norm(V[noun], axis=1, keepdims=True), 1e-9)
def ask(v, bar, n=5):
    s = U @ (v / max(np.linalg.norm(v), 1e-9)); return [S[noun[i]] for i in np.argsort(-s)[:n + 4] if S[noun[i]] not in bar][:n]
for a, b, c in (("king.n.01", "man.n.01", "woman.n.01"), ("uncle.n.01", "man.n.01", "woman.n.01"), ("stallion.n.01", "male.n.02", "female.n.02"), ("dog.n.01", "large.a.01", "small.a.01")):
    print(a, "-", b, "+", c, ask(V[at[a]] - V[at[b]] + V[at[c]], {a, b, c}), "| no sum", ask(V[at[a]], {a}, 3))
r = {"sum": [], "alone": []}
for q, d in T["qualities"].items():
    ps = [p for p in d["pairs"] if half(q, *p) == "dev"]
    for x in ps:
        for y in ps:
            if x != y:
                bar = {x[0], x[1], y[0]}
                r["sum"].append(y[1] in ask(V[at[x[1]]] - V[at[x[0]]] + V[at[y[0]]], bar)); r["alone"].append(y[1] in ask(V[at[y[0]]], bar))
print("sums in five of", len(r["sum"]), {k: round(float(np.mean(v)), 3) for k, v in r.items()})
print("on one spot:", len(noun) - len(np.unique(np.round(V[noun], 3), axis=0)), "of", len(noun))
for w in ("chihuahua.n.03", "poodle.n.01", "elephant.n.01", "king.n.01", "justice.n.01", "tuesday.n.01", "run.v.01", "whisper.v.01", "angry.a.01", "quickly.r.01", "marsh.n.01"):
    i = at[w]; o = np.argsort(-np.abs(V[i] * (Z[i] >= 2)))[:7]; print(w, [(sc[j]["scale"].split("/")[0 if P[i, j] > 0 else 1], round(float(P[i, j]), 1), "?.wsr"[Z[i, j]]) for j in o], "null", int((Z[i] == 1).sum()))
