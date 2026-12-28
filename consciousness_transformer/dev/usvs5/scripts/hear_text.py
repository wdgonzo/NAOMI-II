"""What stands beside each meaning in text, as one row of numbers.   python scripts/hear_text.py COUNTS OUT     (COUNTS from count_text)
A number says how much oftener or seldomer than chance a word stands beside the thing: log of (seen + 1/2) / (expected + 1/2), each row brought to length one. A word's counts go to the meaning of it that is
met most."""
import json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent)]
from read_glosses3 import wordnet_as_named
D, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(exist_ok=True)
wn, named = wordnet_as_named(); S = sorted(named); at = {s: i for i, s in enumerate(S)}
th = json.loads((D / "things.json").read_text()); X, F = len(th), len((D / "words.txt").read_text().split("\n")) - 1
P = [np.memmap(f, np.uint32, "r") for f in sorted(D.glob("part*.bin"))]
N = sum(p[:X].astype(np.int64) for p in P)
get = lambda i, j: sum(np.asarray(p[X + i * F:X + j * F]).reshape(-1, F).astype(np.float32) for p in P)
tot = np.zeros(F)
for i in range(0, X, 4000):
    tot += get(i, min(X, i + 4000)).sum(0, dtype=np.float64)
tot /= tot.sum()
of = {}
for i, t in enumerate(th):
    m = sorted(((sum(l.count() for l in s.lemmas() if l.name().lower() == t), -k, s.name()) for k, s in enumerate(wn.synsets(t))), reverse=True) if N[i] >= 5 else []
    if m:
        x = at[m[0][2]]
        if x not in of or N[i] > N[of[x]]: of[x] = i
xs = sorted(of); M = np.lib.format.open_memmap(out / "beside.npy", "w+", np.float16, (len(xs), F))
order = np.argsort([of[x] for x in xs]); src = np.array([of[x] for x in xs])
for a in range(0, len(xs), 2000):
    o = order[a:a + 2000]; R = np.concatenate([get(i, i + 1) for i in src[o]])
    v = np.log((R + .5) / (R.sum(1, keepdims=True) * tot + .5)); M[o] = v / np.linalg.norm(v, axis=1, keepdims=True) * 64      # x64: a half float keeps more of it
M.flush(); np.savez(out / "beside_rows.npz", meaning=np.array(xs), sentences=N[src], thing=src)
print(len(xs), "of", len(S), "meanings have text")
