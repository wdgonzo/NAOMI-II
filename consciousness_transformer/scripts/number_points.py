"""Where do numbers lie in USVS, and where could they? Measured with the mind's own closeness (naomi.mind.Points.pairs).

  python scripts/number_points.py

Proposal: an amount is a soft hill over marks that stand one doubling apart (0, 1, 3, 7, 15, ... : position log2(1 + amount), the other way
for what is below nothing). Where the hill stands is how much; how wide it is, is how exactly it is meant: "about a dozen" is the hill of 12,
wider. A single dimension would not do: closeness is an angle, and all numbers on one axis lie at the same angle. That 12 is not 13 is not told by
the point but by the name, as with people: two kings are close, and are two."""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

MARKS = range(-24, 41)
EXACT, ABOUT = 0.6, 1.5         # how wide the hill is, in doublings


def place(amount: float) -> float:
    return math.copysign(math.log2(1 + abs(amount)), amount)


def hill(amount: float, wide: float = EXACT) -> dict:
    x = {f"amount:{k}": math.exp(-((k - place(amount)) / wide) ** 2 / 2) for k in MARKS}
    return {k: round(v, 3) for k, v in x.items() if v >= 0.02}


def main():
    from nltk.corpus import wordnet as wn
    from scipy.stats import spearmanr
    from naomi.mind import Points
    from naomi.reader import _sense_space
    u = _sense_space()
    u.axes += [f"amount:{k}" for k in MARKS]
    u._axis_index.update({a: i for i, a in enumerate(u.axes)})
    p = Points(u)
    values = [*range(0, 21), *range(30, 100, 10), 100, 1000, 10 ** 6, 10 ** 9]
    names = [next(s.name() for s in wn.synsets(str(v), "n") if s.lexname() == "noun.quantity") if v not in (100, 1000, 10 ** 6, 10 ** 9) else {100: "hundred.n.01", 1000: "thousand.n.01", 10 ** 6: "million.n.01", 10 ** 9: "billion.n.01"}[v] for v in values]

    def close(rows):
        at = [p.compared[p.compare(r)] for r in rows]
        c, w = p.pairs()
        return c[np.ix_(at, at)].astype(float), w[np.ix_(at, at)].astype(float)
    now, _ = close([p.row(s) for s in names])
    new, _ = close([p.lexicon("n", hill(v)) for v in values])
    i, j = np.triu_indices(len(values), 1)
    far = np.array([abs(place(values[a]) - place(values[b])) for a, b in zip(i, j)])
    for label, c in (("now (wordnet)", now), ("hills", new)):
        best = np.argsort(-(c - 2 * np.eye(len(values))), 1)[:, 0]
        steps = np.abs(best - np.arange(len(values)))
        print(f"{label:14s} closeness against distance (doublings), rank correlation {spearmanr(c[i, j], -far)[0]:.2f}; the closest number is a neighbour in the row for {np.mean(steps == 1):.2f} of {len(values)}")
    show = [("7", hill(7)), ("8", hill(8)), ("12", hill(12)), ("about 12", hill(12, ABOUT)), ("13", hill(13)), ("20", hill(20)), ("100", hill(100)), ("1,000,000", hill(1e6)), ("999,999", hill(999999)),
            ("3/4", hill(0.75)), ("1", hill(1)), ("0", hill(0)), ("-7", hill(-7))]
    c, w = close([p.lexicon(n, d) for n, d in show])
    print(" " * 11 + " ".join(f"{n:>9s}" for n, _d in show))
    for k, (n, d) in enumerate(show):
        print(f"{n:11s}" + " ".join(f"{x:9.2f}" for x in c[k]))
    a, b = 2, 3
    print(f"how much of 12 lies within about 12: {w[b, a]:.2f}; of about 12 within 12: {w[a, b]:.2f}; values a number: {np.mean([len(d) for _n, d in show]):.1f}")


if __name__ == "__main__":
    main()
