"""Small words that the language file has learned since a training file was written are put behind those that it has: every number in the file stays what it was.

    python scripts/add_small.py POINTS.npz BASE_PACK OUT_PACK TRAINING_FILE ...       the pack gets the meanings of POINTS too; the training files (with the new points already: scripts/swap_points.py) are changed in place"""
import gzip
import pickle
import sys
from pathlib import Path

import numpy as np

from naomi.reader import _sense_space
from replies import SAME


def behind(small):
    """[n, K] the points of small words in the language file that none of ``small`` is"""
    u, out = _sense_space(), []
    basic = {i: n for n, i in enumerate(i for i, a in enumerate(u.axes) if ":" not in a)}
    for s in sorted(x for x in u.sense_ids if x.startswith("fn.en.")):
        p = np.zeros(small.shape[1], np.float32)
        for a, x in zip(*(u.sparse(s) or ((), ()))):
            if int(a) in basic:
                p[basic[int(a)]] = x
        have = np.concatenate([small.astype(np.float32), *(x[None] for x in out)])
        if p.any() and ((have - p) ** 2).sum(1).min() > SAME ** 2:
            out.append(p)
    return np.array(out, np.float32)


def main():
    _points, base, out, *files = sys.argv[1:]
    more = big = None
    for f in files:
        d = pickle.load(gzip.open(f, "rb"))
        w = list(d["words"])
        more = behind(w[2]) if more is None else more
        assert big is None or np.array_equal(big, w[0])
        big = w[0]
        d["words"] = [w[0], w[1], np.concatenate([w[2], more.astype(w[2].dtype)])]
        with gzip.open(f + ".new", "wb", compresslevel=3) as g:
            pickle.dump(d, g, protocol=4)
        Path(f + ".new").replace(f)
        print(f, "small words", len(w[2]), "->", len(d["words"][2]), flush=True)
        del d
    p = pickle.load(gzip.open(base, "rb"))
    w = p["plain"]["words"]
    assert w["big"].shape == big.shape
    w["big"], w["small"] = big, np.concatenate([w["small"], more.astype(w["small"].dtype)])
    w["small senses"] = [*w["small senses"], *[""] * len(more)]
    with gzip.open(out, "wb", compresslevel=3) as g:
        pickle.dump(p, g, protocol=4)


if __name__ == "__main__":
    main()
