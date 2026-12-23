"""Do two languages come out as the same tree? The shape is compared, words taken off: the points in the slots may differ.

  python scripts/check_same.py [--all]        NAOMI_ENCODER=... for another encoder
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")


def says_nothing(n, u) -> bool:
    """A word whose lexicon meaning lies on no dimension (an article, a helper verb): it is no part of what is said."""
    at = [u._sense_index[s] for s in n.senses if s.startswith("fn.") and s in u._sense_index]
    return bool(n.senses) and len(at) == len(n.senses) and all(u.sense_indptr[i] == u.sense_indptr[i + 1] for i in at)


def shape(n, u):
    """(relation, shapes below) with what says nothing left out."""
    return n.rel, tuple(sorted(shape(c, u) for c in n.children if not (says_nothing(c, u) and not c.children)))


def parts(s) -> int:
    return 1 + sum(map(parts, s[1]))


def common(a, b) -> int:
    """How many nodes two shapes share, from the top down."""
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def go(x, y):
        if x[0] != y[0]:
            return 0
        left, n = list(y[1]), 1
        for c in sorted(x[1], key=parts, reverse=True):
            best = max(left, key=lambda d: go(c, d), default=None)
            if best is not None and go(c, best):
                n += go(c, best)
                left.remove(best)
        return n
    return go(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="print the equal ones too")
    a = ap.parse_args()
    from naomi.reader import Reader, _sense_space
    from naomi.tree import walk
    u, kw = _sense_space(), {"encoder_ckpt": os.environ["NAOMI_ENCODER"]} if "NAOMI_ENCODER" in os.environ else {}
    rd = {x: Reader(x, **kw) for x in ("en", "es")}
    n = same = share = 0
    for line in (ROOT / "data" / "reading" / "pairs_en_es.tsv").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line[0] == "#":
            continue
        want, *said = line.split("\t")
        t = [rd[x].read(s).tree for x, s in zip(("en", "es"), said)]
        x, y = (shape(v.root, u) for v in t)
        if want == "same":
            n, same, share = n + 1, same + (x == y), share + 2 * common(x, y) / (parts(x) + parts(y))
        if a.all or x != y:
            print(want, "OK" if x == y else "--")
            for v in t:
                print("    ", " ".join(f"{'.' * d}{m.token}:{m.rel.lower()[:7]}" for m, d, _p in walk(v.root)))
    print(f"meant to be one tree: {same} of {n} the same, {share / n:.2f} of the nodes shared")


if __name__ == "__main__":
    main()
