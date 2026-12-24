"""Is the reading good enough to learn from? Who takes part in what, by length and by how sure the encoder is, and how often the right tree
is among its readings.

  python scripts/check_fiction.py FILE.conllu [ENCODER]"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi import treebank as TB  # noqa: E402
from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space  # noqa: E402
from naomi.tree import walk  # noqa: E402
from naomi.trees import TreeEncoder  # noqa: E402
from train_trees import REL_ID, one  # noqa: E402

PART = {REL_ID[r] for r in ("SUBJECT", "OBJECT", "INDIRECT_OBJECT")}


def links(tree):
    return {n.token_index: (p.token_index + 1 if p is not None else 0, REL_ID.get(n.rel, -1)) for n, _d, p in walk(tree.root) if n.token_index is not None}


def main():
    enc = TreeEncoder.load(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_ENCODER_CKPT, _sense_space())
    rows = []
    for s in TB.read_conllu(sys.argv[1]):
        got = one(("en", s))
        if got is None:
            continue
        gold, rs = got[2], enc.readings(s.text, "en", surface=True)
        if not rs or len(gold) < 2:
            continue
        ls = [links(r.tree) for r in rs]
        same = [all(l.get(i, (-1,))[0] == h for i, (h, _r) in gold.items()) for l in ls]
        want = {(i, h, r) for i, (h, r) in gold.items() if r in PART}
        said = {(i, h, r) for i, (h, r) in ls[0].items() if r in PART}
        rows.append((len(gold), rs[0].prob, np.mean([ls[0].get(i, (-1,))[0] == h for i, (h, _r) in gold.items()]), same[0], any(same), len(want), len(said), len(want & said)))
    a = np.array(rows, dtype=float)

    def line(name, b):
        if len(b):
            print(f"{name:26s} n {len(b):4d}  heads {np.average(b[:, 2], weights=b[:, 0]):.3f}  whole tree {b[:, 3].mean():.2f}  among its readings {b[:, 4].mean():.2f}"
                  f"  who takes part: found {b[:, 7].sum() / b[:, 5].sum():.3f}, right when said {b[:, 7].sum() / b[:, 6].sum():.3f}")
    line("all", a)
    for lo, hi in ((2, 8), (9, 15), (16, 25), (26, 999)):
        line(f"{lo}-{hi} words", a[(a[:, 0] >= lo) & (a[:, 0] <= hi)])
    for lo, hi in ((0, .4), (.4, .7), (.7, .9), (.9, 1.01)):
        line(f"sure {lo}-{hi}", a[(a[:, 1] >= lo) & (a[:, 1] < hi)])


if __name__ == "__main__":
    main()
