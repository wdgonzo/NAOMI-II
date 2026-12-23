"""Agreement of the reader's trees with human-annotated sentences (Universal Dependencies).

  python scripts/check_reading.py 300 [--skip 400]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT)]
warnings.filterwarnings("ignore")

DATA = ROOT / "data" / "reading"


def reader(surface=False):
    """Which reader is scored: the whole one, or with NAOMI_READER=parser / encoder one half of it."""
    from naomi.reader import Reader
    which = os.environ.get("NAOMI_READER", "")
    kw = {"encoder_ckpt": os.environ["NAOMI_ENCODER"]} if "NAOMI_ENCODER" in os.environ else {}
    return Reader(os.environ.get("NAOMI_LANG", "en"), use_parser=which != "encoder", use_encoder=which != "parser", surface=surface, **kw)


def treebank(n: int, out: str, skip: int = 0) -> None:
    """Agreement of the parser's trees with converted human trees (the reader sees the raw text, capitals included)."""
    from multiprocessing import Pool
    from naomi import treebank as TB
    f = TB.fetch(ROOT / "data" / "ud" / "EWT", TB.load_table(), ("dev",))[0]
    sents = [s for s in TB.read_conllu(f) if 3 <= len(s.toks) <= 20][skip:skip + n]
    with Pool(2) as pool:
        rows = pool.map(_one_treebank, sents, chunksize=5)
    ok = [r for r in rows if r[1] is not None]
    tot, head, both = (sum(r[k] for r in ok) for k in (1, 2, 3))
    root = sum(r[4] for r in ok)
    if out:
        Path(out).write_text(json.dumps(rows))
    print(f"treebank: {len(sents)} sentences, {len(rows) - len(ok)} unread or unaligned, tokens {tot}, same head {head / tot:.3f}, "
          f"same head and relation {both / tot:.3f}, same root {root / len(ok):.3f}, whole tree {sum(r[1] == r[3] for r in ok) / len(ok):.3f}")


_RD = None


def _one_treebank(s):
    global _RD
    from naomi import treebank as TB
    from naomi.reader import Reader
    from naomi.tree import walk
    _RD = _RD or reader(surface=True)
    rr = _RD.read(s.text)
    if rr.tree is None:
        return [s.text, None, 0, 0, 0]
    toks, pos = _RD.tokens_of(s.text)
    groups, status = TB.align(s, toks)
    conv = TB.convert(s, TB.load_table())
    if groups is None or not conv.well_formed:
        return [s.text, None, 0, 0, 0]
    links = TB.project_links(conv, groups, [p != "PUNCT" for p in pos])
    top = rr.tree.root
    mine = {c.token_index: (p.token_index if p is not None and p.token_index is not None else -1, c.rel)
            for c, _d, p in walk(top) if c.token_index is not None}
    links = {i: k for i, k in links.items() if i in mine}
    if not links:
        return [s.text, None, 0, 0, 0]
    head = sum(mine[i][0] == k.head for i, k in links.items())
    both = sum(mine[i][0] == k.head and (k.head == -1 or mine[i][1] == k.label) for i, k in links.items())
    root = any(k.head == -1 and top.token_index == i for i, k in links.items())
    return [s.text, len(links), head, both, int(root)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sentences", type=int, nargs="?", default=300)
    ap.add_argument("--skip", type=int, default=0, help="leave out the first sentences (0-399 were used while changing the grammar)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    treebank(a.sentences, a.out, a.skip)
