"""Score the reader on the typed-English set, and (``--treebank``) against human-annotated UD sentences.

  python scripts/check_reading.py dev [-v]        clause structure, per group
  python scripts/check_reading.py heldout
  python scripts/check_reading.py --stories dev   reading + thought loop, end to end
  python scripts/check_reading.py --treebank 300  head and relation agreement with converted UD dev sentences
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
CORE = {"SUBJECT": "S", "OBJECT": "O", "INDIRECT_OBJECT": "I", "COMPLEMENT": "C"}


def reader(surface=False):
    """Which reader is scored: the whole one, or with NAOMI_READER=parser / encoder one half of it."""
    from naomi.reader import Reader
    which = os.environ.get("NAOMI_READER", "")
    kw = {"encoder_ckpt": os.environ["NAOMI_ENCODER"]} if "NAOMI_ENCODER" in os.environ else {}
    return Reader(os.environ.get("NAOMI_LANG", "en"), use_parser=which != "encoder", use_encoder=which != "parser", surface=surface, **kw)


def show(clause, ops) -> str:
    def word(n):
        if n.kind == "name":
            return n.lemma.capitalize()
        return ("?" if ops.is_hole(n) else "") + n.lemma
    args = sorted(f"{CORE[r]}={word(n)}" for r, n in clause.args if r in CORE)
    return ("not " if clause.negated else "") + " ".join([clause.head.lemma] + args)


def describe(tree, ops) -> str:
    from naomi.statements import clause_of, split_conditional
    parts = split_conditional(tree, ops)
    if parts is None:
        return show(clause_of(tree.root, ops), ops)
    return "if " + " & ".join(sorted(show(c, ops) for c in parts[0])) + " -> " + show(parts[1], ops)


def norm(want: str) -> str:
    def one(c):
        c = c.strip()
        neg = c.startswith("not ")
        head, *args = (c[4:] if neg else c).split()
        return ("not " if neg else "") + " ".join([head] + sorted(args))
    if want.startswith("if "):
        a, b = want[3:].split("->")
        return "if " + " & ".join(sorted(one(c) for c in a.split("&"))) + " -> " + one(b)
    return one(want)


def structure(split: str, verbose: bool) -> None:
    from naomi.reader import Reader, _sense_space
    from naomi.statements import Operators
    from naomi.tree import compact
    ops, rd = Operators(_sense_space()), reader()
    good, total = defaultdict(int), defaultdict(int)
    for line in (DATA / f"{split}.tsv").read_text().splitlines():
        group, text, want = line.split("\t")
        rr = rd.read(text)
        got = describe(rr.tree, ops) if rr.tree is not None else "(no tree)"
        total[group] += 1
        good[group] += got == norm(want)
        if verbose and got != norm(want):
            print(f"  {text}\n     want {norm(want)}\n     got  {got}\n     tree {compact(rr.tree) if rr.tree else None}")
    print(split, {g: f"{good[g]}/{n}" for g, n in total.items()}, f"TOTAL {sum(good.values())}/{sum(total.values())}", flush=True)


def stories(split: str, verbose: bool, ckpt: str, retries: int) -> None:
    import train_write_loop as T
    from naomi.memory import Memory
    from naomi.reader import Reader
    from naomi.write_loop import Featurizer, SenseTable, WriteLoop, answer_from_memory
    usvs = T._sense_space()
    fz = Featurizer(SenseTable(usvs, "real", 7), T.RELATIONS)
    model, _ = WriteLoop.load(ckpt, usvs, "cpu")
    rd = reader()
    right = wrong = silent = 0
    items = json.loads((DATA / f"stories_{split}.json").read_text())
    for it in items:
        mem = Memory(usvs, lang=rd.lang)
        for s in it["story"]:
            rr = rd.read(s, known_names=mem.names())
            if rr.tree is not None:
                mem.store(rr, provenance={"source_id": s})
        q = rd.read(it["question"], known_names=mem.names())
        a = answer_from_memory(model, mem, q.tree, fz, retries=retries, others=q.others) if q.tree is not None else None
        got = a.text if a else None
        right += got == it["answer"]
        wrong += got is not None and got != it["answer"]
        silent += got is None and it["answer"] is not None
        if verbose and got != it["answer"]:
            print(f"  {' '.join(it['story'])} | {it['question']} want {it['answer']} got {got}", f"({a.score:.2f})" if got else "")
    print(f"stories {split}: right {right}/{len(items)}, wrong {wrong}, no answer though there is one {silent}", flush=True)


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
    ap.add_argument("split", nargs="?", default="dev")
    ap.add_argument("--stories", action="store_true")
    ap.add_argument("--treebank", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="leave out the first sentences (0-399 were used while changing the grammar)")
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "write_loop_typed_2026-12-22" / "best.pt"))
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    if a.treebank:
        treebank(a.treebank, a.out, a.skip)
    elif a.stories:
        stories(a.split, a.v, a.ckpt, a.retries)
    else:
        structure(a.split, a.v)
