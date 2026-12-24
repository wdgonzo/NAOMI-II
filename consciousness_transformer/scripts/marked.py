"""Real documents in which people marked how each sentence is to be read (treebanks): the loop gets a stretch of the text with every
reading the encoder saw, and learns to choose the marked one from what stands around it. No question is asked.

Only documents that the encoder was not trained on are of use: of the others it is too sure. The text is not kept in this repository.

  python scripts/marked.py --out /tmp/marked.pkl train:FILE.conllu ... dev:FILE.conllu ...
"""
from __future__ import annotations

import argparse
import os
import pickle
import re
import sys
import time
import warnings
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

from naomi import treebank as TB  # noqa: E402
from naomi.tree import walk  # noqa: E402

_ENC = None


def heads(tree):
    return {n.token_index: p.token_index + 1 if p is not None else 0 for n, _d, p in walk(tree.root) if n.token_index is not None}


def read_document(sents):
    """[(tree, with every place a word may hang; {word: its marked head, -1 for the top})]"""
    global _ENC
    if _ENC is None:
        import torch
        from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space
        from naomi.trees import TreeEncoder
        torch.set_num_threads(1)
        _ENC = TreeEncoder.load(os.environ.get("NAOMI_ENCODER") or DEFAULT_ENCODER_CKPT, _sense_space())
    from train_trees import one
    out = []
    for s in sents:
        got = one(("en", s))
        if got is None or len(got[1]) > 60:
            continue
        rs = _ENC.readings(s.text, "en")
        if rs:
            out.append((rs[0].tree, {i: h - 1 for i, (h, _r) in got[2].items()}))
    return out


def documents(path):
    docs = defaultdict(list)
    for s in TB.read_conllu(path):
        docs[re.sub(r"-\d+$", "", s.sent_id)].append(s)
    return list(docs.values())


def graphs(docs, grapher, room: int = 220):
    """Stretches of a document, as many sentences as fit."""
    for doc in docs:
        part, size = [], 0
        for t, gold in [*doc, (None, None)]:
            n = 0 if t is None else sum(1 for _ in walk(t.root))
            if part and (t is None or size + n > room):
                g = grapher([x for x, _g in part[:-1]], part[-1][0])
                g.asked[:] = 0
                g.right = np.concatenate([marks(g, x, y, s) for s, (x, y) in enumerate(part)]).astype(np.float32)
                yield g
                part, size = [], 0
            if t is not None and n <= room:
                part.append((t, gold))
                size += n


def marks(g, tree, gold, s):
    """For every way of the words of statement ``s``: 1 if it is the marked one. Where the marked one is not offered, none is."""
    nodes = [n for n, _d, _p in walk(tree.root)]
    at = np.flatnonzero(g.stmt == s)
    number = {int(k): n.token_index for k, n in zip(at, nodes) if n.implied is None}
    first = {x[0]: x[1] for x in reversed(tree.open)}               # the head it has in the tree, as the sentence says it
    out = []
    for e in g.edges[g.stmt[g.edges[:, 0]] == s]:
        k, head = int(e[0]), int(e[1])
        w = number.get(k)
        if w is None or w not in gold:
            out.append(0.0)
        elif gold[w] == first.get(w):       # right as it stands: whatever finishing made of that link
            out.append(float(head == g.parent[k]))
        else:
            out.append(float(number.get(head, -1) == gold[w]))
    return np.array(out)


def chosen_right(ways, b):
    """(words with a choice in which the marked head is offered, of them right, of them right by the encoder alone)"""
    n = right = first = 0
    way, weight, ok, of = (x.float().cpu().numpy() for x in (ways, b.way_weight, b.way_right, b.way_of))
    for s in np.unique(of):
        at = np.flatnonzero(of == s)
        if len(at) > 1 and ok[at].any():
            n, right, first = n + 1, right + ok[at[way[at].argmax()]], first + ok[at[weight[at].argmax()]]
    return n, right, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--helpers", type=int, default=2)
    ap.add_argument("--encoder", default="", help="the encoder that reads")
    ap.add_argument("--only", default="", help="K/N: only the documents that this encoder was trained without (train_trees.py --part)")
    a = ap.parse_args()
    got, t0 = {}, time.time()
    os.environ["NAOMI_ENCODER"] = a.encoder
    from train_trees import left_out
    with Pool(a.helpers) as pool:
        for f in a.files:
            part, path = f.split(":", 1)
            docs = [d for d in pool.imap(read_document, [d for d in documents(path) if not a.only or left_out(d[0].sent_id, a.only)]) if d]
            got.setdefault(part, []).extend(docs)
            every = [(next(x[1] for x in t.open if x[0] == w), h, {x[1] for x in t.open if x[0] == w}) for d in docs for t, gold in d for w, h in gold.items()
                     if any(x[0] == w for x in t.open)]
            print(part, Path(path).name, len(docs), "documents", len(every), "sentences; first place right", round(np.mean([x == y for x, y, _o in every]), 3),
                  "offered", round(np.mean([y in o for _x, y, o in every]), 3), f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(got, open(a.out, "wb"), protocol=5)


if __name__ == "__main__":
    main()
