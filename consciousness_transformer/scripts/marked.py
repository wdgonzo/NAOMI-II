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
    """[(readings [(tree, weight)], [whether each is the marked one])]"""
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
        as_said, full = (_ENC.readings(s.text, "en", surface=x) for x in (True, False))
        if full:
            gold = got[2]
            ok = [all(h.get(i, -1) == g for i, (g, _r) in gold.items()) for h in (heads(r.tree) for r in as_said)]
            out.append(([(r.tree, r.prob) for r in full], ok))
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
        for ways, ok in [*doc, (None, None)]:
            n = 0 if ways is None else sum(1 for _ in walk(ways[0][0].root))
            if part and (ways is None or size + n > room):
                g = grapher([w for w, _ok in part[:-1]], part[-1][0])
                g.asked[:] = 0
                g.right = np.array([float(x) for _w, k in part for x in k], dtype=np.float32)
                if any(any(k) and len(k) > 1 for _w, k in part):
                    yield g
                part, size = [], 0
            if ways is not None and n <= room:
                part.append((ways, ok))
                size += n


def chosen_right(ways, b):
    """(statements with a choice in which the marked reading is there, of them right, of them right by the encoder alone, all marked statements)"""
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
            every = [k for d in docs for _w, k in d]
            print(part, Path(path).name, len(docs), "documents", len(every), "sentences; first reading right", round(np.mean([k[0] for k in every]), 3),
                  "among the readings", round(np.mean([any(k) for k in every]), 3), f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(got, open(a.out, "wb"), protocol=5)


if __name__ == "__main__":
    main()
