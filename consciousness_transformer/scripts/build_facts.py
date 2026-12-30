"""The links of naomi.facts, from the wordnet.

    python scripts/build_facts.py --words maker2.gz --out runs/facts/wordnet.npz

A link goes from one meaning that the decoder has a word for to the next such meaning: of a kind that nobody has a word for, the kind above it is taken."""
from __future__ import annotations

import argparse
import gzip
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

KINDS = "is a kind of", "is a part of", "is the opposite of", "is a member of", "is made of", "brings about", "cannot be without", "is like"


def links(senses: list) -> list:
    from nltk.corpus import wordnet as wn
    at, out = {s: i for i, s in enumerate(senses)}, set()

    def next_up(s, seen):
        for h in s.hypernyms() + s.instance_hypernyms():
            if h.name() in at:
                yield h.name()
            elif h.name() not in seen:
                yield from next_up(h, seen | {h.name()})
    for name, i in at.items():
        try:
            s = wn.synset(name)
        except Exception:                       # the wordnet cannot find a few of its own names
            continue
        put = (lambda kind, others: out.update((i, KINDS.index(kind) + 1, at[o]) for o in others if o in at and at[o] != i))
        names = (lambda xs: [x.name() for x in xs])
        put("is a kind of", next_up(s, frozenset()))
        put("is a part of", names(s.part_holonyms()))
        put("is a member of", names(s.member_holonyms()))
        put("is made of", names(s.substance_meronyms()))
        put("brings about", names(s.causes()))
        put("cannot be without", names(s.entailments()))
        put("is like", names(s.similar_tos()))
        near = {a.synset().name() for l in s.lemmas() for a in l.antonyms()}
        put("is the opposite of", near)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words"), ap.add_argument("--out", default="runs/facts/wordnet.npz")
    a = ap.parse_args()
    senses = pickle.load(gzip.open(a.words, "rb"))["plain"]["words"]["senses"]
    x = np.array(links(senses), dtype=np.int32)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, links=x, kinds=np.array(KINDS), senses=np.array(senses))
    print(len(x), "links between", len(senses), "meanings", {KINDS[k - 1]: n for k, n in sorted(Counter(x[:, 1].tolist()).items())})


if __name__ == "__main__":
    main()
