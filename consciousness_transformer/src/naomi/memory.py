"""Memory: what was read and what was thought, kept as meaning trees. It stores and finds; it decides nothing.

A statement keeps, word by word, every place the encoder thought possible with its weight, the layer it is in, where it came from, and its
place in the order of telling. How certain something is, and when it was, stands in the tree itself, on USVS dimensions.

``reach`` brings the statements that hang together with a question by shared words, step by step: the lamp, then whoever has to do
with the lamp, then where they went. A rare word ties more closely than a common one. The mind is given all the readings
of each, with their weights, and chooses.
"""
from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .tree import tree_from_dict, tree_to_dict, walk
from .types import KIND_NAME, LAYERS, Tree


@lru_cache(maxsize=None)
def usual(lemma: str, senses: Tuple[str, ...]) -> Tuple[float, ...]:
    """How common each meaning of a word is: counts in WordNet's tagged text, then its order. Storage: nothing is chosen."""
    from nltk.corpus import wordnet as wn
    out = []
    for rank, s in enumerate(senses):
        try:
            count = max((x.count() for x in wn.synset(s).lemmas() if x.name().lower() == lemma), default=0)
        except Exception:                       # a function word's meaning: not in WordNet
            count = 0
        out.append((count + 1.0) / (rank + 1.0))
    ours, theirs = (sum(x for x, s in zip(out, senses) if s.startswith("fn.") == own) for own in (True, False))
    if ours and theirs:                         # a word that the language file has a meaning for, and the wordnet others: half each, for it counts none of the first
        return tuple(x / (ours if s.startswith("fn.") else theirs) / 2 for x, s in zip(out, senses))
    return tuple(x / (ours + theirs) for x in out)


@dataclass
class Statement:
    tree: Tree                                  # the likeliest reading
    layer: str
    source: str = ""
    sure: Optional[float] = None                # how likely every link of the tree is right; what else it may be is in the tree (``Tree.open``)


def words(tree: Tree) -> Set[str]:
    """What ties a statement to others: its names and the words that have a meaning of their own."""
    return {n.lemma for n, _d, _p in walk(tree.root) if n.kind == KIND_NAME or (n.senses and not any(s.startswith("fn.") for s in n.senses))}


class Memory:
    def __init__(self):
        self.all: List[Statement] = []
        self.where: Dict[str, List[int]] = defaultdict(list)

    def __len__(self) -> int:
        return len(self.all)

    def add(self, tree: Tree, layer: str = LAYERS[0], source: str = "", sure: Optional[float] = None) -> int:
        assert layer in LAYERS, layer
        self.all.append(Statement(tree, layer, source, sure))
        for w in words(tree):
            self.where[w].append(len(self.all) - 1)
        return len(self.all) - 1

    def names(self) -> Set[str]:
        """The names met so far: they settle whether a capital at the start of a sentence is a name's."""
        return {n.lemma for s in self.all for n, _d, _p in walk(s.tree.root) if n.kind == KIND_NAME}

    def clear(self, layer: str) -> None:
        kept, self.all, self.where = [s for s in self.all if s.layer != layer], [], defaultdict(list)
        for s in kept:
            self.add(s.tree, s.layer, s.source, s.sure)

    def reach(self, question: Tree, room: int = 220, layers: Iterable[str] = LAYERS) -> List[Statement]:
        """The statements nearest to the question, as many as ``room`` words hold, in the order they were told."""
        layers, size = set(layers), (lambda t: sum(1 for _ in walk(t.root)))
        if sum(size(s.tree) for s in self.all if s.layer in layers) <= room:
            return [s for s in self.all if s.layer in layers]
        near, taken, edge = defaultdict(float), {}, {w: 1.0 for w in words(question)}
        while True:
            for w, close in edge.items():
                tie = close * math.log(1.0 + len(self.all) / (1.0 + len(self.where.get(w, ()))))
                for i in self.where.get(w, ()):
                    if i not in taken and self.all[i].layer in layers:
                        near[i] += tie
            if not near:
                break
            best = max(near, key=lambda i: (near[i], i))        # of equals the one told last
            n, tie = size(self.all[best].tree), near.pop(best)
            taken[best] = n <= room             # one too long for the room that is left does not keep shorter ones out
            edge = {w: 0.5 * min(1.0, tie) for w in words(self.all[best].tree)} if taken[best] else {}
            room -= n * taken[best]
        return [self.all[i] for i in sorted(taken) if taken[i]]

    # ---- files
    def save(self, path) -> None:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for s in self.all:
                f.write(json.dumps({"tree": tree_to_dict(s.tree), "layer": s.layer, "source": s.source, "sure": s.sure}, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path) -> "Memory":
        m = cls()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                m.add(tree_from_dict(d["tree"]), d["layer"], d["source"], d["sure"])
        return m
