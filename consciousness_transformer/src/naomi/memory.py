"""Memory: what was read and what was thought, kept as meaning trees. It stores and finds; it decides nothing.

A statement keeps every reading the encoder thought possible with its weight, the layer it is in, where it came from, and its
place in the order of telling. How certain something is, and when it was, stands in the tree itself, on USVS dimensions.

``reach`` brings the statements that hang together with a question by shared words, step by step: the lamp, then whoever has to do
with the lamp, then where they went. A rare word ties more closely than a common one. The loop is given all the readings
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
    total = sum(out)
    return tuple(x / total for x in out)


@dataclass
class Statement:
    tree: Tree                                  # the likeliest reading
    layer: str
    source: str = ""
    others: List[Tuple[Tree, float]] = field(default_factory=list)      # what else it may say, with its weight
    sure: Optional[float] = None                # the weight of ``tree`` among its readings

    @property
    def ways(self) -> List[Tuple[Tree, float]]:
        """Every way to read it, with its weight, likeliest first."""
        return [(self.tree, 1.0 if self.sure is None else self.sure), *self.others]


def words(tree: Tree) -> Set[str]:
    """What ties a statement to others: its names and the words that have a meaning of their own."""
    return {n.lemma for n, _d, _p in walk(tree.root) if n.kind == KIND_NAME or any(not s.startswith("fn.") for s in n.senses)}


class Memory:
    def __init__(self):
        self.all: List[Statement] = []
        self.where: Dict[str, List[int]] = defaultdict(list)

    def __len__(self) -> int:
        return len(self.all)

    def add(self, tree: Tree, layer: str = LAYERS[0], source: str = "", others: Sequence[Tuple[Tree, float]] = (), sure: Optional[float] = None) -> int:
        assert layer in LAYERS, layer
        self.all.append(Statement(tree, layer, source, list(others), sure))
        for w in words(tree):
            self.where[w].append(len(self.all) - 1)
        return len(self.all) - 1

    def names(self) -> Set[str]:
        """The names met so far: they settle whether a capital at the start of a sentence is a name's."""
        return {n.lemma for s in self.all for n, _d, _p in walk(s.tree.root) if n.kind == KIND_NAME}

    def clear(self, layer: str) -> None:
        kept, self.all, self.where = [s for s in self.all if s.layer != layer], [], defaultdict(list)
        for s in kept:
            self.add(s.tree, s.layer, s.source, s.others, s.sure)

    def reach(self, question: Tree, room: int = 220, layers: Iterable[str] = LAYERS) -> List[Statement]:
        """The statements nearest to the question, as many as ``room`` words hold, in the order they were told, with all their readings."""
        layers, size = set(layers), (lambda t: sum(1 for _ in walk(t.root)))
        if sum(size(s.tree) for s in self.all if s.layer in layers) <= room:
            return [s for s in self.all if s.layer in layers]
        near, taken, edge = defaultdict(float), {}, {w: 1.0 for w in words(question)}
        while edge:
            for w, close in edge.items():
                tie = close * math.log(1.0 + len(self.all) / (1.0 + len(self.where.get(w, ()))))
                for i in self.where.get(w, ()):
                    if i not in taken and self.all[i].layer in layers:
                        near[i] += tie
            if not near:
                break
            best = max(near, key=lambda i: (near[i], i))        # of equals the one told last
            n = size(self.all[best].tree)
            if n > room:
                break
            room -= n
            taken[best] = near.pop(best)
            edge = {w: 0.5 * min(1.0, taken[best]) for w in words(self.all[best].tree)}
        return [self.all[i] for i in sorted(taken)]

    # ---- files
    def save(self, path) -> None:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for s in self.all:
                f.write(json.dumps({"tree": tree_to_dict(s.tree), "layer": s.layer, "source": s.source, "sure": s.sure,
                                    "others": [[tree_to_dict(t), w] for t, w in s.others]}, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path) -> "Memory":
        m = cls()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                m.add(tree_from_dict(d["tree"]), d["layer"], d["source"], [(tree_from_dict(t), w) for t, w in d["others"]], d["sure"])
        return m
