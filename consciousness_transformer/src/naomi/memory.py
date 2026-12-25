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

import numpy as np

from .tree import tree_from_dict, tree_to_dict, walk
from .types import KIND_NAME, KIND_WORD, LAYERS, REL_ROOT, Node, Tree
from .words import GIVEN, NEW, OWN, Words, class_of, is_open


@lru_cache(maxsize=None)
def usual(lemma: str, senses: Tuple[str, ...]) -> Tuple[float, ...]:
    """How common each meaning of a word is: counts in WordNet's tagged text, then its order. Storage: nothing is chosen."""
    out = [(n + 1.0) / (rank + 1.0) for rank, n in enumerate(GIVEN.count(lemma, senses))]
    ours, theirs = (sum(x for x, s in zip(out, senses) if s.startswith("fn.") == own) for own in (True, False))
    if ours and theirs:                         # a word that the language file has a meaning for, and the wordnet others: half each, for it counts none of the first
        return tuple(x / (ours if s.startswith("fn.") else theirs) / 2 for x, s in zip(out, senses))
    return tuple(x / (ours + theirs) for x in out)


def _space():
    from .reader import _sense_space
    return _sense_space()


@dataclass
class Statement:
    tree: Tree                                  # the likeliest reading
    layer: str
    source: str = ""
    sure: Optional[float] = None                # how likely every link of the tree is right; what else it may be is in the tree (``Tree.open``)
    word: str = ""                              # the language, for a statement about a word: one node, its ``form`` the point that was told of it, its
                                                # ``senses`` known meanings it was said to have, its ``sense`` which of its new meanings is meant


def _tells(n: Node) -> bool:
    return n.kind == KIND_NAME or bool(n.senses) and not any(s.startswith(OWN) for s in n.senses)


def words(tree: Tree) -> Set[str]:
    """What ties a statement to others: its names, the words that have a meaning of their own, and those that nobody knows."""
    return {n.lemma for n, _d, _p in walk(tree.root) if _tells(n)}


def _space():
    from .reader import _sense_space
    return _sense_space()


@lru_cache(maxsize=None)
def _ties(lang: str) -> Dict[str, Dict[str, float]]:
    """Part of speech -> way (``around``) -> how much closer than any two words those at its two ends are on average."""
    return json.loads((DIR / f"{lang}_ties.json").read_text(encoding="utf-8"))


@dataclass
class Statement:
    tree: Tree                                  # the likeliest reading
    layer: str
    source: str = ""
    sure: Optional[float] = None                # how likely every link of the tree is right; what else it may be is in the tree (``Tree.open``)
    word: str = ""                              # the language, for a statement about a word: one node, its ``form`` the point that was told of it, its
                                                # ``senses`` known meanings it was said to have, its ``sense`` which of its new meanings is meant


def _tells(n: Node) -> bool:
    return n.kind == KIND_NAME or bool(n.senses) and not any(s.startswith(OWN) for s in n.senses)


def words(tree: Tree) -> Set[str]:
    """What ties a statement to others: its names, the words that have a meaning of their own, and those that nobody knows."""
    return {n.lemma for n, _d, _p in walk(tree.root) if _tells(n)}


def around(tree: Tree, node: Node) -> List[Tuple[str, Node]]:
    """[(way, word)]: every other word with a meaning, and the way to it along the tree: the relations up to where both hang, the word of the
    language's own file that stands there, the relations down. "A glorp is an animal": from glorp up SUBJECT to "be", down OBJECT to animal."""
    up = {id(n): p for n, _d, p in walk(tree.root)}

    def line(n):
        out = [n]
        while up[id(out[-1])] is not None:
            out.append(up[id(out[-1])])
        return out
    mine, found = line(node), []
    at = {id(n): k for k, n in enumerate(mine)}
    for n, _d, _p in walk(tree.root):
        if n is node or n.kind == KIND_NAME or not n.senses or n.senses[0].startswith(NEW) or not _tells(n):
            continue
        theirs = line(n)
        k = next(i for i, x in enumerate(theirs) if id(x) in at)
        j = at[id(theirs[k])]
        if j + k <= FAR:
            top = theirs[k].lemma if j and k and not _tells(theirs[k]) else ""
            found.append(("/".join(x.rel for x in mine[:j]) + "^" + top + "v" + "/".join(x.rel for x in reversed(theirs[:k])) + ":" + n.pos, n))
    return found


def coarser(way: str) -> List[str]:
    """A way, and what it is an instance of: the same without the word in the middle, and only how far it goes and to what class of word."""
    up, rest = way.split("^", 1)
    top, down = rest.rsplit("v", 1)
    down, _c, pos = down.rpartition(":")
    return [way, f"{up}^v{down}:{pos}", f"{sum(len(x.split('/')) for x in (up, down) if x)}:{pos}"]


class Memory:
    def __init__(self):
        self.all: List[Statement] = []
        self._points = None                     # for finding: made when first asked
        self.words = Words()                    # what the encoder looks words up in: the given ones, and those that statements here tell of
        self.unsettled: Set[int] = set()        # statements with a word whose meaning was open or learned when they were read

    def __len__(self) -> int:
        return len(self.all)

    def add(self, tree: Tree, layer: str = LAYERS[0], source: str = "", sure: Optional[float] = None, word: str = "") -> int:
        assert layer in LAYERS, layer
        self.all.append(Statement(tree, layer, source, sure, word))
        i = len(self.all) - 1
        if word:
            self.words.add(self.all[i])
            self._settle()
            return i
        if any(s.startswith(NEW) for n, _d, _p in walk(tree.root) for ss in (n.senses, *(x[2] for x in n.also)) for s in ss):
            self.unsettled.add(i)
        return i

    # ---- words: an entry is a statement like any other
    def learn(self, word: str, tag: str, lang: str, point: Optional[Dict[str, float]] = None, means: Sequence[str] = (), sure: float = 1.0,
              source: str = "", base: str = "", which: str = "1", layer: str = LAYERS[2]) -> int:
        """Writes down what one source tells of a word: a ``point``, or known meanings that it has (``means``: another language's word, another
        name), or only that it is a form of ``base``. Nothing is overwritten: what a word means is the sum of what is told of it
        (``Words.new``), each telling counting as much as ``sure``. ``which``: the number of the new meaning, for a word that has several.
        Whether to write is not decided here."""
        n = Node(REL_ROOT, word, 0, base or word, tag, KIND_WORD, senses=list(means), sense=which, form=dict(point or {}))
        return self.add(Tree(word, n), layer, source, sure, lang)

    @staticmethod
    def told(tree: Tree, node: Node) -> Tuple[Dict[str, float], float]:
        """(point, how many words tell it): what a statement tells of the meaning of one of its words, by plain arithmetic: the middle of the points of
        all its other words that have a meaning of their own. Weighing them by the way they hang together with it was tried and was no better."""
        total, others = defaultdict(float), [n for n, _d, _p in walk(tree.root) if n is not node and n.kind != KIND_NAME
                                             and _tells(n) and not n.senses[0].startswith(NEW)]
        for n in others:
            for p, s in zip(usual(n.lemma, tuple(n.senses)), n.senses):
                for a, v in _space().sense_signature(s).items():
                    total[a] += p * v / len(others)
        return dict(total), float(len(others))

    def _settle(self) -> None:
        """What was read before a word was learned, or forgotten, means now what the word means now."""
        for i in self.unsettled:
            for n, _d, _p in walk(self.all[i].tree.root):
                n.lemma, n.senses = self.words.now(n.token, n.lemma, n.senses)
                n.also = [(p, *self.words.now(n.token, lemma, ss), form) for p, lemma, ss, form in n.also]

    def names(self) -> Set[str]:
        """The names met so far: they settle whether a capital at the start of a sentence is a name's."""
        return {n.lemma for s in self.all for n, _d, _p in walk(s.tree.root) if n.kind == KIND_NAME}

    def clear(self, layer: str) -> None:
        kept, self.all, self.unsettled, self._points = [s for s in self.all if s.layer != layer], [], set(), None
        self.words.forget()
        for s in sorted(kept, key=lambda s: not s.word):        # the words first: then the rest need settling only once
            self.add(s.tree, s.layer, s.source, s.sure, s.word)
        self._settle()

    # ---- finding: by what words mean, in whatever language; by the name for what has only a name
    def _tied(self, tree: Tree) -> Dict[object, int]:
        """What ties a statement to others: {the point of a word with a meaning of its own, or a name, or a word that nobody has explained}."""
        out = {}
        for n, _d, _p in walk(tree.root):
            if n.kind == KIND_NAME or is_open(n.senses):
                if n.kind == KIND_NAME or n.senses:
                    out[n.lemma] = 0
            elif _tells(n):
                row = self._points.meaning(n)[2]
                if row:
                    out[row] = row
        return out

    def _index(self) -> None:
        """Every statement's ties, the new ones added; all again when a word has got another meaning."""
        if self._points is None or self._seen != self.words.changed:
            from .mind import Grapher           # what a word means as one point, open choices included, is worked out in one place
            self._points, self._seen = Grapher(_space(), []), self.words.changed
            self._ties, self._at, self._size, self._done, self._near = {}, [], [], 0, None
        for s in self.all[self._done:]:
            for t in () if s.word else self._tied(s.tree):
                self._at.append((self._ties.setdefault(t, len(self._ties)), len(self._size)))
            self._size.append(sum(1 for _ in walk(s.tree.root)))
            self._done, self._near = self._done + 1, None

    def _alike(self, asked: Sequence[object]) -> np.ndarray:
        """[asked, statement]: how close the closest word of each statement comes to each of these."""
        from scipy import sparse
        p = self._points.points

        def flat(ties):
            rows = [t if isinstance(t, int) else 0 for t in ties]
            ptr = np.concatenate([[0], np.cumsum([len(p.idx[r]) for r in rows])]).astype(np.int64)
            m = sparse.csr_matrix((np.concatenate([p.val[r] for r in rows] + [np.zeros(0, np.float32)]), np.concatenate([p.idx[r] for r in rows] + [np.zeros(0, np.int64)]), ptr), shape=(len(rows), len(p.weight)))
            m = m @ sparse.diags(p.weight)
            return sparse.diags(1.0 / (np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel()) + 1e-9)) @ m
        if self._near is None:
            self._near = flat(list(self._ties)).T.tocsr()
            at = np.array(self._at, dtype=np.int64).reshape(-1, 2)
            self._where = at[:, 0], at[:, 1]
        close = np.maximum((flat(asked) @ self._near).toarray(), 0.0)
        for k, t in enumerate(asked):
            if not isinstance(t, int) and t in self._ties:
                close[k, self._ties[t]] = 1.0
        out = np.zeros((len(asked), len(self.all)), dtype=np.float32)
        for k in range(len(asked)):
            np.maximum.at(out[k], self._where[1], close[k][self._where[0]])
        return out

    def reach(self, question: Tree, room: int = 220, layers: Iterable[str] = LAYERS) -> List[Statement]:
        """The statements nearest to the question, as many as ``room`` words hold, in the order they were told. A word that comes close to little of
        what is stored tells more; what is brought brings on what is near to it, half as strongly."""
        self._index()
        layers, size = set(layers), np.array(self._size)
        free = np.array([s.layer in layers and not s.word for s in self.all], dtype=bool)
        if size[free].sum() <= room if len(size) else True:
            return [s for s, f in zip(self.all, free) if f]
        near, taken, edge, met = np.zeros(len(self.all)), [], {t: 1.0 for t in self._tied(question)}, set()
        while True:
            new = [t for t in edge if t not in met]
            met |= set(new)
            if new:
                close = self._alike(new)
                near += (np.array([edge[t] for t in new]) * np.log(1.0 + len(self.all) / (1.0 + close.sum(1)))) @ close
            free &= size <= room                # one too long for the room that is left does not keep shorter ones out
            if not free.any() or not near[free].any():
                break
            best = len(near) - 1 - int(np.where(free, near, -1.0)[::-1].argmax())       # of equals the one told last
            taken.append(best)
            free[best], room = False, room - size[best]
            edge = {t: 0.5 * min(1.0, float(near[best])) for t in self._tied(self.all[best].tree)}
        return [self.all[i] for i in sorted(taken)]

    # ---- files
    def save(self, path) -> None:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for s in self.all:
                f.write(json.dumps({"tree": tree_to_dict(s.tree), "layer": s.layer, "source": s.source, "sure": s.sure, **({"word": s.word} if s.word else {})}, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path) -> "Memory":
        m = cls()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                m.add(tree_from_dict(d["tree"]), d["layer"], d["source"], d["sure"], d.get("word", ""))
        m._settle()
        return m


def entry_of(g, points, at: np.ndarray, tone: Dict[int, float], share: Optional[np.ndarray] = None, before: Sequence[Dict[int, float]] = ()):
    """A thought of the mind (over its ``Graph`` and ``Points``) as an entry about a word: (the word it points at first, the part of speech that it takes it as, the point that the rest of
    the thought has), for ``Memory.learn``. ``at`` [PARTS, N + earlier thoughts]: where its parts point; ``tone``: its own values; ``share``: how far
    it chose each meaning of each word by then; ``before``: the points of earlier thoughts. Only bookkeeping: that a thought is one to be
    kept is for the mind to say."""
    n, share = len(g.words), g.share if share is None else share
    k = int(at[0, :n].argmax())
    node, mine = g.nodes[k], np.flatnonzero(g.whose == k)
    if node is None or not node.token:
        return None
    chosen = points.sense[g.meanings[mine[share[mine].argmax()]]] if len(mine) else None
    point = dict(tone)
    for j in np.flatnonzero(at[1:].sum(0) > 0.01):
        w = float(at[1:, j].sum())
        theirs = [(1.0, before[j - n])] if j >= n else [(float(share[i]), dict(zip(points.idx[g.meanings[i]].tolist(), points.val[g.meanings[i]].tolist()))) for i in np.flatnonzero(g.whose == j)]
        for q, p in theirs:
            for a, v in p.items():
                point[a] = point.get(a, 0.0) + w * q * v
    return node, class_of(chosen) or node.pos, {points.usvs.axes[a]: v for a, v in point.items()}
