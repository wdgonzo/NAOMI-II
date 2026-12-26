"""A free point of USVS -> the words that say it. "Red ball" may be one point; a language says it with two words.

The point is taken apart against what the word store has (``naomi.words``: the given words and those learned since): the meaning that explains most of
what is left, all weights worked out again, and on until nothing worth a word is left. How many words that takes is not given and has no limit;
when to stop is learned (``Apart``, a few numbers), and before training it goes by whether the next word explains any real part of the rest and is there with
most of its own weight: a word that is meant is there whole, a trace of a near meaning is not.

What a point cannot hold is who did what: "the dog saw the man" and "the man saw the dog" would be the same sum. So only what describes a thing is
in one point with it (``fold``); whatever has a part of its own in what happens stays a branch of the tree.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import sparse

from .trees import HAS_A_SUBJECT
from .reader import FN_PREFIX, _sense_space
from .types import Node, Tree
from .words import GIVEN, OPEN, Words, _pairs


@dataclass
class Found:
    sense: str
    weight: float                               # how much of it is in the point
    words: List[Tuple[str, str, float]]         # (base form, part of speech, how usual it is for this meaning), likeliest first


class Sayable:
    """Every meaning that a language has a word for, as rows of one matrix, and the words. From the shared word store, so a word learned is a word said."""

    def __init__(self, lang: str, words: Words = GIVEN):
        self.usvs, called = _sense_space(), defaultdict(dict)
        given = words.of(lang)
        met = given.in_text()                   # of two words for the same, the one that people use
        for w in given.spellings():
            for tag, flat in given.entry(w).get("m", {}).items():
                got = _pairs(flat)
                for rank, (s, n) in enumerate(got):
                    called[s][w, tag] = (n + 1.0) / (rank + 1.0) * (1.0 + np.log1p(met.get(w, 0)))
        for (l, w), told in words.learned.items():
            for t, base, s in words.new(w, lang) if l == lang else ():
                called[s][base, t] = 1.0
        for (l, w), rs in self.usvs._fn_index.items():
            for pos, s in rs if l == lang and "(" not in w else ():
                as_ = given.entry(w).get("n", {})               # how often it was met as what
                for tag in pos:
                    called[s][w, tag] = (1.0 + np.log1p(met.get(w, 0))) * (as_.get(tag, 0) + 0.1) / (sum(as_.values()) + 0.1)
        self.senses, rows = [], []
        for s in sorted(called):
            at = self.usvs.sparse(s)
            if at is not None and len(at[0]):
                self.senses.append(s), rows.append(at)
        ptr = np.concatenate([[0], np.cumsum([len(a) for a, _v in rows])])
        self.m = sparse.csr_matrix((np.concatenate([v for _a, v in rows]).astype(np.float64), np.concatenate([a for a, _v in rows]), ptr), shape=(len(rows), len(self.usvs.axes)))
        self.size = np.sqrt(np.asarray(self.m.multiply(self.m).sum(1)).ravel()) + 1e-12
        self.unit = sparse.diags(1.0 / self.size) @ self.m
        self.called = {s: sorted(((w, t, n) for (w, t), n in called[s].items()), key=lambda x: -x[2]) for s in self.senses}


@lru_cache(maxsize=None)
def sayable(lang: str) -> Sayable:
    return Sayable(lang)


class Apart(nn.Module):
    """Whether to take one more word: by how much of what is left the best next one explains, how much is left of the whole, and how much of the
    word itself is there."""

    def __init__(self):
        super().__init__()
        self.slope, self.at = nn.Parameter(torch.tensor([4.0, 4.0, 4.0])), nn.Parameter(torch.log(torch.tensor([0.05, 0.005, 0.3])))

    def forward(self, seen: torch.Tensor) -> torch.Tensor:
        """``seen`` [..., 3]. Log-odds of going on."""
        x = seen.clamp(min=1e-9).log()
        p = torch.nn.functional.logsigmoid(self.slope * (x - self.at)).sum(-1)
        return p - torch.log(-torch.expm1(p.clamp(max=-1e-6)))

    @torch.no_grad()
    def on(self, seen: Sequence[float]) -> bool:
        return float(self(torch.tensor(seen))) > 0


def take_apart(point, say: Sayable, apart: Apart, trace: list = None, tag: str = "") -> List[Found]:
    """``point``: {dimension's number: value} or a dense vector. ``tag``: the part of speech of its node, for words that mean the same. ``trace`` gets what it saw before each choice, and the meaning, to learn from."""
    x = np.zeros(say.m.shape[1])
    if isinstance(point, dict):
        x[list(point)] = list(point.values())
    else:
        x[:] = point
    whole, rest, got, much = float(x @ x), x.copy(), [], np.zeros(0)
    while whole > 0:
        left = float(rest @ rest)
        s = say.unit @ rest
        s[got] = 0.0
        k = int(s.argmax())
        same = np.flatnonzero(s >= s[k] - 1e-6 * abs(s[k]))         # "do" and "now" point the same way, one half as far: the one that is there whole
        k = int(min(same, key=lambda j: (round(abs(float(np.log(max(s[j], 1e-9) / say.size[j]))), 3), all(t != tag for _w, t, _n in say.called[say.senses[j]]))))
        gain = max(float(s[k]), 0.0) ** 2 / max(left, 1e-12)
        seen = gain, left / whole, float(s[k]) / say.size[k]
        if trace is not None:
            trace.append((seen, say.senses[k]))
        if not apart.on(seen):
            break
        got.append(k)
        b = say.m[got].toarray()
        much = np.linalg.lstsq(b.T, x, rcond=None)[0]
        rest = x - much @ b
    return [Found(say.senses[k], round(float(w), 3), say.called[say.senses[k]]) for k, w in zip(got, much)]


def blend(senses: Sequence[str], weights: Sequence[float] = ()) -> Dict[int, float]:
    """The one point that these meanings come to together."""
    out: Dict[int, float] = defaultdict(float)
    for s, w in zip(senses, weights or [1.0] * len(senses)):
        for a, v in zip(*_sense_space().sparse(s)):
            out[int(a)] += w * float(v)
    return dict(out)


@lru_cache(maxsize=None)
def _hangs(lang: str) -> Dict[Tuple[str, str], str]:
    """(part of speech of a word, of one that hangs on it) -> the relation that this mostly is, counted from the language's treebank."""
    import gzip
    import json
    from .reader import CT_DIR
    from .trees import counted_name
    with gzip.open(CT_DIR / "data" / "treebank" / "counted_orders.json.gz", "rt") as f:
        d = json.load(f)
    most: Dict[Tuple[str, str], Tuple[int, str]] = {}
    for h, t, r, n, *_p in d["languages"][counted_name(lang).split("-", 1)[1]]["links"]:
        key = d["tags"][h], d["tags"][t]
        most[key] = max(most.get(key, (0, "")), (n, d["relations"][r]))
    return {k: r for k, (_n, r) in most.items()}


@lru_cache(maxsize=None)
def _by_form() -> Dict[str, List[Dict[str, float]]]:
    """Part of speech -> the points that a form of its words can say beside their meaning ("walked": before now; "kings": many)."""
    from .reader import _form_points
    from .trees import VERBAL
    said = _form_points()
    return {**{t: [p for k, p in said.items() if k != MANY] for t in VERBAL}, OPEN[0]: [said[MANY]]}


NEAR = 0.3                      # how far a value may be off and still be meant
MANY = "Plur"                                   # the value of the treebanks that nouns have and verbs do not


def spelled_out(tree: Tree, lang: str, apart: Apart, heard: Optional[Dict[Tuple[str, str], str]] = None) -> Tree:
    """The tree with every free point said in words: one for the node itself, which keeps the part of speech that the tree gives it, and what is left hanging on it.
    ``heard``: (meaning, part of speech) -> the word that it was last said with in this conversation, which is then said again."""
    from .trees import FORCES, GRADED, R_SPECIFIES, language, meaning_of
    meaning = (lambda w: {sid for _pos, sid in _sense_space()._fn_index.get((lang, w), ())})
    kinds = {meaning_of(f)[1]: _sense_space().sense_signature(meaning_of(f)[1][0]) for f in FORCES if f and f not in HAS_A_SUBJECT}
    say, number = sayable(lang), [10 ** 6]

    greater = [meaning(w) for w in language(lang)["degree"].values()]

    def go(n: Node) -> Node:
        kids = [go(c) for c in n.children]
        if n.pos in GRADED:                                     # "tall" and "more": the form of the word itself says it, if it has one
            kids = [replace(c, implied=number[0]) if c.rel == R_SPECIFIES and any(set(c.senses) & m for m in greater) else c for c in kids]
        if not n.point:
            return replace(n, children=kids)
        kind = next((k for k, p in kinds.items() if set(p) <= set(n.point) and sum((n.point.get(d, 0.0) - p.get(d, 0.0)) ** 2 for d in {*p, *n.point}) < NEAR ** 2 * sum(v * v for v in p.values())), None)
        if kind:                                                # what the clause does (it asks): no word of its own, it is in how the clause is said
            return replace(n, senses=list(kind), point={}, implied=number[0], children=kids)
        axis = say.usvs._axis_index
        found = take_apart({axis[d]: v for d, v in n.point.items() if d in axis}, say, apart, tag=n.pos)
        if not found:
            return replace(n, children=kids)
        as_ = [next((w for w in f.words if w[1] == n.pos), None) for f in found]
        top = max(range(len(found)), key=lambda i: (as_[i] is not None, found[i].weight * say.size[say.senses.index(found[i].sense)]))
        more, form = [], dict(n.form)
        for i, f in enumerate(found):
            if i != top:
                own = {d: f.weight * v for d, v in say.usvs.sense_signature(f.sense).items()}
                if any(set(p) == set(own) and max(abs(p[d] - own[d]) for d in p) < NEAR for p in _by_form().get(n.pos, ())):
                    form.update({d: form.get(d, 0.0) + v for d, v in own.items()})         # what the form of the word itself says needs no word of its own
                    continue
                word, tag, _n = f.words[0]
                number[0] += 1
                more.append(Node(_hangs(lang).get((n.pos, tag), "MODIFICATION"), word, number[0], word, tag, senses=[f.sense]))
        word, tag, _n = as_[top] or found[top].words[0]
        word = (heard or {}).get((found[top].sense, n.pos), word)
        joins = found[top].sense.startswith(FN_PREFIX) and tag != n.pos             # "or" stands for a noun where it joins two; what it is itself says where it stands
        return replace(n, originally=tag if joins else n.originally, token=word, lemma=word, pos=n.pos or tag, senses=[found[top].sense], form=form, point={}, children=more + kids)
    return replace(tree, root=go(tree.root))
