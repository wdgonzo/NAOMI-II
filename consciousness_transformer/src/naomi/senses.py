"""Which meaning does a word have here? Decided for one question at a time, never once and for all.

Memory keeps every meaning a word can have. When statements are read together for a question, their words settle each
other: "hammer" is a part of a gun or a tool; next to "if someone hides a tool" the tool is the reading that makes the two
statements about the same thing. The choice is not certain, so a thought that rests on it is less sure, and says so.

Evidence for a meaning: how common it is (counted in WordNet's tagged text), whether it is the same thing or a kind of the
thing (USVS category axes) in the same place of a statement about the same event, and how close it lies to the rest (USVS).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

from .statements import Clause, Operators, ThoughtWeb, clause_of, is_operator, split_conditional
from .tree import walk
from .types import KIND_NAME, Node, Tree

LINK = 5.5              # log-odds that a shared kind in the same place is worth: enough for a meaning 200 times rarer
BELIEF = 3.5            # the same evidence, as counted for how sure the choice is: that it would fit is no proof
CONTEXT = 1.0           # log-odds per unit of closeness to the other words
MOST = 40               # meanings weighed per word
ROUNDS = 3

Word = Tuple[str, str]


def word_of(n: Node) -> Word:
    return n.lemma, n.senses[0].rsplit(".", 2)[-2] if n.senses else n.pos


def is_open(n: Node) -> bool:
    return n.sense is None and len(n.senses) > 1 and n.kind != KIND_NAME and not is_operator(n)


@lru_cache(maxsize=100000)
def prior(lemma: str, senses: Tuple[str, ...]) -> Tuple[float, ...]:
    """How common each meaning is: counts in WordNet's tagged text, then its order."""
    from nsm_ct.wordnet import _wn
    out = []
    for rank, s in enumerate(senses):
        try:
            count = max((x.count() for x in _wn().synset(s).lemmas() if x.name().lower() == lemma), default=0)
        except Exception:
            count = 0
        out.append((count + 1.0) / (rank + 1.0))
    total = sum(out)
    return tuple(x / total for x in out)


@dataclass
class Settled:
    sense: str
    sure: float


def _clauses(tree: Tree, ops: Operators) -> List[Clause]:
    parts = split_conditional(tree, ops)
    return [clause_of(tree.root, ops)] if parts is None else [*parts[0], parts[1]]


def settle(web: ThoughtWeb, question: Optional[Tree] = None) -> Dict[Word, Settled]:
    """Choose a meaning for every open word of the web and the question, the same one for the same word, in place."""
    ops, usvs = web.ops, web.ops.usvs
    trees = [s.tree for s in web.live()] + ([question] if question is not None else [])
    nodes = [n for t in trees for n, _d, _p in walk(t.root)]
    opens: Dict[Word, List[Node]] = {}
    for n in nodes:
        if is_open(n):
            opens.setdefault(word_of(n), []).append(n)
    if not opens:
        return {}
    choices: Dict[Word, Tuple[str, ...]] = {w: tuple(ns[0].senses[:MOST]) for w, ns in opens.items()}
    base = {w: np.log(np.array(prior(w[0], c))) for w, c in choices.items()}

    def meanings(n: Node) -> Tuple[object, Tuple[str, ...]]:
        if is_open(n):
            return word_of(n), choices[word_of(n)]
        s = n.sense or (n.senses[0] if n.senses else None)
        return s, (s,) if s else ()

    # Words in the same place of statements about the same event, and the events themselves.
    places: Dict[tuple, Dict[object, Tuple[str, ...]]] = {}
    heads: Dict[object, Tuple[str, ...]] = {}
    for t in trees:
        for c in _clauses(t, ops):
            if c.head.lemma and not is_operator(c.head):
                heads.setdefault(*meanings(c.head))
            for rel, a in c.args:
                if a.kind != KIND_NAME and not is_operator(a):
                    k, m = meanings(a)
                    places.setdefault((c.head.lemma, rel), {})[k] = m
    partners: Dict[Word, Dict[object, Tuple[str, ...]]] = {w: {} for w in opens}
    for group in [*places.values(), heads]:
        for w in group:
            if w in partners:
                partners[w].update({k: m for k, m in group.items() if k != w})

    vec: Dict[str, Optional[np.ndarray]] = {}

    def unit(s: str) -> Optional[np.ndarray]:
        if s not in vec:
            v = usvs.sense_dense(s)
            size = float(np.linalg.norm(v)) if v is not None else 0.0
            vec[s] = v / size if size else None
        return vec[s]

    share: Dict[object, np.ndarray] = {w: np.exp(b) for w, b in base.items()}
    everyone = {k: m for g in [*places.values(), heads] for k, m in g.items()}
    belief: Dict[Word, np.ndarray] = {}
    for _ in range(ROUNDS):
        now: Dict[object, np.ndarray] = {}
        likely = {k: unit(m[int(np.argmax(share[k]))] if k in share else m[0]) for k, m in everyone.items() if m}
        for w, senses in choices.items():
            score, linked = base[w].copy(), np.zeros(len(senses))
            around = [v for k, v in likely.items() if k != w and v is not None]
            mid = np.mean(around, axis=0) if around else None
            for i, s in enumerate(senses):
                best = 0.0
                for k, m in partners[w].items():
                    p = share.get(k)
                    for j, t in enumerate(m):
                        if usvs.is_a(s, t) or usvs.is_a(t, s):
                            best = max(best, float(p[j]) ** 0.5 if p is not None else 1.0)
                score[i] += LINK * best
                linked[i] = best
                v = unit(s)
                if mid is not None and v is not None:
                    score[i] += CONTEXT * float(v @ mid)
            e = np.exp(score - score.max())
            now[w] = e / e.sum()
            less = np.exp(score - (LINK - BELIEF) * linked - score.max())
            belief[w] = less / less.sum()
        share = now
    out: Dict[Word, Settled] = {}
    for w, senses in choices.items():
        i = int(np.argmax(share[w]))
        out[w] = Settled(senses[i], float(belief[w][i]))
        for n in opens[w]:
            n.sense = senses[i]
    for w, x in out.items():
        web.sure[x.sense] = min(web.sure.get(x.sense, 1.0), x.sure)
    for s in web.items.values():
        s.changed()
    return out
