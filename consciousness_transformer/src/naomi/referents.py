"""Who is "she"? Finds, for a pronoun, the earlier mention it stands for, with a probability, and says what it chose from.

What a pronoun asks for (a male, a female, a thing, several) is read from its dimensions, which the lexicon of each
language gives; nothing here knows a pronoun by name. How much nearness, being the subject, agreement and so on count is
learned from text in which people marked who is meant (scripts/train_referents.py, UD English GUM). Which words are usually
a he, a she or an it is counted from text (quantum_parser/scripts/build_pronoun_counts.py).

Memory keeps the sentence as it was said. The link is stored beside it, and only the view that the loop reads puts the
person in the pronoun's place.
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .statements import (AX_AND, AX_KNOWN, AX_MINE, AX_SOMEONE, AX_SOMETHING, PERSON, R_COORD, R_INDIRECT, R_OBJECT, R_SUBJECT, Operators,
                         is_operator, sense_of, split_conditional)
from .tree import copy_node, walk
from .types import KIND_NAME, Node, Tree

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "data" / "referents" / "weights.json"
KINDS = ("MALE", "FEMALE", AX_SOMETHING, "PEOPLE")
AX_SAME = "THE_SAME"
SOLID = "physical_entity.n.01"
TAKING_PART = (R_SUBJECT, R_OBJECT, R_INDIRECT)
WINDOW = 5                  # sentences back
SURE_ENOUGH, CLEAR = 0.3, 2.0   # taken from this probability on, if twice that of the next; the probabilities are calibrated
                                # (0.3 is right about 1 time in 3, 0.9 19 in 20), and what is thought from a link is no surer
SMOOTH = 4.0
MANY = ("PLURAL",)

FEATURES = ("distance", "same_sentence", "subject", "object", "same_place", "name", "pronoun", "fits_count", "person", "many",
            "times", "rank", "same_event", "inside", "chain_agrees", "chain_disagrees", "solid", "just_before", "fresh",
            "none", "none_thing", "none_thing_subject", "none_thing_alone", "none_many", "none_crowd", "none_thing_crowd")
# What counts for an "it" does not count the same for a "she".
FOR_THINGS = ("distance", "same_sentence", "subject", "object", "same_place", "name", "pronoun", "person", "times", "rank", "just_before")
FEATURES += tuple("thing_" + k for k in FOR_THINGS)


@dataclass
class Mention:
    word: str
    place: str                              # relation to its head
    sentence: int
    at: int                                 # token index
    event: Tuple[int, Optional[int]]        # the clause head it belongs to
    name: bool = False
    person: Optional[bool] = None           # None: unknown
    solid: bool = False                     # something one can touch
    many: bool = False
    alone: bool = False                     # nothing else takes part in its event ("it rained")
    asks: Tuple[str, ...] = ()              # for a pronoun: the kinds it can stand for
    own: bool = False                       # "his": stands inside another phrase
    self_: bool = False                     # "himself"
    inside: bool = False                    # part of another noun phrase
    node: Optional[Node] = None
    record: Optional[int] = None            # the memory record it stands in


@dataclass
class Entity:
    first: Mention
    last: Mention
    times: int = 1
    asks: List[Tuple[str, ...]] = field(default_factory=list)   # what earlier pronouns for it asked for


@lru_cache(maxsize=4)
def _counts(lang: str) -> dict:
    f = ROOT.parent / "quantum_parser" / "lexicons" / f"{lang}_pronouns.json.gz"
    if not f.exists():
        return {"words": {}, "total": [1, 1, 1, 1]}
    with gzip.open(f, "rt", encoding="utf-8") as h:
        return json.load(h)


def usual(word: str, asks: Sequence[str], lang: str = "en") -> float:
    """Log of how much more often than usual people use such a pronoun after this word."""
    d = _counts(lang)
    c, total = d["words"].get(word, (0,) * len(KINDS)), d["total"]
    out = -9.0
    for k in asks:
        i = KINDS.index(k)
        base = total[i] / sum(total)
        out = max(out, math.log((c[i] + SMOOTH * base) / (sum(c) + SMOOTH)) - math.log(base))
    return out if out > -9.0 else 0.0


def features(p: Mention, e: Optional[Entity], rank: int, lang: str = "en", crowd: int = 0) -> np.ndarray:
    v = dict.fromkeys(FEATURES, 0.0)
    if e is None:
        thing = AX_SOMETHING in p.asks
        v["none_crowd"] = math.log1p(crowd)             # early in a text, little else can be meant
        v["none_thing_crowd"] = thing * v["none_crowd"]
        v["none"], v["none_thing"], v["none_many"] = 1.0, float(thing), float("PEOPLE" in p.asks)
        v["none_thing_subject"], v["none_thing_alone"] = float(thing and p.place == R_SUBJECT), float(thing and p.alone)
        return np.array([v[k] for k in FEATURES])
    c = e.last
    v["distance"] = math.log1p(p.sentence - c.sentence)
    v["same_sentence"] = float(p.sentence == c.sentence)
    v["subject"], v["object"] = float(c.place == R_SUBJECT), float(c.place == R_OBJECT)
    v["same_place"] = float(c.place == p.place)
    v["name"], v["pronoun"] = float(e.first.name), float(bool(c.asks))
    v["fits_count"] = 0.0 if e.first.asks else usual(e.first.word, p.asks, lang)
    wants_person = AX_SOMETHING not in p.asks
    if e.first.person is not None and not e.first.asks:
        v["person"] = 1.0 if e.first.person == wants_person else -1.0
    v["many"] = 0.0 if e.first.asks else (1.0 if e.first.many == ("PEOPLE" in p.asks) else -1.0)
    v["times"], v["rank"] = math.log1p(e.times), math.log1p(rank)
    v["same_event"] = float(c.event == p.event and not p.own and not p.self_)       # "John hit him": somebody else
    v["inside"] = float(c.inside)
    v["solid"] = float(e.first.solid)
    v["just_before"], v["fresh"] = float(p.sentence - c.sentence == 1), float(e.times == 1 and p.sentence - c.sentence <= 1)
    for a in e.asks:
        if set(a) & set(p.asks):
            v["chain_agrees"] = 1.0
        else:
            v["chain_disagrees"] = 1.0
    if AX_SOMETHING in p.asks:
        for k in FOR_THINGS:
            v["thing_" + k] = v[k]
    return np.array([v[k] for k in FEATURES])


def candidates(p: Mention, entities: Sequence[Entity]) -> List[Entity]:
    """Everybody spoken of lately, latest first. Two who take part in one event are two ("John hit him"), unless the
    pronoun says it is the same one, and then it is ("John hit himself")."""
    near = [e for e in entities if p.sentence - e.last.sentence <= WINDOW and (e.last.sentence, e.last.at) < (p.sentence, p.at)]
    if p.place in TAKING_PART and not p.own:
        beside = [e for e in near if e.last.event == p.event and e.last.place in TAKING_PART]
        near = beside if p.self_ and beside else [e for e in near if e not in beside]
    return sorted(near, key=lambda e: (e.last.sentence, e.last.at), reverse=True)


def score(p: Mention, cands: Sequence[Entity], w: np.ndarray, lang: str = "en") -> np.ndarray:
    """Probability of every candidate, and last of none."""
    x = np.stack([features(p, e, i, lang) for i, e in enumerate(cands)] + [features(p, None, 0, lang, len(cands))]) @ w
    x = np.exp(x - x.max())
    return x / x.sum()


def chosen(p: np.ndarray) -> bool:
    top = np.sort(p[:-1])[::-1]
    return len(top) > 0 and top[0] >= SURE_ENOUGH and (len(top) == 1 or top[0] >= CLEAR * top[1])


@lru_cache(maxsize=1)
def weights() -> np.ndarray:
    d = json.loads(WEIGHTS.read_text())
    return np.array([d["weights"][k] for k in FEATURES])


# ---- from trees
def asks_for(n: Node, ops: Operators) -> Tuple[str, ...]:
    if not (is_operator(n) and ops.has(n, AX_KNOWN)):
        return ()
    asked = tuple(k for k in KINDS if ops.has(n, k))
    return asked or (("MALE", "FEMALE") if ops.has(n, AX_SOMEONE) else ())


def mentions_of(tree: Tree, sentence: int, ops: Operators) -> List[Mention]:
    """Who and what a sentence speaks of, in the order it does."""
    general = split_conditional(tree, ops)
    slots = general is not None and any(ops.is_variable(a) or ops.is_typed_variable(a) for c in general[0] for _r, a in c.args)
    out = []

    def go(n: Node, parent: Optional[Node], event: Optional[Node], inside: bool):
        asks = asks_for(n, ops)
        noun = n.token_index is not None and not is_operator(n) and (n.kind == KIND_NAME or n.pos == "NOUN") and not ops.is_hole(n)
        joined = is_operator(n) and ops.has(n, AX_AND) and sum(c.rel == R_COORD and (c.kind == KIND_NAME or c.pos == "NOUN") for c in n.children) > 1
        if n.token_index is not None and (asks or noun or joined) and not (slots and asks):
            sense = sense_of(n)
            out.append(Mention(n.lemma, n.rel, sentence, n.token_index, (sentence, event.token_index if event else None),
                               name=n.kind == KIND_NAME, person=None if n.kind == KIND_NAME or not sense or joined else ops.is_a(sense, PERSON),
                               solid=bool(sense) and not joined and n.kind != KIND_NAME and ops.is_a(sense, SOLID),
                               alone=event is not None and len(event.children) == 1,
                               many=joined or any(m in n.subtypes for m in MANY), asks=asks, own=bool(asks) and ops.has(n, AX_MINE),
                               self_=ops.has(n, AX_SAME) and bool(asks), inside=inside, node=n))
        clause = not noun and not asks and not is_operator(n)
        for c in n.children:
            go(c, n, n if clause else event, inside or noun)

    go(tree.root, None, None, False)
    return sorted(out, key=lambda m: m.at)


class Discourse:
    """The people and things a text has spoken of so far."""

    def __init__(self, ops: Operators, lang: str = "en"):
        self.ops, self.lang = ops, lang
        self.entities: List[Entity] = []
        self.sentence = 0

    def copy(self) -> "Discourse":
        d = Discourse(self.ops, self.lang)
        d.entities = [Entity(e.first, e.last, e.times, list(e.asks)) for e in self.entities]
        d.sentence = self.sentence
        return d

    def _enter(self, m: Mention, e: Optional[Entity] = None) -> Entity:
        if e is None and not m.asks:
            e = next((x for x in reversed(self.entities) if x.first.word == m.word and x.first.name == m.name and not x.first.asks), None)
        if e is None:
            e = Entity(m, m)
            self.entities.append(e)
        else:
            e.last, e.times = m, e.times + 1
        if m.asks:
            e.asks.append(m.asks)
        return e

    def read(self, tree: Tree, record: Optional[int] = None) -> Dict[int, dict]:
        """token index of each pronoun -> which mention it stands for (record and token), how sure, and who else it could
        have been. Pronouns that stay open are left out."""
        links: Dict[int, dict] = {}
        self.entities = [e for e in self.entities if self.sentence - e.last.sentence <= WINDOW]
        for m in mentions_of(tree, self.sentence, self.ops):
            m.record = record
            if not m.asks:
                self._enter(m)
                continue
            cands = candidates(m, self.entities)
            p = score(m, cands, weights(), self.lang)
            best = int(np.argmax(p[:-1])) if cands else -1
            if chosen(p) and cands[best].first.node is not None and not cands[best].first.asks:
                e = cands[best]
                links[m.at] = {"record": e.first.record, "at": e.first.at, "said": m.word, "word": e.first.word, "sure": float(p[best]),
                               "instead": {c.first.word: round(float(q), 2) for c, q in zip(cands, p) if c is not e and q >= 0.05}}
                self._enter(m, e)
        self.sentence += 1
        return links


def node_at(tree: Tree, at: int) -> Optional[Node]:
    return next((n for n, _d, _p in walk(tree.root) if n.token_index == at), None)


def fill(tree: Tree, links: Dict[int, Node], ops: Operators) -> Tree:
    """``tree`` with everybody in place of the pronoun that stands for them."""
    def go(n: Node) -> Node:
        link = links.get(n.token_index)
        kids = [go(c) for c in n.children]
        if link is None:
            m = copy_node(n)
            m.children = kids
            return m
        who = copy_node(link)
        who.children = [c for c in who.children if c.rel == R_COORD]
        if ops.has(n, AX_MINE):                     # "her ball": kept as a mark of whose it is
            m = copy_node(n)
            who.rel = "PREPOSITION"
            m.children = [who]
            return m
        who.rel, who.originally, who.token_index = n.rel, n.token, n.token_index
        return who

    return Tree(tree.sentence, go(tree.root), tree.source, tree.diagnostics)
