"""Generated reasoning problems for the WRITE loop (THOUGHT_LOOP_DESIGN.md section 7, stage A).

Correct meaning trees, no parser. Each problem draws its own random general statements ("if someone paints a
flower, they feel brave"), so what follows from what cannot be learned into the weights: it has to be read from
the statements given. Every label comes from exhaustive derivation, and a problem is kept only if its answer
is unique (or provably absent).
"""
from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.statements import (AX_BE, Operators, Statement, ThoughtWeb, answer_nodes, content_key, derivations, identity,  # noqa: E402
                              sense_of, split_conditional)
from naomi.types import KIND_NAME, REL_ROOT, Node, Tree  # noqa: E402

POOLS = ROOT / "data" / "thought_loop" / "derive_pools.json"
HELD_OUT_PER_CATEGORY = 3
BREAKS = ("missing_fact", "negated_fact", "wrong_category", "other_person", "missing_rule")
NO_RULES = "no_rules"
BE = "be"                           # the state verb that is a function word: "is hungry"


def value_of(n: Node) -> str:
    """What an answer says: a sense, or a name."""
    return n.lemma if n.kind == KIND_NAME else sense_of(n)


@dataclass
class Event:
    """A verb with one filler: a concrete thing, any member of a category, or a state."""
    verb: str
    filler: str
    kind: str                       # "thing" | "category" | "state"
    denied: bool = False            # "does not ..."
    place: Optional[str] = None     # "... in a barn"; a condition with a place is met only there

    @property
    def rel(self) -> str:
        return "COMPLEMENT" if self.kind == "state" else "OBJECT"


@dataclass
class Problem:
    web: ThoughtWeb
    question: Tree
    who: str
    depth: int                      # number of statements that must be written before the answer exists
    answer: Optional[str]           # sense id, or None when nothing follows
    needed: Set[tuple] = field(default_factory=set)     # content keys on the path to the answer
    kind: str = "answerable"


class Generator:
    def __init__(self, usvs, seed: int = 0, concepts: str = "train", variables: str = "train", pools: Path = POOLS, typed: float = 0.0):
        """Conditions that are denied ("does not", "unless") or tied to a place appear in typed-looking problems only.

        ``typed``: share of problems made to look like sentences someone typed: "a" before things, adjectives and places in
        the statements, "is"/"was" as a verb, who-questions, and many general statements over the same few verbs."""
        self.typed, self.now_typed = typed, False
        self.p = json.loads(Path(pools).read_text(encoding="utf-8"))
        self.ops = Operators(usvs)
        self.rng = random.Random(seed)
        self.concepts = concepts
        self.vars = self.p["variables"][variables]
        k = HELD_OUT_PER_CATEGORY
        self.members = {c: (m[-k:] if concepts == "test" else m[:-k]) for c, m in self.p["categories"].items()}
        self.category = {m: c for c, ms in self.p["categories"].items() for m in ms}

    # -- trees
    def _word(self, rel, w, pos, idx, kids=()):
        s = self.p["words"].get(w) or self.vars[w]
        return Node(rel, w, next(idx), w, pos, senses=[s] if isinstance(s, str) else list(s), children=list(kids))

    @staticmethod
    def _concept(rel, sense, pos, idx, kids=()):
        lemma = sense.split(".")[0]
        return Node(rel, lemma, next(idx), lemma, pos, senses=[sense], children=list(kids))

    def _verb(self, rel, verb, idx, kids, past=False):
        if verb != BE:
            return self._concept(rel, verb, "VERB", idx, kids)
        w = "was" if past else "is"
        return Node(rel, w, next(idx), w, "AUX", senses=[f"fn.en.{w}.1"], children=list(kids))

    def _filler(self, e: Event, idx, told: bool = False):
        """``told``: in a plain statement, which may say more than any condition asks for."""
        if e.kind == "state":
            return self._concept(e.rel, e.filler, "ADJ", idx)
        kids = [self._word("DESCRIPTION", "a", "DET", idx)] if e.kind == "category" or (self.now_typed and self.rng.random() < 0.6) else []
        if told and self.now_typed and self.rng.random() < 0.15:
            kids.append(self._concept("DESCRIPTION", self.rng.choice(self.p["states"][self.concepts]), "ADJ", idx))
        return self._concept(e.rel, e.filler, "NOUN", idx, kids)

    def _place(self, place: str, idx) -> Node:
        inside = self._concept("PREPOSITION", place, "NOUN", idx)
        return Node("MODIFICATION", "in", next(idx), "in", "ADP", senses=["fn.en.in.1"], children=[inside])

    def fact(self, who: str, e: Event, negated: bool = False) -> Tree:
        negated = negated != e.denied
        idx = iter(range(99))
        kids = [Node("SUBJECT", who, next(idx), who, "PROPN", kind=KIND_NAME)]
        if negated:
            kids.append(self._word("MODIFICATION", "not", "PART", idx))
        kids.append(self._filler(e, idx, told=True))
        if e.place:
            kids.append(self._place(e.place, idx))
        elif self.now_typed and not negated and self.rng.random() < 0.15:
            kids.append(self._place(self.rng.choice(self.members["building.n.01"]), idx))
        return Tree("", self._verb(REL_ROOT, e.verb, idx, kids, past=self.rng.random() < 0.5))

    def rule(self, conditions: Sequence[Event], then: Event) -> Tree:
        idx = iter(range(99))
        var = self.rng.choice(sorted(self.vars))
        rel = "COORDINATION" if len(conditions) > 1 else "MODIFICATION"
        parts = []
        for i, c in enumerate(conditions):
            subj = self._word("SUBJECT", var if i == 0 else "they", "PRON", idx)
            kids = [subj]
            unless = c.denied and len(conditions) == 1 and self.rng.random() < 0.5
            if c.denied and not unless:
                kids.append(self._word("MODIFICATION", "not", "PART", idx))
            kids.append(self._filler(c, idx))
            if c.place:
                kids.append(self._place(c.place, idx))
            parts.append(self._verb(rel, c.verb, idx, kids))
        if len(parts) > 1:
            parts = [self._word("MODIFICATION", "and", "CCONJ", idx, parts)]
        if conditions[0].denied and unless:
            mark = Node("SUBORDINATION", "unless", next(idx), "unless", "SCONJ", senses=["fn.en.unless.1"], children=parts)
        else:
            mark = self._word("SUBORDINATION", "if", "SCONJ", idx, parts)
        return Tree("", self._verb(REL_ROOT, then.verb, idx,
                                      [mark, self._word("SUBJECT", "they", "PRON", idx), self._filler(then, idx)]))

    def ask(self, who: Optional[str], e: Event) -> Tree:
        """"What did ``who`` ...?", or "Who ...?" if ``who`` is None."""
        idx = iter(range(99))
        if who is None:
            hole = Node("SUBJECT", "who", next(idx), "who", "PRON", senses=["fn.en.who.1"])
            return Tree("", self._verb(REL_ROOT, e.verb, idx, [hole, self._filler(e, idx)]))
        subj = Node("SUBJECT", who, next(idx), who, "PROPN", kind=KIND_NAME)
        hole = self._word(e.rel, "how" if e.kind == "state" else "what", "ADV" if e.kind == "state" else "PRON", idx)
        return Tree("", self._verb(REL_ROOT, e.verb, idx, [subj, hole]))

    # -- content
    def _event(self, avoid: Set[str]) -> Event:
        """A concrete event whose verb is new to this problem, so chains cannot cross by accident."""
        r = self.rng
        if r.random() < 0.3:
            free = [v for v in self.p["state_verbs"][self.concepts] + [BE] * self.now_typed if v not in avoid]
            if free:
                e = Event(r.choice(free), r.choice(self.p["states"][self.concepts]), "state")
                avoid.add(e.verb)
                return e
        verbs = self.p["event_verbs"]["train"] + (self.p["event_verbs"]["test"] if self.concepts == "test" else [])
        e = Event(r.choice([v for v in verbs if v not in avoid]), r.choice(self.members[r.choice(sorted(self.members))]), "thing")
        avoid.add(e.verb)
        return e

    def _condition(self, e: Event) -> Event:
        """The condition an event satisfies: its category, or the exact thing or state."""
        if e.kind == "thing" and not e.denied and self.rng.random() < 0.7:
            return replace(e, filler=self.category[e.filler], kind="category")
        return e

    def _other(self, e: Event, same_category: bool) -> Event:
        """Same verb, different filler."""
        r = self.rng
        if e.kind == "state":
            return Event(e.verb, r.choice([s for s in self.p["states"][self.concepts] if s != e.filler]), "state")
        c = self.category.get(e.filler, e.filler)
        pool = [m for k, ms in self.members.items() if (k == c) == same_category for m in ms if m != e.filler]
        return Event(e.verb, r.choice(pool), "thing")

    # -- problems
    def problem(self, depth: int, kind: str = "answerable", distractors: Optional[int] = None) -> Problem:
        for _ in range(200):
            p = self._try(depth, kind, self.rng.randint(2, 5) if distractors is None else distractors)
            if p is not None:
                return p
        raise RuntimeError(f"No valid problem for depth={depth} kind={kind}")

    def _try(self, depth: int, kind: str, distractors: int) -> Optional[Problem]:
        r = self.rng
        self.now_typed = r.random() < self.typed
        who, *others = r.sample(self.p["names"], 4)
        used: Set[str] = set()
        chain = [self._event(used) for _ in range(depth + 1)]
        special = r.random() if self.now_typed and depth else 1.0
        if special < 0.15:              # only what is stated can be denied or placed: thoughts say neither
            chain[0] = replace(chain[0], denied=True)
        elif special < 0.35:
            chain[0] = replace(chain[0], place=r.choice(self.members["building.n.01"]))
        facts: List[Tuple[str, Event, bool]] = [(who, chain[0], False)]
        rules: List[Tuple[List[Event], Event]] = []
        for a, b in zip(chain[:-1], chain[1:]):
            conds = [self._condition(a)]
            if r.random() < 0.25 and len(used) < 14:
                extra = self._event(used)
                facts.append((who, extra, False))
                conds.append(self._condition(extra))
                r.shuffle(conds)
            rules.append((conds, b))
        target = chain[-1]
        n_base = len(facts)             # the facts the chain rests on, all about ``who``

        # Rival chains run beside the right one: same verbs, same length, other fillers, started by other people. The
        # question fits the end of every chain and each last link looks alike, so only following the chain from the
        # person's own fact shows which end is theirs. (An earlier version had one rival, one or two links long; a model
        # could then answer from the last link or two, at any depth.)
        if depth > 0:
            for rival in others[:r.choice((1, 2))]:
                lane = [self._other(e, same_category=False) for e in chain]
                facts.append((rival, lane[0], False))
                rules += [([self._condition(x)], y) for x, y in zip(lane[:-1], lane[1:])]
        for _ in range(distractors):
            roll = r.random()
            if roll < 0.4 and len(used) < 14:
                a = self._event(used)
                rules.append(([self._condition(a)], self._event(used)))
                if r.random() < 0.6:
                    facts.append((r.choice([who] + others), a, r.random() < 0.3))
            elif roll < 0.7:
                facts.append((r.choice(others), r.choice(chain[:-1] or chain), r.random() < 0.3))
            elif len(used) < 15:
                facts.append((r.choice([who] + others), self._event(used), r.random() < 0.3))

        if kind != "answerable":
            i = r.randrange(n_base)
            if kind == "missing_fact":
                facts.pop(i)
            elif kind == "negated_fact":
                facts[i] = (who, facts[i][1], True)         # the opposite of what the condition asks
            elif kind == "wrong_category":
                e = facts[i][1]
                elsewhere = [m for m in self.members["building.n.01"] if m != e.place]
                facts[i] = (who, replace(e, place=r.choice(elsewhere)) if e.place else self._other(e, same_category=False), False)
            elif kind == "other_person":
                facts[i] = (others[1], facts[i][1], False)
            elif kind == "missing_rule":
                if not depth:
                    return None
                rules.pop(r.randrange(depth))
            elif kind == NO_RULES:
                rules.clear()

        crowd = r.randint(3, 22) if self.now_typed and kind == "answerable" and depth and r.random() < 0.5 else 0
        verbs = self.p["event_verbs"]["train"] + self.p["state_verbs"]["train"] + [BE]
        extra = [([self._any(verbs) for _ in range(1 + (r.random() < 0.2))], self._any([target.verb] if r.random() < 0.3 else verbs)) for _ in range(crowd)]
        rules += [([self._condition(c) for c in cs], t) for cs, t in extra if t != target]

        web = ThoughtWeb(self.ops)
        trees = [self.fact(*f) for f in facts] + [self.rule(*x) for x in rules]
        r.shuffle(trees)
        seen = set()
        for t in trees:
            if split_conditional(t, self.ops) is None:
                k = content_key(t, -1, self.ops)
                if k in seen:
                    continue
                seen.add(k)
            web.add(t, source_id=f"s{len(web.items)}", confidence=round(r.uniform(0.6, 1.0), 2))
        ask_who = self.now_typed and (kind == NO_RULES or kind == "answerable") and r.random() < 0.3
        p = self._label(web, who, target, depth, kind, ask_who, bool(crowd))
        if p is not None and r.random() < 0.8:
            self._others_think(p)
        return p

    def _others_think(self, p: Problem, most: int = 3) -> None:
        """Leave some correct thoughts about other people in the web. They do not bear on the question."""
        ops = self.ops
        for _ in range(most):
            facts = [s for s in p.web.live() if s.parts(ops) is None]
            have = {s.key(ops) for s in facts}
            new = [(t, (g.sid,) + used) for g in p.web.live() for clause, used, _n in derivations(g, facts, ops)
                   for t in [to_tree(clause)] if content_key(t, -1, ops) not in have
                   and dict(clause.args)["SUBJECT"].lemma != p.who]
            if not new:
                return
            p.web.write(*self.rng.choice(new))

    def _any(self, verbs: Sequence[str]) -> Event:
        """Any event at all, over verbs that are already in use."""
        v = self.rng.choice(verbs)
        if v == BE or v in self.p["state_verbs"]["train"]:
            return Event(v, self.rng.choice(self.p["states"][self.concepts]), "state")
        return Event(v, self.rng.choice(self.members[self.rng.choice(sorted(self.members))]), "thing")

    def _label(self, web: ThoughtWeb, who: str, target: Event, depth: int, kind: str, ask_who: bool = False,
               crowded: bool = False) -> Optional[Problem]:
        ops = self.ops
        verb = AX_BE if target.verb == BE else target.verb

        def fits(key) -> bool:
            head, negated, args, _modal = key
            d = {a[0]: a[1:] for a in args}
            if head != verb or negated or target.rel not in d or "SUBJECT" not in d:
                return False
            return d[target.rel][-1] == target.filler if ask_who else d["SUBJECT"] == ("R", who)

        def says(key) -> str:
            return next(a[-1] for a in key[2] if a[0] == ("SUBJECT" if ask_who else target.rel))

        want = who if ask_who else target.filler
        for _ in range(12):
            via: Dict[tuple, int] = {}
            parents = closure(web, via=via)
            answers = {k: says(k) for k in parents if fits(k)}
            odd = [k for k, v in answers.items() if v != want]
            if not (crowded and odd):
                break
            # A general statement of the crowd leads to another true answer: take out the last one on that way.
            if parents[odd[0]] is None:
                return None
            web.retract(via[odd[0]])
        else:
            return None
        q = self.ask(None if ask_who else who, target)
        if kind == "answerable":
            if set(answers.values()) != {want}:
                return None
            goal = next(iter(answers))
            needed, todo = set(), [goal]
            while todo:
                k = todo.pop()
                if k not in needed and parents[k] is not None:
                    needed.add(k)
                    todo.extend(parents[k])
            if len(needed) != depth and not (crowded and 0 < len(needed) <= depth):
                return None
            return Problem(web, q, who, depth, want, needed)
        return None if answers else Problem(web, q, who, depth, None, set(), kind)


def closure(web: ThoughtWeb, limit: int = 200, via: Optional[Dict[tuple, int]] = None) -> Dict[tuple, Optional[Tuple[tuple, ...]]]:
    """Everything that follows: content key -> keys of the facts it was first derived from (None if given).
    ``via`` is filled with the general statement each one came from."""
    ops = web.ops
    given = [s for s in web.live() if s.parts(ops) is None]
    general = [s for s in web.live() if s.parts(ops) is not None]
    out: Dict[tuple, Optional[Tuple[tuple, ...]]] = {s.key(ops): None for s in given}
    facts = list(given)
    sid = -10
    grew = True
    while grew and len(out) < limit:
        grew = False
        for g in general:
            for clause, used, _names in list(derivations(g, facts, ops)):
                t = to_tree(clause)
                key = content_key(t, -1, ops)
                if key in out:
                    continue
                by_id = {f.sid: f for f in facts}
                out[key] = tuple(by_id[u].key(ops) for u in used)
                if via is not None:
                    via[key] = g.sid
                sid -= 1
                facts.append(Statement(sid, t))
                grew = True
    return out


def to_tree(clause) -> Tree:
    """A written statement: head plus arguments, without the determiners of where they were copied from."""
    kids = []
    for i, (rel, a) in enumerate(clause.args):
        kids.append(Node(rel, a.token, i + 1, a.lemma, a.pos, a.kind, list(a.senses), a.sense, instance=a.instance))
    h = clause.head
    return Tree("", Node(REL_ROOT, h.token, 0, h.lemma, h.pos, h.kind, list(h.senses), h.sense, children=kids))


@dataclass
class Move:
    """The right next move in a state: WRITE (tree + premises, general statement first), ANSWER (node ids) or ABSTAIN."""
    kind: str
    tree: Optional[Tree] = None
    premises: Tuple[int, ...] = ()


def next_moves(p: Problem) -> List[Move]:
    """All acceptable next moves. On the way to an answer only useful statements count; if there is no answer,
    anything new about the person asked about, then ABSTAIN once nothing new follows."""
    web, ops = p.web, p.web.ops
    if answer_nodes(p.web, p.question):
        return [Move("ANSWER")]
    live = web.live()
    facts = [s for s in live if s.parts(ops) is None]
    have = {s.key(ops) for s in facts}
    out = []
    for g in live:
        for clause, used, _n in derivations(g, facts, ops):
            t = to_tree(clause)
            key = content_key(t, -1, ops)
            about = any(rel == "SUBJECT" and identity(a, -1, ops) == ("R", p.who) for rel, a in clause.args)
            if key not in have and (key in p.needed if p.answer else about):
                out.append(Move("WRITE", t, (g.sid,) + tuple(sorted(used))))
    return out or [Move("ABSTAIN")]
