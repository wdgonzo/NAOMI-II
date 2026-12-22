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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.statements import (Operators, Statement, ThoughtWeb, answer_nodes, content_key, derivations, identity,  # noqa: E402
                              split_conditional)
from naomi.types import KIND_NAME, REL_ROOT, Node, Tree  # noqa: E402

POOLS = ROOT / "data" / "thought_loop" / "derive_pools.json"
HELD_OUT_PER_CATEGORY = 3
BREAKS = ("missing_fact", "negated_fact", "wrong_category", "other_person", "missing_rule")
NO_RULES = "no_rules"


@dataclass
class Event:
    """A verb with one filler: a concrete thing, any member of a category, or a state."""
    verb: str
    filler: str
    kind: str                       # "thing" | "category" | "state"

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
    def __init__(self, usvs, seed: int = 0, concepts: str = "train", variables: str = "train", pools: Path = POOLS):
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

    def _filler(self, e: Event, idx):
        if e.kind == "state":
            return self._concept(e.rel, e.filler, "ADJ", idx)
        kids = [self._word("DESCRIPTION", "a", "DET", idx)] if e.kind == "category" else []
        return self._concept(e.rel, e.filler, "NOUN", idx, kids)

    def fact(self, who: str, e: Event, negated: bool = False) -> Tree:
        idx = iter(range(99))
        kids = [Node("SUBJECT", who, next(idx), who, "PROPN", kind=KIND_NAME)]
        if negated:
            kids.append(self._word("MODIFICATION", "not", "PART", idx))
        kids.append(self._filler(e, idx))
        return Tree("", self._concept(REL_ROOT, e.verb, "VERB", idx, kids))

    def rule(self, conditions: Sequence[Event], then: Event) -> Tree:
        idx = iter(range(99))
        var = self.rng.choice(sorted(self.vars))
        rel = "COORDINATION" if len(conditions) > 1 else "MODIFICATION"
        parts = []
        for i, c in enumerate(conditions):
            subj = self._word("SUBJECT", var if i == 0 else "they", "PRON", idx)
            parts.append(self._concept(rel, c.verb, "VERB", idx, [subj, self._filler(c, idx)]))
        if len(parts) > 1:
            parts = [self._word("MODIFICATION", "and", "CCONJ", idx, parts)]
        mark = self._word("SUBORDINATION", "if", "SCONJ", idx, parts)
        return Tree("", self._concept(REL_ROOT, then.verb, "VERB", idx,
                                      [mark, self._word("SUBJECT", "they", "PRON", idx), self._filler(then, idx)]))

    def ask(self, who: str, e: Event) -> Tree:
        idx = iter(range(99))
        subj = Node("SUBJECT", who, next(idx), who, "PROPN", kind=KIND_NAME)
        hole = self._word(e.rel, "how" if e.kind == "state" else "what", "ADV" if e.kind == "state" else "PRON", idx)
        return Tree("", self._concept(REL_ROOT, e.verb, "VERB", idx, [subj, hole]))

    # -- content
    def _event(self, avoid: Set[str]) -> Event:
        """A concrete event whose verb is new to this problem, so chains cannot cross by accident."""
        r = self.rng
        if r.random() < 0.3:
            free = [v for v in self.p["state_verbs"][self.concepts] if v not in avoid]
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
        return Event(e.verb, self.category[e.filler], "category") if e.kind == "thing" and self.rng.random() < 0.7 else e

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
        who, *others = r.sample(self.p["names"], 4)
        used: Set[str] = set()
        chain = [self._event(used) for _ in range(depth + 1)]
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

        # A rival rule gives the same kind of outcome with a different answer, on a condition the person misses,
        # so matching the question to a rule's outcome is not enough.
        if depth > 0:
            trigger = chain[-2]
            miss = self._other(trigger, same_category=False)
            rules.append(([self._condition(miss)], self._other(target, r.random() < 0.5)))
            rival = r.choice(others)
            if r.random() < 0.6 and len(used) < 14:
                # Someone else reaches the rival condition by a derivation of their own (see _others_think), so
                # "use what was just derived" does not single out the right person.
                x = self._event(used)
                rules.append(([self._condition(x)], miss))
                facts.append((rival, x, False))
            else:
                facts.append((rival, miss, False))
            facts.append((others[0], self._other(chain[0], r.random() < 0.5), False))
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
                facts[i] = (who, facts[i][1], True)
            elif kind == "wrong_category":
                facts[i] = (who, self._other(facts[i][1], same_category=False), False)
            elif kind == "other_person":
                facts[i] = (others[1], facts[i][1], False)
            elif kind == "missing_rule":
                if not depth:
                    return None
                rules.pop(r.randrange(depth))
            elif kind == NO_RULES:
                rules.clear()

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
        p = self._label(web, who, target, depth, kind)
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

    def _label(self, web: ThoughtWeb, who: str, target: Event, depth: int, kind: str) -> Optional[Problem]:
        ops = self.ops
        parents = closure(web)
        answers = {}
        for key in parents:
            head, negated, args = key
            d = {a[0]: a[1:] for a in args}
            if head == target.verb and not negated and d.get("SUBJECT") == ("R", who) and target.rel in d:
                answers[key] = d[target.rel][-1]
        q = self.ask(who, target)
        if kind == "answerable":
            if set(answers.values()) != {target.filler}:
                return None
            (goal,) = answers
            needed, todo = set(), [goal]
            while todo:
                k = todo.pop()
                if k not in needed and parents[k] is not None:
                    needed.add(k)
                    todo.extend(parents[k])
            if len(needed) != depth:
                return None
            return Problem(web, q, who, depth, target.filler, needed)
        return None if answers else Problem(web, q, who, depth, None, set(), kind)


def closure(web: ThoughtWeb, limit: int = 200) -> Dict[tuple, Optional[Tuple[tuple, ...]]]:
    """Everything that follows: content key -> keys of the facts it was first derived from (None if given)."""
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
