"""Statements with a trace: what the WRITE loop reads, writes, checks and withdraws.

A statement is one meaning tree plus where it came from. Everything here is decided by tree structure
and by the named USVS operator dimensions (SOMEONE, SOME, KNOWN, IF, NOT ...), never by words, so it holds
for any language whose lexicon fills those dimensions.

The check labels what the loop wrote; it never chooses what to write. It answers one question: do the
cited premises, taken together with one general statement, really give this conclusion?
See dev/design/THOUGHT_LOOP_DESIGN.md sections 3-5.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .reader import FN_PREFIX
from .tree import walk
from .types import KIND_NAME, LAYERS, Node, Tree

LAYER_CURRENT = LAYERS[0]
LAYER_FACT = LAYERS[-1]

STATUS_STATED = "stated"            # read from a source
STATUS_VERIFIED = "verified"        # written by the loop; the check accepts its derivation
STATUS_HYPOTHESIS = "hypothesis"    # written by the loop; the check does not
STATUS_RETRACTED = "retracted"
ASSERTABLE = (STATUS_STATED, STATUS_VERIFIED)
HYPOTHESIS_DISCOUNT = 0.5

AX_SOMEONE, AX_SOMETHING, AX_SOME, AX_ALL = "SOMEONE", "SOMETHING", "SOME", "ALL"
AX_KNOWN, AX_UNKNOWN, AX_IF, AX_AND, AX_NOT = "KNOWN", "UNKNOWN", "IF", "AND", "NOT"

Identity = Tuple[str, ...]


def sense_of(n: Node) -> Optional[str]:
    return n.sense or (n.senses[0] if n.senses else None)


def is_operator(n: Node) -> bool:
    s = sense_of(n)
    return bool(s and s.startswith(FN_PREFIX))


@lru_cache(maxsize=200000)
def _categories(sense: str) -> frozenset:
    out: Set[str] = {sense}
    try:
        from nltk.corpus import wordnet as wn
        todo = [wn.synset(sense)]
        while todo:
            for h in (lambda x: x.hypernyms() + x.instance_hypernyms())(todo.pop()):
                if h.name() not in out:
                    out.add(h.name())
                    todo.append(h)
    except Exception:
        pass
    return frozenset(out)


def is_a(sense: str, category: str) -> bool:
    """Category links from WordNet (the same relations USVS is built from)."""
    return category in _categories(sense)


def is_person(sense: str) -> bool:
    return is_a(sense, "person.n.01")


class Operators:
    """The named operator dimensions of a node, cached. An ambiguous word keeps every reading open (max)."""

    def __init__(self, usvs):
        self.usvs = usvs
        self.axes: List[str] = [a for a in usvs.axes if ":" not in a]
        index = {a: i for i, a in enumerate(usvs.axes)}
        self._cols = np.array([index[a] for a in self.axes], dtype=np.int64)
        self._zero = np.zeros(len(self.axes), dtype=np.float32)
        self._cache: Dict[Tuple[str, ...], np.ndarray] = {}
        self._active: Dict[tuple, frozenset] = {}

    def dims(self, n: Node) -> np.ndarray:
        if n.kind == KIND_NAME or not is_operator(n):
            return self._zero
        # Memory may already have picked one reading; for operator words all of them stay possible here.
        key = tuple(s for s in dict.fromkeys([*n.senses, *([n.sense] if n.sense else [])]) if s.startswith(FN_PREFIX))
        out = self._cache.get(key)
        if out is None:
            rows = [v[self._cols] for v in (self.usvs.sense_dense(s) for s in key) if v is not None]
            out = np.max(np.stack(rows), axis=0).astype(np.float32) if rows else self._zero
            self._cache[key] = out
        return out

    def has(self, n: Node, *axes: str) -> bool:
        key = (n.kind, n.sense, *n.senses)
        on = self._active.get(key)
        if on is None:
            d = self.dims(n)
            on = self._active[key] = frozenset(a for a, x in zip(self.axes, d) if x > 0)
        return not on.isdisjoint(axes)

    # -- the three kinds of open slot (design section 4)
    def is_variable(self, n: Node) -> bool:
        """Fill this in: a person or thing marked as some or all."""
        return self.has(n, AX_SOMEONE, AX_SOMETHING) and self.has(n, AX_SOME, AX_ALL)

    def is_typed_variable(self, n: Node) -> bool:
        """Any one of a category: an ordinary noun whose determiner is marked as some or all."""
        return (n.kind != KIND_NAME and not is_operator(n)
                and any(self.has(c, AX_SOME, AX_ALL) and not self.has(c, AX_SOMEONE, AX_SOMETHING) for c in n.children))

    def is_anaphor(self, n: Node) -> bool:
        """Look this up: refers to someone or something already mentioned."""
        return self.has(n, AX_KNOWN) and self.has(n, AX_SOMEONE, AX_SOMETHING)

    def is_hole(self, n: Node) -> bool:
        """The question wants this."""
        return self.has(n, AX_UNKNOWN)

    def fits(self, slot: Node, value: Node) -> bool:
        """Can ``value`` fill the untyped variable or pronoun ``slot``?"""
        sense = sense_of(value)
        person = value.kind == KIND_NAME or bool(sense and is_person(sense)) or self.has(value, AX_SOMEONE)
        return (person and self.has(slot, AX_SOMEONE)) or (not person and self.has(slot, AX_SOMETHING))


@dataclass
class Statement:
    sid: int
    tree: Tree
    status: str = STATUS_STATED
    confidence: float = 1.0
    source_id: str = ""
    claimant: str = ""
    premises: Tuple[int, ...] = ()
    bindings: Dict[str, str] = field(default_factory=dict)
    layer: str = LAYER_CURRENT
    memory_id: Optional[int] = None     # the Memory record this came from or was saved to
    _seen: dict = field(default_factory=dict, repr=False, compare=False)

    # The tree of a stored statement does not change, so its analysis is done once.
    def parts(self, ops: "Operators"):
        """(conditions, consequence) if this is a general statement, else None."""
        if 0 not in self._seen:
            self._seen[0] = split_conditional(self.tree, ops)
        return self._seen[0]

    def clause(self, ops: "Operators") -> "Clause":
        if 1 not in self._seen:
            self._seen[1] = clause_of(self.tree.root, ops)
        return self._seen[1]

    def key(self, ops: "Operators") -> tuple:
        if 2 not in self._seen:
            self._seen[2] = _clause_key(self.clause(ops), self.sid, ops)
        return self._seen[2]

    def changed(self) -> None:
        """Call after editing ``tree`` in place."""
        self._seen.clear()


@dataclass
class Clause:
    head: Node
    negated: bool
    args: List[Tuple[str, Node]]


@dataclass
class CheckResult:
    ok: bool
    bindings: Dict[str, str] = field(default_factory=dict)


def identity(n: Node, sid: int, ops: Operators) -> Identity:
    """What a node *is*: a named referent, one particular instance, a variable local to its statement, or a concept."""
    if n.kind == KIND_NAME:
        return ("R", n.lemma)
    if n.instance is not None:
        return ("I", n.instance)
    if ops.is_variable(n):
        return ("V", str(sid), str(n.token_index))
    return ("C", sense_of(n) or n.lemma)


def clause_of(root: Node, ops: Operators) -> Clause:
    """Head, polarity and content arguments. Operators that are neither slot nor participant are not arguments."""
    args = [(c.rel, c) for c in root.children
            if not is_operator(c) or ops.has(c, AX_SOMEONE, AX_SOMETHING) or ops.is_hole(c)]
    return Clause(root, any(ops.has(c, AX_NOT) for c in root.children), args)


def split_conditional(tree: Tree, ops: Operators) -> Optional[Tuple[List[Clause], Clause]]:
    """(conditions, consequence) of a general statement, or None if nothing in it is conditional."""
    marks = [c for c in tree.root.children if ops.has(c, AX_IF)]
    if len(marks) != 1:
        return None
    conditions: List[Clause] = []
    for c in marks[0].children:
        for part in (c.children if ops.has(c, AX_AND) else [c]):
            conditions.append(clause_of(part, ops))
    rest = clause_of(tree.root, ops)
    rest.args = [(r, a) for r, a in rest.args if a is not marks[0]]
    return (conditions, rest) if conditions else None


_Bind = Dict[Identity, Tuple[Identity, Node]]


def _slot(n: Node, sid: int, ops: Operators) -> Optional[Identity]:
    if ops.is_variable(n):
        return identity(n, sid, ops)
    if ops.is_typed_variable(n):
        return ("T", str(sid), str(n.token_index))
    return None


def _same_concept(a: Node, b: Node) -> bool:
    return (sense_of(a) or a.lemma) == (sense_of(b) or b.lemma)


def _match(cond: Clause, fact: Clause, gsid: int, fsid: int, bind: _Bind, slots: Dict[Identity, Node],
           ops: Operators) -> Optional[_Bind]:
    """Match one condition to one statement, extending ``bind``; None if they do not fit."""
    if cond.negated != fact.negated or not _same_concept(cond.head, fact.head):
        return None
    bind = dict(bind)
    have = dict(fact.args)
    for rel, want in cond.args:
        got = have.get(rel)
        if got is None:
            return None
        gid = identity(got, fsid, ops)
        slot = _slot(want, gsid, ops)
        if slot is None and ops.is_anaphor(want):
            slot = _resolve(want, slots, ops)
            if slot is None:
                return None
        if slot is None:
            if identity(want, gsid, ops) != gid and not (got.instance is not None and _same_concept(want, got)):
                return None
            continue
        if slot[0] == "T":
            s, t = sense_of(got), sense_of(slots[slot])
            if got.kind == KIND_NAME or not s or not t or not is_a(s, t):
                return None
        elif not ops.fits(slots[slot], got):
            return None
        if slot in bind and bind[slot][0] != gid:
            return None
        bind[slot] = (gid, got)
    return bind


def _resolve(n: Node, slots: Dict[Identity, Node], ops: Operators) -> Optional[Identity]:
    """A pronoun inside a general statement refers to its only compatible slot; if several fit, it is unresolved."""
    fit = [k for k, v in slots.items()
           if k[0] == "V" and ((ops.has(n, AX_SOMEONE) and ops.has(v, AX_SOMEONE))
                               or (ops.has(n, AX_SOMETHING) and ops.has(v, AX_SOMETHING)))]
    return fit[0] if len(fit) == 1 else None


def _slots(conditions: Sequence[Clause], sid: int, ops: Operators) -> Dict[Identity, Node]:
    out: Dict[Identity, Node] = {}
    for c in conditions:
        for _r, a in c.args:
            k = _slot(a, sid, ops)
            if k is not None:
                out[k] = a
    return out


def derivations(general: Statement, facts: Sequence[Statement], ops: Operators):
    """Every way ``facts`` satisfy ``general``: yields (consequence clause as (rel, node) pairs, facts used, bindings).

    Used by the check and by the training-data generator. The model never calls it.
    """
    parts = general.parts(ops)
    if parts is None:
        return
    conditions, then = parts
    slots = _slots(conditions, general.sid, ops)
    ready = [(f, f.clause(ops)) for f in facts if f.parts(ops) is None]

    def go(i: int, bind: _Bind, used: Tuple[int, ...]):
        if i == len(conditions):
            args: List[Tuple[str, Node]] = []
            for rel, a in then.args:
                slot = _slot(a, general.sid, ops)
                slot = slot if slot in bind else (_resolve(a, slots, ops) if ops.is_anaphor(a) else None)
                if slot is not None:
                    args.append((rel, bind[slot][1]))
                elif ops.is_variable(a) or ops.is_anaphor(a):
                    return
                else:
                    args.append((rel, a))
            names = {":".join(k): ":".join(v[0]) for k, v in bind.items()}
            yield Clause(then.head, then.negated, args), used, names
            return
        for f, c in ready:
            if f.sid in used:
                continue
            b = _match(conditions[i], c, general.sid, f.sid, bind, slots, ops)
            if b is not None:
                yield from go(i + 1, b, used + (f.sid,))

    yield from go(0, {}, ())


def content_key(tree: Tree, sid: int, ops: Operators) -> Tuple:
    """Two statements with the same key say the same thing."""
    c = clause_of(tree.root, ops)
    return _clause_key(c, sid, ops)


def _clause_key(c: Clause, sid: int, ops: Operators) -> Tuple:
    return (sense_of(c.head) or c.head.lemma, c.negated, tuple(sorted((r,) + identity(a, sid, ops) for r, a in c.args)))


def check(tree: Tree, premises: Sequence[Statement], ops: Operators) -> CheckResult:
    """Do exactly these premises, with the one general statement among them, give ``tree``?"""
    general = [p for p in premises if p.parts(ops) is not None]
    facts = [p for p in premises if p.parts(ops) is None]
    if len(general) != 1 or not facts or any(p.status not in ASSERTABLE for p in premises):
        return CheckResult(False)
    want = content_key(tree, -1, ops)
    for clause, used, names in derivations(general[0], facts, ops):
        if len(used) == len(facts) and _clause_key(clause, -1, ops) == want:
            return CheckResult(True, names)
    return CheckResult(False)


def answer_nodes(web: "ThoughtWeb", question: Tree) -> List[Tuple[int, int]]:
    """(statement id, token index) of every node that fills the question's open slot in a statement saying what was asked."""
    ops = web.ops
    q = clause_of(question.root, ops)
    out = []
    for s in web.live():
        if s.parts(ops) is not None:
            continue
        c = s.clause(ops)
        if c.negated != q.negated or not _same_concept(c.head, q.head):
            continue
        have = dict(c.args)
        fill = None
        for rel, a in q.args:
            got = have.get(rel)
            if got is None:
                break
            if ops.is_hole(a):
                fill = got
            elif identity(a, -1, ops) != identity(got, s.sid, ops):
                break
        else:
            if fill is not None:
                out.append((s.sid, fill.token_index))
    return out


class ThoughtWeb:
    """The live statements one question is answered from. ``Memory`` stays the store; this is the working view."""

    def __init__(self, ops: Operators):
        self.ops = ops
        self.items: Dict[int, Statement] = {}
        self._next = 1

    def add(self, tree: Tree, **kw) -> Statement:
        st = Statement(self._next, tree, **kw)
        self.items[st.sid] = st
        self._next += 1
        return st

    def live(self) -> List[Statement]:
        return [s for s in self.items.values() if s.status != STATUS_RETRACTED]

    def write(self, tree: Tree, premises: Sequence[int]) -> Statement:
        """Add a statement written by the loop. The check decides its status; confidence never exceeds its weakest premise."""
        prem = [self.items[p] for p in premises if p in self.items and self.items[p].status != STATUS_RETRACTED]
        res = check(tree, prem, self.ops)
        weakest = min((p.confidence for p in prem), default=0.0)
        return self.add(
            tree, premises=tuple(p.sid for p in prem), bindings=res.bindings,
            status=STATUS_VERIFIED if res.ok else STATUS_HYPOTHESIS,
            confidence=weakest if res.ok else weakest * HYPOTHESIS_DISCOUNT)

    def find(self, tree: Tree) -> Optional[Statement]:
        key = content_key(tree, -1, self.ops)
        return next((s for s in self.live() if s.parts(self.ops) is None and s.key(self.ops) == key), None)

    def retract(self, sid: int) -> List[int]:
        """Withdraw a statement and everything that depended on it."""
        gone, todo = [], [sid]
        while todo:
            s = self.items.get(todo.pop())
            if s is None or s.status == STATUS_RETRACTED:
                continue
            s.status = STATUS_RETRACTED
            gone.append(s.sid)
            todo.extend(o.sid for o in self.items.values() if s.sid in o.premises)
        return gone

    def sources(self, sid: int) -> Set[str]:
        """The original sources a statement finally rests on."""
        s = self.items[sid]
        if not s.premises:
            return {s.source_id}
        return set().union(*(self.sources(p) for p in s.premises))

    def support(self, sid: int) -> float:
        """Confidence after independent agreement. Statements that share any original source count once."""
        key = self.items[sid].key(self.ops)
        same = sorted((s for s in self.live() if s.status in ASSERTABLE and s.key(self.ops) == key),
                      key=lambda s: -s.confidence)
        seen: Set[str] = set()
        doubt = 1.0
        for s in same:
            src = self.sources(s.sid)
            if src & seen:
                continue
            seen |= src
            doubt *= 1.0 - s.confidence
        return 1.0 - doubt if same else self.items[sid].confidence

    def trace(self, sid: int) -> List[Statement]:
        """The statement and everything it rests on, conclusions first."""
        out, todo, seen = [], [sid], set()
        while todo:
            k = todo.pop(0)
            if k in seen:
                continue
            seen.add(k)
            out.append(self.items[k])
            todo.extend(self.items[k].premises)
        return out

    # -- bridge to the layered store
    @classmethod
    def from_memory(cls, memory, layers: Optional[Sequence[str]] = None) -> "ThoughtWeb":
        web = cls(Operators(memory.usvs))
        by_id: Dict[int, int] = {}
        for rec in sorted(memory.trees(), key=lambda r: r.nid):
            if (layers is not None and rec.layer not in layers) or rec.parent_nid is not None:
                continue
            t = memory.trust_of(rec.nid)
            if t.status == STATUS_RETRACTED:
                continue
            st = web.add(copy.deepcopy(rec.tree), status=t.status, confidence=t.confidence, source_id=t.source_id or str(rec.nid),
                         claimant=t.claimant, premises=tuple(by_id[p] for p in t.premises if p in by_id),
                         bindings=dict(t.bindings), layer=rec.layer, memory_id=rec.nid)
            by_id[rec.nid] = st.sid
        return web

    def commit(self, memory, verified_only: bool = True) -> List[int]:
        """Save the loop's own thoughts into the working layer, with their trace."""
        out = []
        for s in self.items.values():
            if s.memory_id is not None or not s.premises or s.status not in (
                    (STATUS_VERIFIED,) if verified_only else (STATUS_VERIFIED, STATUS_HYPOTHESIS)):
                continue
            prem = [self.items[p].memory_id for p in s.premises]
            if any(p is None for p in prem):
                continue
            s.memory_id = memory.write(s.tree, prem, status=s.status, confidence=s.confidence, bindings=s.bindings)
            out.append(s.memory_id)
        return out
