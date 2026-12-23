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
from functools import cached_property
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .reader import FN_PREFIX
from .tree import copy_tree, walk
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
AX_WHEN, AX_BE, AX_MINE, AX_NEAR, AX_BECAUSE = "WHEN", "BE_SOMEONE_SOMETHING", "MINE", "NEAR", "BECAUSE"
MODAL = ("CAN", "MAYBE", "IF")      # on a verb's own helper: said to be possible, not said to be so
# A helper word with none of these says when something is, or that a thing is already known. The loop has not been trained
# on such words, so its view leaves them out; memory keeps the sentence as it was read.
CARRIES = (AX_SOMEONE, AX_SOMETHING, AX_SOME, AX_ALL, AX_UNKNOWN, AX_IF, AX_AND, AX_NOT, AX_MINE, "CAN", "MAYBE", "I", "YOU", "PEOPLE")
TAKES_PART = (AX_SOMEONE, AX_SOMETHING, "I", "YOU", "PEOPLE")       # a word marked so is somebody or something in the event

R_SUBJECT, R_OBJECT, R_INDIRECT, R_COORD = "SUBJECT", "OBJECT", "INDIRECT_OBJECT", "COORDINATION"
R_COMPLEMENT = "COMPLEMENT"
MARK_PAST_PARTICIPLE = "PAST_PARTICIPLE"
R_SUBORDINATE, MARK_LINKER = "SUBORDINATION", "FRONT_LINKER"
PRONOUN, VERBAL = "PRON", ("VERB", "AUX")
PERSON = "person.n.01"

Identity = Tuple[str, ...]


def sense_of(n: Node) -> Optional[str]:
    return n.sense or (n.senses[0] if n.senses else None)


def is_operator(n: Node) -> bool:
    s = sense_of(n)
    return bool(s and s.startswith(FN_PREFIX))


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
    def is_a(self, sense: Optional[str], category: Optional[str]) -> bool:
        """Read off USVS: does ``sense`` lie on the axis of ``category``?"""
        return bool(sense and category) and self.usvs.is_a(sense, category)

    @cached_property
    def having(self) -> Optional[str]:
        """The function-word meaning that is possession and nothing else."""
        ids = sorted(s for s in self.usvs.sense_ids if s.startswith(FN_PREFIX))
        return next((s for s in ids if set(self.usvs.sense_signature(s)) == {AX_MINE}), None)

    def is_variable(self, n: Node) -> bool:
        """Fill this in: a person or thing marked as some or all."""
        return self.has(n, AX_SOMEONE, AX_SOMETHING) and self.has(n, AX_SOME, AX_ALL)

    def is_typed_variable(self, n: Node) -> bool:
        """Any one of a category: an ordinary noun whose determiner is marked as some or all."""
        return (n.kind != KIND_NAME and not is_operator(n)
                and any(self.has(c, AX_SOME, AX_ALL) and not self.has(c, AX_SOMEONE, AX_SOMETHING) for c in n.children))

    def is_anaphor(self, n: Node) -> bool:
        """Look this up: someone or something already mentioned, or whoever is speaking or spoken to."""
        return self.has(n, AX_KNOWN) and self.has(n, AX_SOMEONE, AX_SOMETHING, "PEOPLE") or self.has(n, "I", "YOU") and not self.has(n, AX_MINE)

    def is_hole(self, n: Node) -> bool:
        """The question wants this."""
        return self.has(n, AX_UNKNOWN)

    def is_typed_hole(self, n: Node) -> bool:
        """The question wants one of this kind: "which ring"."""
        return not is_operator(n) and any(self.is_hole(c) and not self.has(c, AX_MINE) for c in n.children)

    def is_plain_helper(self, n: Node) -> bool:
        return is_operator(n) and not n.children and (self.has(n, AX_BE) or not self.has(n, *CARRIES))

    def fits(self, slot: Node, value: Node) -> bool:
        """Can ``value`` fill the untyped variable or pronoun ``slot``?"""
        sense = sense_of(value)
        person = value.kind == KIND_NAME or self.is_a(sense, PERSON) or self.has(value, AX_SOMEONE)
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
    refers: dict = field(default_factory=dict)      # token -> the mention its pronoun was taken for (naomi.referents)
    origins: frozenset = frozenset()    # original sources, if this rests on records that are not in the web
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
    modal: frozenset = frozenset()      # which of MODAL its helpers carry: "can swim" is not "swims"
    extra: Tuple[Tuple[str, frozenset], ...] = ()   # what else is said, as (relation, what it mentions): "in the garden"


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


def mentions(n: Node, ops: Operators, own: bool = False) -> frozenset:
    """What the words below ``n`` (and ``n`` itself with ``own``) say, leaving out helpers and plain determiners."""
    out = set()
    for c, _d, p in walk(n):
        if p is None and not own:
            continue
        if ops.has(c, AX_MINE) and c.kind != KIND_NAME:
            out.add((AX_MINE,))
        elif not is_operator(c) or c.children or ops.has(c, AX_NOT, "CAN", "MAYBE") or ops.is_variable(c) or ops.is_hole(c):
            out.add(identity(c, -1, ops))
    return frozenset(out)


def clause_of(root: Node, ops: Operators) -> Clause:
    """Head, polarity and content arguments. Operators that are neither slot nor participant are not arguments; if they hold
    content ("in the garden", "a fish or a cake") that content is kept in ``extra``, so nothing said is lost unnoticed."""
    args, extra, negated, modal = [], [], False, set()
    for c in root.children:
        if not is_operator(c) or ops.has(c, *TAKES_PART) or ops.is_hole(c):
            args.append((c.rel, c))
            negated = negated or any(not k.children and ops.has(k, AX_NOT) for k in c.children)     # "no dog"
        elif c.children:
            extra.append((c.rel, mentions(c, ops, own=True)))
        else:
            modal.update(a for a in MODAL if ops.has(c, a))
        negated = negated or ops.has(c, AX_NOT)
    return Clause(root, negated, args, frozenset(modal), tuple(extra))


def _is_general_when(mark: Node, ops: Operators) -> bool:
    """"When someone eats a fish, ...": an open slot and no past form, so not about one occasion."""
    return ops.has(mark, AX_WHEN) and any(
        MARK_PAST_PARTICIPLE not in c.subtypes and any(ops.is_variable(k) for k in c.children) for c in mark.children)


UNUSABLE = Clause(Node("", "", None, "", ""), False, [], frozenset({"unusable"}))      # a condition nothing meets


def split_conditional(tree: Tree, ops: Operators) -> Optional[Tuple[List[Clause], Clause]]:
    """(conditions, consequence) of a general statement, or None if nothing in it is conditional.

    A conditional this module cannot express gets a condition that nothing meets: it must never pass for a plain fact."""
    marks = [c for c in tree.root.children if c.children and (ops.has(c, AX_IF) or _is_general_when(c, ops))]
    if not marks:
        return None
    rest = clause_of(Node(tree.root.rel, tree.root.token, tree.root.token_index, tree.root.lemma, tree.root.pos, tree.root.kind,
                          tree.root.senses, tree.root.sense, tree.root.label, tree.root.subtypes,
                          [c for c in tree.root.children if c is not marks[0]], instance=tree.root.instance), ops)
    parts = [p for c in marks[0].children if not (is_operator(c) and not c.children) for p in split_and(c, ops)]
    conditions = [clause_of(p, ops) for p in parts]
    if len(marks) != 1 or not conditions:
        return [UNUSABLE], rest
    if ops.has(marks[0], AX_NOT):       # "unless": the condition is what does not happen
        if len(conditions) != 1:
            return [UNUSABLE], rest
        conditions[0].negated = not conditions[0].negated
    return conditions, rest


def _with(n: Node, children: List[Node], rel: Optional[str] = None) -> Node:
    m = copy.copy(n)
    m.children, m.rel = children, n.rel if rel is None else rel
    return m


def split_and(n: Node, ops: Operators, whole: bool = True) -> List[Node]:
    """The separate things said when a clause is joined by a word marked AND, in itself or in what takes part in it:
    "John ate and slept", "John and Mary slept". A denied clause is left whole: "not A and B" does not deny each."""
    joined = [c for c in n.children if c.rel == R_COORD]
    if ops.has(n, AX_AND) and is_operator(n) and len(joined) > 1:
        shared = [c for c in n.children if c.rel != R_COORD and not (is_operator(c) and not c.children and not ops.has(c, *CARRIES))]
        out = []
        for c in joined:
            have = {k.rel for k in c.children}
            m = _with(c, [k for k in shared if k.rel not in have] + c.children, n.rel)
            out.extend(split_and(m, ops))
        return out
    if clause_of(n, ops).negated:
        return [n]
    for i, c in enumerate(n.children):
        parts = [k for k in c.children if k.rel == R_COORD]
        if is_operator(c) and ops.has(c, AX_AND) and not ops.has(c, AX_IF) and len(parts) > 1 and c.rel != R_COORD:
            return [x for k in parts for x in split_and(_with(n, n.children[:i] + [_with(k, k.children, c.rel)] + n.children[i + 1:]), ops)]
    return [n]


def view(tree: Tree, ops: Operators) -> Tree:
    """The tree as the loop reads it: helpers that carry nothing it knows are left out, and a passive says who did what to
    whom in the same places as its active form. Token numbers stay, so everything points back at the sentence."""
    def go(n: Node) -> Node:
        kids = [go(c) for c in n.children]
        be = [c for c in kids if is_operator(c) and not c.children and ops.has(c, AX_BE) and not ops.has(c, AX_MINE)]
        if be and MARK_PAST_PARTICIPLE in n.subtypes and not is_operator(n):
            rels = {c.rel for c in kids}
            for k, c in enumerate(kids):
                if c.rel == R_SUBJECT:
                    kids[k] = _with(c, c.children, R_INDIRECT if R_OBJECT in rels else R_OBJECT)
                elif is_operator(c) and len(c.children) == 1 and ops.has(c, AX_NEAR) and ops.has(c, AX_BECAUSE):
                    kids[k] = _with(c.children[0], c.children[0].children, R_SUBJECT)
        out = _with(n, [c for c in kids if not ops.is_plain_helper(c)])
        if ops.having and n.pos in VERBAL and is_operator(n) and ops.has(n, AX_MINE) and not ops.has(n, AX_BE):       # "had" and "has" are the point of "have"
            out.senses, out.sense = [ops.having], ops.having
        return out

    return Tree(tree.sentence, go(tree.root), tree.source, tree.diagnostics)


def assertions(tree: Tree, ops: Operators) -> List[Tree]:
    """Everything a stored sentence states, one statement each, as the loop reads it."""
    v = view(tree, ops)
    return [Tree(v.sentence, r, v.source, v.diagnostics) for r in split_and(v.root, ops) + said_of_it(v, ops)]


def said_of_it(tree: Tree, ops: Operators) -> List[Node]:
    """What a sentence says beside its main point, in a clause about somebody it mentions: "there was a fisherman who lived in
    a hut" also says that a fisherman lived in a hut. Only where the sentence itself is stated of a particular one: not under
    "if" or "not", not of everybody, somebody or nobody ("someone who sleeps", "no man who")."""
    if split_conditional(tree, ops) is not None or clause_of(tree.root, ops).negated:
        return []
    out = []

    def go(n: Node, head: Optional[Node]) -> None:
        if n.rel == R_SUBORDINATE and head is not None and n.pos in VERBAL and head.pos not in VERBAL and not (
                ops.is_variable(head) or ops.is_anaphor(head) or any(ops.has(c, AX_NOT, AX_UNKNOWN, AX_ALL) for c in head.children)):
            for i, c in enumerate(n.children):
                if c.pos == PRONOUN and MARK_LINKER in c.subtypes and not c.children and c.rel in (R_SUBJECT, R_OBJECT):
                    whom = _with(head, [k for k in head.children if k is not n], c.rel)
                    out.extend(split_and(_with(n, n.children[:i] + [whom] + n.children[i + 1:], tree.root.rel), ops))
                    break
        for c in n.children:
            go(c, n)
    go(tree.root, None)
    return out


def gist(tree: Tree, ops: Operators) -> frozenset:
    """Who did what to whom, and whether it is denied, as token positions. Two readings of a sentence with the same gist differ
    only in where they hang something beside it."""
    out = []
    for t in assertions(tree, ops):
        parts = split_conditional(t, ops)
        for k, c in enumerate([clause_of(t.root, ops)] if parts is None else [*parts[0], parts[1]]):
            out.append((parts is not None and k < len(parts[0]), c.head.token_index, c.negated,
                        frozenset((r, n.token_index) for r, n in c.args if r in (R_SUBJECT, R_OBJECT, R_INDIRECT, R_COMPLEMENT))))
    return frozenset(out)


_Bind = Dict[Identity, Tuple[Identity, Node]]


def _slot(n: Node, sid: int, ops: Operators) -> Optional[Identity]:
    if ops.is_variable(n):
        return identity(n, sid, ops)
    if ops.is_typed_variable(n):
        return ("T", str(sid), str(n.token_index))
    return None


def concept_key(n: Node, ops: Operators) -> str:
    """What a head or concept is, without its tense: "is", "was" and "'s" are one, and so are "have" and "had"."""
    if is_operator(n) and ops.has(n, AX_BE):
        return AX_BE
    if is_operator(n) and ops.has(n, AX_MINE) and n.pos in VERBAL:
        return AX_MINE
    return sense_of(n) or n.lemma


def _same_concept(a: Node, b: Node, ops: Operators) -> bool:
    return concept_key(a, ops) == concept_key(b, ops)


def _says(more: Clause, less: Clause) -> bool:
    """Does ``more`` say every extra thing that ``less`` says?"""
    return all(any(r == q and want <= got for q, got in more.extra) for r, want in less.extra)


def _match(cond: Clause, fact: Clause, gsid: int, fsid: int, bind: _Bind, slots: Dict[Identity, Node],
           ops: Operators) -> Optional[_Bind]:
    """Match one condition to one statement, extending ``bind``; None if they do not fit."""
    if cond.negated != fact.negated or cond.modal != fact.modal or not _same_concept(cond.head, fact.head, ops):
        return None
    # A statement that says more meets a condition that asks less; for denials it is the other way round.
    if not (_says(cond, fact) and len(cond.args) == len(fact.args) if cond.negated else _says(fact, cond)):
        return None
    bind = dict(bind)
    have = dict(fact.args)
    for rel, want in cond.args:
        got = have.get(rel)
        if got is None:
            return None
        more, less = (want, got) if cond.negated else (got, want)
        if not mentions(less, ops) <= mentions(more, ops):
            return None
        gid = _own(got, identity(got, fsid, ops), fsid, ops)
        slot = _slot(want, gsid, ops)
        if slot is None and ops.is_anaphor(want):
            slot = _resolve(want, slots, ops)
            if slot is None:
                return None
        if slot is None:
            if identity(want, gsid, ops) != gid and not (got.instance is not None and _same_concept(want, got, ops)):
                return None
            continue
        if slot[0] == "T":
            s, t = sense_of(got), sense_of(slots[slot])
            # "Does not eat an animal" is met by eating no animal, or nothing alive; not by leaving out one kind.
            if got.kind == KIND_NAME or is_operator(got) or not s or not t or not (ops.is_a(t, s) if cond.negated else ops.is_a(s, t)):
                return None
        elif not ops.fits(slots[slot], got) or (cond.negated and rel != R_SUBJECT and not ops.is_variable(got)):
            return None
        if slot in bind and bind[slot][0] != gid:
            return None
        bind[slot] = (gid, got)
    return bind


def _own(n: Node, ident: Identity, sid: int, ops: Operators) -> Identity:
    """"She" in two statements need not be the same person: until it is resolved, a pronoun is only itself."""
    return ("P", str(sid), str(n.token_index)) if ops.is_anaphor(n) and n.instance is None else ident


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
    if then.negated and (then.extra or any(mentions(a, ops) for _r, a in then.args)):
        return                      # a denial with its details left out would deny too much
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
            yield Clause(then.head, then.negated, args, then.modal), used, names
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
    return (concept_key(c.head, ops), c.negated, tuple(sorted((r,) + identity(a, sid, ops) for r, a in c.args)),
            tuple(sorted(c.modal)))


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


def _all_clauses(s: Statement, ops: Operators) -> List[Clause]:
    parts = s.parts(ops)
    return [s.clause(ops)] if parts is None else [*parts[0], parts[1]]


def open_senses(tree: Tree) -> Tree:
    """A copy in which every meaning is possible again."""
    t = copy_tree(tree)
    for n, _d, _p in walk(t.root):
        if len(n.senses) > 1:
            n.sense = None
    return t


def answer_nodes(web: "ThoughtWeb", question: Tree) -> List[Tuple[int, int]]:
    """(statement id, token index) of every node that fills the question's open slot in a statement saying what was asked."""
    ops = web.ops
    q = clause_of(question.root, ops)
    out = []
    for s in web.live():
        if s.parts(ops) is not None:
            continue
        c = s.clause(ops)
        if c.negated != q.negated or c.modal != q.modal or not _same_concept(c.head, q.head, ops) or not _says(c, q):
            continue
        have = dict(c.args)
        fill = None
        for rel, a in q.args:
            got = have.get(rel)
            if got is None:
                break
            if ops.is_hole(a) or ops.is_typed_hole(a):
                if ops.is_variable(got) or ops.is_anaphor(got):     # "someone" and "she" do not say who
                    break
                if not ops.is_hole(a) and (got.kind == KIND_NAME or not ops.is_a(sense_of(got), sense_of(a))):
                    break
                fill = got
            elif identity(a, -1, ops) != _own(got, identity(got, s.sid, ops), s.sid, ops) or not mentions(a, ops) <= mentions(got, ops):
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
        self.sure: Dict[str, float] = {}        # meaning chosen for this web -> how sure (naomi.senses); not listed = certain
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
        weakest = min((p.confidence for p in prem), default=0.0) * min(
            (self.sure.get(m, 1.0) for m in self.meanings_used(res.bindings, prem)), default=1.0)
        return self.add(
            tree, premises=tuple(p.sid for p in prem), bindings=res.bindings,
            status=STATUS_VERIFIED if res.ok else STATUS_HYPOTHESIS,
            confidence=weakest if res.ok else weakest * HYPOTHESIS_DISCOUNT)

    def meanings_used(self, bindings: Dict[str, str], premises: Sequence[Statement]) -> List[str]:
        """The meanings a derivation needs: a thing taken as one of a kind, and the kind."""
        kinds = {":".join(_slot(a, p.sid, self.ops) or ()): sense_of(a) for p in premises for c in _all_clauses(p, self.ops) for _r, a in c.args}
        out = []
        for slot, value in bindings.items():
            if slot.startswith("T:"):
                out += [m for m in (kinds.get(slot), value[2:] if value.startswith("C:") else None) if m]
        return out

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
            return set(s.origins) or {s.source_id}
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

    def against(self, sid: int) -> List[Statement]:
        """Live statements that say the opposite."""
        head, negated, *rest = self.items[sid].key(self.ops)
        return [s for s in self.live() if s.status in ASSERTABLE and s.parts(self.ops) is None
                and s.key(self.ops) == (head, not negated, *rest)]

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
    def from_memory(cls, memory, layers: Optional[Sequence[str]] = None, only: Optional[Sequence[int]] = None) -> "ThoughtWeb":
        """The live statements of ``memory``, or just the records in ``only`` (what a lookup found)."""
        web = cls(memory.ops)
        by_id: Dict[int, int] = {}
        for rec in sorted(memory.trees() if only is None else [r for r in map(memory.get, set(only)) if r is not None], key=lambda r: r.nid):
            if (layers is not None and rec.layer not in layers) or rec.parent_nid is not None:
                continue
            t = memory.trust_of(rec.nid)
            if t.status == STATUS_RETRACTED:
                continue
            whole = all(p in by_id for p in t.premises)
            # What was read may mean anything its words can mean; a thought keeps the meanings it was derived with.
            read, sure, links = memory.read_as(rec.nid)
            for tree in assertions(read if t.premises else open_senses(read), web.ops):
                st = web.add(tree, status=t.status, confidence=t.confidence * sure, refers=links, source_id=t.source_id or str(rec.nid),
                             claimant=t.claimant, premises=tuple(by_id[p] for p in t.premises) if whole else (),
                             origins=frozenset() if whole else frozenset(memory.sources(rec.nid)),
                             bindings=dict(t.bindings), layer=rec.layer, memory_id=rec.nid)
                by_id.setdefault(rec.nid, st.sid)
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
