"""Lookup: from a question to the few stored statements that bear on it, however large the memory is.

Given, not learned, and it never answers: it follows links that are already in the web (the same event or state, the same
participant) and says for every statement why it was brought in. Which of them to use, and what follows from them, is the
thought loop's job, and naomi.statements checks that.

From what is asked it walks backwards: statements about the asked event and participants; general statements that end in
that event; then what their conditions speak of, and so on. If there are more than the loop can read, the ones whose
conditions lie closest to what is known come first: the same thing or a member of the kind (a category link), then by
closeness in USVS. That is an order, not a test: nothing is ruled out for not fitting, and whether a general statement
applies is for the loop to propose and the check to decide.
"""
from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .statements import (STATUS_RETRACTED, Clause, Operators, Statement, assertions, clause_of, concept_key, identity,
                         is_a, is_operator, sense_of, view)
from .types import KIND_NAME, Node, Tree

Head = Tuple[str, bool]             # an event or state, and whether it is denied
WHY_ASKED, WHY_LEADS, WHY_NEEDED, WHY_OPPOSITE = "about what is asked", "ends in what is asked", "may meet a condition", "denies what is asked"
FAR = 0.02                          # closeness of things that share nothing: low, not zero, so that nothing is ruled out here
STEP = 0.9                          # each further step back counts a little less
MAX_GENERAL = 3000                  # general statements weighed for one question
MAX_FACTS = 400                     # statements weighed per condition


@dataclass
class Found:
    nids: List[int]                                         # in the order they were stored
    why: Dict[int, str] = field(default_factory=dict)
    left_out: int = 0                                       # weighed, but over the limit
    weighed: int = 0


@dataclass
class _Entry:
    """One statement of a record, reduced to what links use."""
    clauses: List[Clause]           # the conditions, or the one clause of a plain statement
    then: Optional[Clause]


def _head(c: Clause, ops: Operators) -> Head:
    return concept_key(c.head, ops), c.negated


class LinkIndex:
    def __init__(self, memory):
        self.memory = memory
        self.ops: Operators = memory.ops
        self._dirty: Set[int] = set(memory._recs)
        self._entries: Dict[int, List[_Entry]] = {}
        self._facts: Dict[Head, Dict[int, None]] = defaultdict(dict)
        self._facts_with: Dict[Tuple[Head, tuple], Dict[int, None]] = defaultdict(dict)
        self._general: Dict[Head, Dict[int, None]] = defaultdict(dict)
        self._sparse: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._close: Dict[Tuple[str, str], float] = {}

    def changed(self, nid: int) -> None:
        self._dirty.add(nid)

    # ---- keeping up with memory
    def _keys(self, e: _Entry):
        if e.then is not None:
            yield self._general, _head(e.then, self.ops)
            return
        h = _head(e.clauses[0], self.ops)
        yield self._facts, h
        for _r, a in e.clauses[0].args:
            yield self._facts_with, (h, identity(a, -1, self.ops))

    def refresh(self) -> None:
        for nid in sorted(self._dirty):
            for e in self._entries.pop(nid, ()):
                for table, key in self._keys(e):
                    table[key].pop(nid, None)
                    if not table[key]:
                        del table[key]
            rec = self.memory.get(nid)
            if rec is None or rec.parent_nid is not None or self.memory.trust_of(nid).status == STATUS_RETRACTED:
                continue
            entries = []
            for t in assertions(rec.tree, self.ops):
                parts = Statement(-1, t).parts(self.ops)
                entries.append(_Entry([clause_of(t.root, self.ops)], None) if parts is None else _Entry(*parts))
            self._entries[nid] = entries
            for e in entries:
                for table, key in self._keys(e):
                    table[key][nid] = None
        self._dirty.clear()

    # ---- closeness
    def _points(self, sense: str):
        if sense not in self._sparse:
            v = self.memory.usvs.sense_dense(sense)
            ix = np.flatnonzero(v) if v is not None else np.zeros(0, dtype=np.int64)
            val = v[ix] / np.linalg.norm(v[ix]) if len(ix) else np.zeros(0, dtype=np.float32)
            self._sparse[sense] = (ix, val)
        return self._sparse[sense]

    def closeness(self, wanted: str, given: str) -> float:
        """1 along a category link (a dog is an animal). Otherwise how much of what ``wanted`` means is part of what ``given``
        means, at most a half. The links are needed: some members share almost nothing with their category in USVS-3."""
        if is_a(given, wanted):
            return 1.0
        key = (wanted, given)
        if key not in self._close:
            (wi, wv), (gi, _gv) = self._points(wanted), self._points(given)
            self._close[key] = max(FAR, 0.5 * float((wv[np.isin(wi, gi, assume_unique=True)] ** 2).sum()) if len(wi) else 0.0)
        return self._close[key]

    def _node_fit(self, want: Node, got: Node) -> float:
        ops = self.ops
        if is_operator(want) or is_operator(got):       # an open slot, a pronoun or a question word takes anything
            return 1.0
        if want.kind == KIND_NAME or got.kind == KIND_NAME:
            return 1.0 if identity(want, -1, ops) == identity(got, -1, ops) else FAR
        a, b = sense_of(want), sense_of(got)
        return 1.0 if (a or want.lemma) == (b or got.lemma) else self.closeness(a, b) if a and b else FAR

    def fit(self, want: Clause, got: Clause) -> float:
        out = 1.0
        for rel, w in want.args:
            out *= max((self._node_fit(w, g) for r, g in got.args if r == rel), default=FAR)
        return out

    # ---- lookup
    def _some(self, table: Dict[int, None]) -> List[int]:
        """The latest, if there are too many to weigh."""
        ids = list(table)
        return ids if len(ids) <= MAX_FACTS else sorted(ids)[-MAX_FACTS:]

    def find(self, question: Tree, limit: int = 32, steps: int = 12, layers=None) -> Found:
        """``question`` must be grounded in the same memory (``Memory.ground``)."""
        self.refresh()
        ops, mem = self.ops, self.memory
        q = clause_of(view(question, ops).root, ops)
        ask = _head(q, ops)
        known = {identity(a, -1, ops) for _r, a in q.args if not ops.is_hole(a) and not ops.is_typed_hole(a)}
        whose_unknown = any(ops.is_hole(a) or ops.is_typed_hole(a) for r, a in q.args if r == "SUBJECT")
        allowed = (lambda n: True) if layers is None else (lambda n: mem.get(n).layer in layers)

        def about(h: Head, first: bool) -> List[int]:
            """Plain statements about this event with someone or something from the question in them. If the question asks
            who, the person is not known yet, so further back anyone will do."""
            ids: Dict[int, None] = {}
            for k in known:
                ids.update(dict.fromkeys(self._some(self._facts_with.get((h, k), {}))))
            if not known or (whose_unknown and not first):
                ids.update(dict.fromkeys(self._some(self._facts.get(h, {}))))
            return [n for n in ids if allowed(n)]

        # Backwards: which general statements could bear on this, and what do their conditions speak of?
        general: Dict[int, List[_Entry]] = {}
        ends: Dict[Head, List[Tuple[int, _Entry]]] = defaultdict(list)
        facts: Dict[Head, List[Tuple[int, Clause]]] = {}
        todo, seen, weighed = [ask], {ask}, 0
        for _ in range(steps):
            nxt = []
            for h in todo:
                facts[h] = [(n, e.clauses[0]) for n in about(h, h == ask) for e in self._entries[n] if e.then is None and _head(e.clauses[0], ops) == h]
                for n in self._general.get(h, ()):
                    if n in general or not allowed(n) or len(general) >= MAX_GENERAL:
                        continue
                    general[n] = self._entries[n]
                for n in self._general.get(h, ()):
                    for e in general.get(n, ()):
                        if _head(e.then, ops) == h:
                            ends[h].append((n, e))
                            nxt += [k for c in e.clauses for k in [_head(c, ops)] if k not in seen and not seen.add(k)]
            todo = nxt
            if not todo:
                break
        for h in todo:                                      # the last step's conditions still need their facts
            facts[h] = [(n, e.clauses[0]) for n in about(h, False) for e in self._entries[n] if e.then is None and _head(e.clauses[0], ops) == h]
        weighed = len(general) + sum(len(v) for v in facts.values())

        # Forwards: how well is each general statement supported by what is known, directly or through others?
        keyed: Dict[tuple, Clause] = {}

        def key(c: Clause) -> tuple:
            k = (_head(c, ops), tuple((r, None if is_operator(a) else identity(a, -1, ops)) for r, a in c.args))
            keyed.setdefault(k, c)
            return k

        rules = [(n, key(e.then), [key(c) for c in e.clauses]) for v in ends.values() for n, e in v]
        base = {k: max((self.fit(keyed[k], c) for _n, c in facts.get(k[0], ())), default=0.0) for k in {c for _n, _t, cs in rules for c in cs}}
        worth = dict(base)
        value = [0.0] * len(rules)
        for _ in range(steps):
            best: Dict[tuple, float] = {}
            for i, (_n, then, conds) in enumerate(rules):
                value[i] = min((worth[c] for c in conds), default=0.0)
                best[then] = max(best.get(then, 0.0), value[i])
            by_head: Dict[Head, List[Tuple[tuple, float]]] = defaultdict(list)
            for t, v in best.items():
                if v > 0:
                    by_head[t[0]].append((t, v))
            grown = {k: max([base[k]] + [STEP * v * self.fit(keyed[k], keyed[t]) for t, v in by_head.get(k[0], ())]) for k in base}
            if all(abs(grown[k] - worth[k]) < 1e-6 for k in worth):
                break
            worth = grown

        # Take the best first, each with what its conditions rest on.
        why: Dict[int, str] = {}
        for n, c in sorted(facts.get(ask, ()), key=lambda x: (-self.fit(q, x[1]), -x[0]))[:max(1, limit // 4)]:
            why[n] = WHY_ASKED
        for n in about((ask[0], not ask[1]), True)[-2:]:    # so that a contradiction can be seen
            why.setdefault(n, WHY_OPPOSITE)
        ending: Dict[Head, List[int]] = defaultdict(list)
        for i, (_n, t, _c) in enumerate(rules):
            ending[t[0]].append(i)
        heap: List[tuple] = []
        for i in ending.get(ask, ()):
            if value[i] > 0:
                heapq.heappush(heap, (-value[i] * self.fit(q, keyed[rules[i][1]]), i, 0))
        done: Set[int] = set()
        while heap and len(why) < limit:
            p, i, back = heapq.heappop(heap)
            if i in done:
                continue
            done.add(i)
            n, _t, conds = rules[i]
            why.setdefault(n, WHY_LEADS if back == 0 else f"{WHY_LEADS}, {back} further back")
            for c in conds:
                near = sorted(((self.fit(keyed[c], f), m) for m, f in facts.get(c[0], ())), key=lambda x: (-x[0], -x[1]))
                for _s, m in near[:2 if len(conds) == 1 else 1]:
                    if len(why) < limit:
                        why.setdefault(m, f"{WHY_NEEDED} of #{n}")
                for j in ending.get(c[0], ()):
                    if j not in done and value[j] > 0:
                        heapq.heappush(heap, (p * STEP * self.fit(keyed[c], keyed[rules[j][1]]), j, back + 1))
        return Found(sorted(why), why, max(0, weighed - len(why)), weighed)
