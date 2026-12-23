"""NAOMI Memory: 4 overlapping USVS tree-webs owned exclusively by Mind.

Layers follow strict parent rank: ``fact`` > ``long_term`` > ``short_term`` > ``current``.
``current`` (conversational memory) doubles as active working memory:
- ``pull`` creates a downward soft copy (``parent_nid`` pointing upward) into a lower tier.
- ``decouple`` slips ``parent_nid`` before working-memory edits so upper tiers stay untouched.
- ``promote`` moves canonical ownership upward and optionally retains a lower-tier soft copy.
- ``demote`` / ``clear`` drops or pushes down lower records without touching parent tiers above.
- Writes/promotions into ``fact`` require ``trust_fact_ingest=True``.
"""

from __future__ import annotations

import gzip
import json
import os
from contextlib import contextmanager
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .reader import FN_PREFIX, _sense_space
from .score import axis_weights
from .lookup import LinkIndex
from .referents import WINDOW, Discourse, fill, node_at
from .tree import compact, copy_tree, reading_confidence, tree_from_dict, tree_to_dict, walk
from .statements import STATUS_HYPOTHESIS, STATUS_RETRACTED, STATUS_STATED, STATUS_VERIFIED, Operators, gist
from .types import KIND_NAME, LAYERS, REL_ROOT, Node, ReadResult, Tree

LAYER_CURRENT, LAYER_SHORT, LAYER_LONG, LAYER_FACT = LAYERS
LAYER_RANK: Dict[str, int] = {name: i for i, name in enumerate(LAYERS)}

WEB_REFERENT = "REFERENT"
WEB_CONCEPT = "CONCEPT"
WEB_OPERATOR = "OPERATOR"
WEB_VARIABLE = "VARIABLE"
WEB_INSTANCE = "INSTANCE"

RULE_NONE = "no_candidates"
RULE_REUSE = "reuse_lemma_sense"
RULE_GIVEN = "given"
RULE_SAME = "same_synset_in_layer"
RULE_USVS = "usvs"
RULE_HYP = "hypernym_hyponym_neighbour"
RULE_FIRST = "first_candidate"


@lru_cache(maxsize=None)
def usual(lemma: str, senses: Tuple[str, ...]) -> Tuple[float, ...]:
    """How common each meaning of a word is: counts in WordNet's tagged text, then its order. Storage: nothing is chosen."""
    wn, out = _wn(), []
    for rank, s in enumerate(senses):
        try:
            count = max((x.count() for x in wn.synset(s).lemmas() if x.name().lower() == lemma), default=0)
        except Exception:
            count = 0
        out.append((count + 1.0) / (rank + 1.0))
    total = sum(out)
    return tuple(x / total for x in out)


def _wn():
    try:
        from nltk.corpus import wordnet as wn
        wn.ensure_loaded()
        return wn
    except Exception:
        return None


def _nodes(tree: Tree) -> List[Node]:
    return [n for n, _d, _p in walk(tree.root)]


def _norm_vec(v: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if v is None:
        return None
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-12 else None


@dataclass
class Trust:
    """Where a record came from and how far to believe it. Kept inside the record's provenance."""
    status: str = STATUS_STATED
    confidence: float = 1.0
    source_id: str = ""
    claimant: str = ""
    premises: Tuple[int, ...] = ()
    bindings: Dict[str, str] = field(default_factory=dict)


@dataclass
class WebNode:
    key: str
    kind: str                          # WEB_REFERENT | WEB_CONCEPT | WEB_OPERATOR | WEB_VARIABLE | WEB_INSTANCE
    label: str                         # display token / lemma
    sense: Optional[str] = None
    tree_ids: Set[int] = field(default_factory=set)


@dataclass(frozen=True)
class WebEdge:
    src: str
    rel: str
    dst: str
    tree_id: int
    layer: str


@dataclass
class Stored:
    nid: int
    tree: Tree
    layer: str
    provenance: dict
    rec: "_Rec" = field(repr=False)
    referents: Tuple[str, ...] = ()
    concepts: Tuple[str, ...] = ()
    parent_nid: Optional[int] = None

    @property
    def handle(self) -> np.ndarray:
        """The record's pooled meaning vector, spelled out on demand: whole ones would take 70 KB per record."""
        return self.rec.handle


@dataclass
class _Rec:
    tree: Tree
    layer: str
    provenance: dict
    points: Tuple[np.ndarray, np.ndarray]      # the handle's nonzero axes and their values: about 200 of 32,572
    size: int
    referents: Tuple[str, ...]
    concepts: Tuple[str, ...]
    keys: Set[str]
    edges: List[WebEdge]
    parent_nid: Optional[int] = None

    @property
    def handle(self) -> np.ndarray:
        v = np.zeros(self.size, dtype=np.float32)
        v[self.points[0]] = self.points[1]
        return v


class _LayerState:
    """What sense choice needs to know about a layer, kept up to date instead of recounted for every stored tree."""

    def __init__(self, size: int):
        self.total, self.n = np.zeros(size, dtype=np.float64), 0
        self.senses: Counter = Counter()

    def change(self, rec: "_Rec", by: int) -> None:
        if len(rec.points[0]):
            self.total[rec.points[0]] += by * rec.points[1]
            self.n += by
        for f in _nodes(rec.tree):
            if f.sense:
                self.senses[f.sense] += by
                if self.senses[f.sense] <= 0:
                    del self.senses[f.sense]


WORTH_KEEPING = 0.05        # a reading less likely than this is not kept


class Memory:
    """Layered USVS tree-web memory. Reads and writes belong exclusively to ``Mind``."""

    def __init__(self, usvs=None, trust_fact_ingest: bool = False, lang: str = "en"):
        self._usvs = usvs
        self.lang = lang
        self._sw: Optional[np.ndarray] = None
        self._wn = _wn()
        self._next_id = 1
        self._recs: Dict[int, _Rec] = {}
        self.web_nodes: Dict[str, WebNode] = {}
        self._adj_out: Dict[str, Dict[int, List[WebEdge]]] = defaultdict(dict)   # web node -> record -> edges
        self._adj_in: Dict[str, Dict[int, List[WebEdge]]] = defaultdict(dict)
        self._lemma_senses: Dict[str, Dict[str, int]] = {}                       # lemma -> senses in use, oldest first
        self._layers: Dict[str, _LayerState] = {}
        self._copies: Dict[int, Set[int]] = defaultdict(set)                     # record -> soft copies pointing at it
        self._rests_on: Dict[int, Set[int]] = defaultdict(set)                   # record -> records derived from it
        self._stacked: Optional[tuple] = None                                    # all handles in one array, for similar()
        self._index: Optional[LinkIndex] = None
        self._discourses: Dict[str, Discourse] = {}
        self._otherwise: Dict[int, int] = {}                                     # records taken in another reading just now
        self._referred_by: Dict[int, Set[int]] = defaultdict(set)                # record -> records whose pronouns mean somebody in it
        self.trust_fact_ingest: bool = bool(trust_fact_ingest)
        self._ops: Optional[Operators] = None

    @property
    def usvs(self):
        if self._usvs is None:
            self._usvs = _sense_space()
        return self._usvs

    @property
    def edges(self) -> List[WebEdge]:
        return [e for r in self._recs.values() for e in r.edges]

    @property
    def index(self) -> LinkIndex:
        """Links from what is asked to the statements that bear on it (naomi.lookup). Brought up to date when used."""
        if self._index is None:
            self._index = LinkIndex(self)
        return self._index

    def names(self) -> Set[str]:
        """Every name met so far. Helps the reader with a capital at the start of a sentence."""
        return {k[2:] for k in self.web_nodes if k.startswith("R:")}

    def _layer(self, layer: str) -> _LayerState:
        if layer not in self._layers:
            self._layers[layer] = _LayerState(len(self.usvs.axes))
        return self._layers[layer]

    def set_trust_facts(self, enabled: bool) -> None:
        """Toggle permission to store or promote directly into the ``fact`` layer."""
        self.trust_fact_ingest = bool(enabled)

    def _require_writable_layer(self, layer: str) -> None:
        if layer not in LAYER_RANK:
            raise ValueError(f"Unknown memory layer: {layer!r}")
        if layer == LAYER_FACT and not self.trust_fact_ingest:
            raise PermissionError("Fact layer writes require trust_fact_ingest=True")

    def _sqrt_idf(self) -> np.ndarray:
        if self._sw is None:
            self._sw = np.sqrt(axis_weights(self.usvs)).astype(np.float32)
        return self._sw

    def _sense_vec(self, sid: str) -> Optional[np.ndarray]:
        v = self.usvs.sense_dense(sid)
        if v is None:
            return None
        return _norm_vec(v.astype(np.float32) * self._sqrt_idf())

    def _node_vec(self, n: Node) -> Optional[np.ndarray]:
        if n.kind == KIND_NAME:
            return None
        sid = n.sense or (n.senses[0] if n.senses else None)
        if not sid:
            return None
        if hasattr(self.usvs, "form_dense") and n.subtypes and not sid.startswith(FN_PREFIX):
            v = self.usvs.form_dense(sid, n.subtypes)
            return None if v is None else _norm_vec(v.astype(np.float32) * self._sqrt_idf())
        return self._sense_vec(sid)

    def handle_of(self, tree: Tree) -> np.ndarray:
        """Unit-normalized pooled USVS vector across all non-name nodes of ``tree``."""
        d = len(self.usvs.axes)
        acc = np.zeros(d, dtype=np.float32)
        for n, depth, _ in walk(tree.root):
            if n.token_index is None or n.kind == KIND_NAME:
                continue
            v = self._node_vec(n)
            if v is not None:
                acc += (1.0 / max(1, depth + 1)) * v
        nrm = float(np.linalg.norm(acc))
        return (acc / nrm).astype(np.float32) if nrm > 1e-12 else acc

    # -- contextual WSD ------------------------------------------------------
    def _layer_context_vec(self, layer: str) -> Optional[np.ndarray]:
        st = self._layer(layer)
        return _norm_vec((st.total / st.n).astype(np.float32)) if st.n else None

    def _closeness(self, sense: str, vec: np.ndarray) -> float:
        """Cosine of a sense with a unit vector, over the sense's few nonzero axes."""
        u, i = self.usvs, self.usvs._sense_index.get(sense)
        if i is None:
            return 0.0
        lo, hi = u.sense_indptr[i], u.sense_indptr[i + 1]
        val = u.sense_axis_val[lo:hi] * self._sqrt_idf()[u.sense_axis_idx[lo:hi]]
        size = float(np.sqrt(val @ val))
        return float(val @ vec[u.sense_axis_idx[lo:hi]]) / size if size else 0.0

    def _choose_sense(
        self, f: Node, layer: str, own: Set[str], ctx_vec: Optional[np.ndarray],
    ) -> Tuple[Optional[str], str]:
        if not f.senses:
            return f.sense, RULE_NONE
        if f.senses[0].startswith(FN_PREFIX) or len(f.senses) == 1:
            return f.senses[0], RULE_FIRST
        if f.sense in f.senses:             # a thought keeps the meaning it was derived with
            return f.sense, RULE_GIVEN
        here = self._layer(layer).senses
        for c in f.senses:
            if c in here or c in own:
                return c, RULE_SAME

        if ctx_vec is not None:
            scored: List[Tuple[float, str]] = []
            for rank, c in enumerate(f.senses):
                sim = self._closeness(c, ctx_vec)
                scored.append((sim + 0.03 / (rank + 1), c))
            scored.sort(key=lambda t: -t[0])
            if len(scored) >= 2 and scored[0][0] - scored[1][0] > 0.04:
                return scored[0][1], RULE_USVS

        if self._wn is not None and (here or own):
            for c in f.senses:
                try:
                    s = self._wn.synset(c)
                    nbrs = {x.name() for x in s.hypernyms() + s.hyponyms()}
                except Exception:
                    continue
                if any(x in here or x in own for x in nbrs):
                    return c, RULE_HYP
        used = next(iter(self._lemma_senses.get(f.lemma, ())), None)
        if used in f.senses:                # only if nothing here speaks for another
            return used, RULE_REUSE
        return f.senses[0], RULE_FIRST

    # -- web nodes & edges ---------------------------------------------------
    @property
    def ops(self) -> Operators:
        if self._ops is None:
            self._ops = Operators(self.usvs)
        return self._ops

    def _web_key(self, n: Node, tree_id: int) -> Tuple[str, str]:
        if n.kind == KIND_NAME:
            return f"R:{n.token}", WEB_REFERENT
        if n.instance is not None:
            return f"I:{n.instance}", WEB_INSTANCE
        if self.ops.is_variable(n):
            # An open slot belongs to its own statement: filling it in one must not touch the others.
            return f"V:{tree_id}:{n.token_index}", WEB_VARIABLE
        sid = n.sense or (n.senses[0] if n.senses else None)
        if sid and sid.startswith(FN_PREFIX):
            return f"O:{sid}", WEB_OPERATOR
        if sid:
            return f"C:{sid}", WEB_CONCEPT
        return f"C:{n.lemma}:{n.pos}", WEB_CONCEPT

    def _touch_web_node(self, n: Node, tree_id: int) -> str:
        key, wkind = self._web_key(n, tree_id)
        wnode = self.web_nodes.get(key)
        if wnode is None:
            wnode = WebNode(
                key=key,
                kind=wkind,
                label=n.token if wkind == WEB_REFERENT else n.lemma,
                sense=n.sense,
            )
            self.web_nodes[key] = wnode
        wnode.tree_ids.add(tree_id)
        return key

    def _wire_record(
        self,
        nid: int,
        tree: Tree,
        layer: str,
        provenance: dict,
        parent_nid: Optional[int] = None,
    ) -> _Rec:
        """Index ``tree`` nodes & edges into ``layer`` and register record ``nid``."""
        node_keys: Dict[int, str] = {}
        refs: Set[str] = set()
        concepts: Set[str] = set()
        for f in _nodes(tree):
            if f.token_index is None:
                continue
            node_keys[id(f)] = self._touch_web_node(f, nid)
            if f.kind == KIND_NAME:
                refs.add(f.token)
            elif f.sense and not f.sense.startswith(FN_PREFIX):
                concepts.add(f.sense)
        edges = [WebEdge(node_keys[id(p)], f.rel, node_keys[id(f)], nid, layer) for f, _d, p in walk(tree.root)
                 if p is not None and p.token_index is not None and f.token_index is not None]
        h = self.handle_of(tree)
        at = np.flatnonzero(h)
        rec = _Rec(tree, layer, dict(provenance), (at.astype(np.int32), h[at]), len(h), tuple(sorted(refs)),
                   tuple(sorted(concepts)), set(node_keys.values()), edges, parent_nid)
        self._recs[nid] = rec
        self._link(nid, rec)
        self._layer(layer).change(rec, 1)
        self._count_senses(rec, 1)
        if parent_nid is not None:
            self._copies[parent_nid].add(nid)
        for p in rec.provenance.get("premises", ()):
            self._rests_on[p].add(nid)
        for x in rec.provenance.get("refers", {}).values():
            self._referred_by[x["record"]].add(nid)
        self._stacked = None
        if self._index is not None:
            self._index.changed(nid)
        return rec

    def _link(self, nid: int, rec: _Rec) -> None:
        for k in rec.keys:
            self._adj_out[k].pop(nid, None)
            self._adj_in[k].pop(nid, None)
        for e in rec.edges:
            self._adj_out[e.src].setdefault(nid, []).append(e)
            self._adj_in[e.dst].setdefault(nid, []).append(e)

    def _count_senses(self, rec: _Rec, by: int) -> None:
        for f in _nodes(rec.tree):
            if f.kind != KIND_NAME and f.sense and not f.sense.startswith(FN_PREFIX):
                used = self._lemma_senses.setdefault(f.lemma, {})
                used[f.sense] = used.get(f.sense, 0) + by
                if used[f.sense] <= 0:
                    del used[f.sense]
                if not used:
                    del self._lemma_senses[f.lemma]

    def _move(self, nid: int, rec: _Rec, layer: str) -> None:
        self._layer(rec.layer).change(rec, -1)
        rec.layer = layer
        self._layer(layer).change(rec, 1)
        rec.edges = [WebEdge(e.src, e.rel, e.dst, e.tree_id, layer) for e in rec.edges]
        self._link(nid, rec)

    def _set_parent(self, nid: int, rec: _Rec, parent: Optional[int]) -> None:
        if rec.parent_nid is not None:
            self._copies[rec.parent_nid].discard(nid)
        rec.parent_nid = parent
        if parent is not None:
            self._copies[parent].add(nid)
        if self._index is not None:
            self._index.changed(nid)

    def _deindex_records(self, drop: Set[int]) -> None:
        """Remove ``drop`` records, prune orphaned web nodes/edges, and clear broken soft links."""
        for nid in drop:
            rec = self._recs.pop(nid, None)
            if rec is None:
                continue
            self._layer(rec.layer).change(rec, -1)
            self._count_senses(rec, -1)
            if rec.parent_nid is not None:
                self._copies[rec.parent_nid].discard(nid)
            for c in self._copies.pop(nid, ()):
                if c in self._recs:
                    self._recs[c].parent_nid = None
                    if self._index is not None:
                        self._index.changed(c)
            for p in rec.provenance.get("premises", ()):
                self._rests_on[p].discard(nid)
            for k in rec.keys:
                self._adj_out[k].pop(nid, None)
                self._adj_in[k].pop(nid, None)
                wn = self.web_nodes[k]
                wn.tree_ids.discard(nid)
                if not wn.tree_ids:
                    del self.web_nodes[k]
                    self._adj_out.pop(k, None)
                    self._adj_in.pop(k, None)
            if self._index is not None:
                for k in (nid, *self._referred_by.pop(nid, ())):
                    self._index.changed(k)
        self._stacked = None

    # -- store / layer primitives (pull, decouple, promote, demote, clear) ---
    def store(self, tree, layer: str = LAYER_CURRENT, provenance: Optional[dict] = None) -> int:
        """Keep a statement. Given what the reader returned (``ReadResult``), the other ways to read the sentence are kept with
        it (``readings``), and it is believed as far as the readings agree on who did what to whom."""
        self._require_writable_layer(layer)
        ways = [(tree.tree, tree.sure), *tree.others] if isinstance(tree, ReadResult) else []
        tree, rules = self.ground(ways[0][0] if ways else tree, layer)
        nid = self._next_id
        self._next_id += 1
        prov = dict(provenance or {})
        sure = reading_confidence(tree)
        if sure < 1.0:                  # words the reader could not place: what was understood may not be what was said
            prov["confidence"] = prov.get("confidence", 1.0) * sure
        if len(ways) > 1:
            said = [gist(t, self.ops) for t, _p in ways]
            agree = [min(1.0, sum(p for g, (_t, p) in zip(said, ways) if g == mine)) for mine in said]
            prov["confidence"] = prov.get("confidence", 1.0) * agree[0]
            prov["readings"] = [[a / max(agree[0], 1e-6), tree_to_dict(self.ground(t, layer)[0])]
                                for k, ((t, _p), g, a) in enumerate(zip(ways, said, agree)) if k and g not in said[:k] and a >= WORTH_KEEPING]
        prov["sense_rules"] = rules
        if not prov.get("premises"):                    # what was read, not what was thought
            links = self.discourse(prov.get("text", "")).read(tree, nid)
            if links:
                prov["refers"] = {str(at): x for at, x in links.items()}
        self._wire_record(nid, tree, layer, prov, parent_nid=None)
        return nid

    def discourse(self, text: str = "") -> Discourse:
        """Who and what the text ``provenance["text"]`` has spoken of lately."""
        if text not in self._discourses:
            self._discourses[text] = Discourse(self.ops, self.lang)
        return self._discourses[text]

    def read_as(self, nid: int) -> Tuple[Tree, float, Dict[int, dict]]:
        """A record with everybody in place of the pronouns that stand for them, how sure that is, and the links used.
        The record itself keeps the words that were said; a link whose sentence was withdrawn is not used."""
        rec = self._recs[nid]
        k = self._otherwise.get(nid)
        if k is not None:
            ratio, tree = rec.provenance["readings"][k]
            tree, sure, links = self.fill(tree_from_dict(tree), {int(k): v for k, v in rec.provenance.get("refers", {}).items()}, nid)
            return tree, sure * ratio, links
        return self.fill(rec.tree, {int(k): v for k, v in rec.provenance.get("refers", {}).items()}, nid)

    def other_readings(self, nids: Sequence[int]) -> List[Tuple[int, int, float]]:
        """(record, which reading, how much less likely than the one in use), likeliest first."""
        return sorted(((n, k, r[0]) for n in nids if n in self._recs for k, r in enumerate(self._recs[n].provenance.get("readings", ())) ),
                      key=lambda x: -x[2])

    @contextmanager
    def reading(self, nid: int, k: int):
        """Inside this block the record is taken in its other reading."""
        self._otherwise[nid] = k
        try:
            yield
        finally:
            del self._otherwise[nid]

    def fill(self, tree: Tree, links: Dict[int, dict], nid: Optional[int] = None) -> Tuple[Tree, float, Dict[int, dict]]:
        nodes, used, sure = {}, {}, 1.0
        for at, x in links.items():
            there = tree if x["record"] == nid else self._recs[x["record"]].tree if x["record"] in self._recs and self.trust_of(
                x["record"]).status != STATUS_RETRACTED else None
            n = node_at(there, x["at"]) if there is not None else None
            if n is not None:
                nodes[at], used[at] = n, x
                sure *= x["sure"]
        return (fill(tree, nodes, self.ops) if nodes else tree), sure, used

    def ground(self, tree: Tree, layer: str = LAYER_CURRENT) -> Tuple[Tree, List[str]]:
        """A copy of ``tree`` with a likely sense per word, for finding things by meaning. It is a first guess: whoever
        thinks about the statement weighs every meaning again, together with what it is read with (naomi.senses)."""
        tree = copy_tree(tree)
        sent_vecs = [
            self._sense_vec(n.senses[0]) for n in _nodes(tree)
            if n.kind != KIND_NAME and len(n.senses) == 1
        ]
        sent_vecs = [v for v in sent_vecs if v is not None]
        layer_ctx = self._layer_context_vec(layer)
        ctx_parts = ([layer_ctx] if layer_ctx is not None else []) + sent_vecs
        ctx_vec = _norm_vec(np.mean(ctx_parts, axis=0)) if ctx_parts else None
        rules: List[str] = []
        own: Set[str] = set()
        for f in _nodes(tree):
            if f.kind == KIND_NAME or f.token_index is None:
                continue
            f.sense, rule = self._choose_sense(f, layer, own, ctx_vec)
            if f.sense:
                own.add(f.sense)
                rules.append(f"{f.lemma}:{rule}")
        return tree, rules

    # -- trace and trust -----------------------------------------------------
    def trust_of(self, nid: int) -> Trust:
        """Trust fields of a record; records stored without any count as stated by an unnamed source."""
        p = self._recs[nid].provenance
        return Trust(**{k: p[k] for k in Trust.__dataclass_fields__ if k in p})

    def _set_trust(self, nid: int, **kw) -> None:
        self._recs[nid].provenance.update(kw)
        if self._index is not None:
            for k in (nid, *self._referred_by.get(nid, ())):
                self._index.changed(k)

    def write(self, tree: Tree, premises: Sequence[int], *, status: str, confidence: float,
              bindings: Optional[Dict[str, str]] = None, layer: str = LAYER_CURRENT) -> int:
        """Store a derived statement. It must cite live premises and may not be surer than the weakest of them."""
        if not premises or any(p not in self._recs or self.trust_of(p).status == STATUS_RETRACTED for p in premises):
            raise ValueError("A derived statement needs live premises")
        if status not in (STATUS_VERIFIED, STATUS_HYPOTHESIS):
            raise ValueError(f"Not a derived status: {status!r}")
        if layer == LAYER_FACT:
            raise PermissionError("Derived statements reach the fact layer only through promote")
        ceiling = min(self.trust_of(p).confidence for p in premises)
        return self.store(tree, layer, vars(Trust(
            status=status, confidence=min(confidence, ceiling), premises=tuple(premises), bindings=dict(bindings or {}))))

    def retract(self, nid: int) -> List[int]:
        """Withdraw a record and every record that depended on it. Nothing is deleted, so the trace survives."""
        gone, todo = [], [nid]
        while todo:
            k = todo.pop()
            if k not in self._recs or self.trust_of(k).status == STATUS_RETRACTED:
                continue
            self._set_trust(k, status=STATUS_RETRACTED)
            gone.append(k)
            todo.extend(sorted(self._rests_on.get(k, ())))
            todo.extend(sorted(self._copies.get(k, ())))        # a soft copy says the same thing
        return gone

    def trace(self, nid: int) -> List[Stored]:
        """A record and everything it rests on, conclusions first, down to what was read from a source."""
        out, todo, seen = [], [nid], set()
        while todo:
            k = todo.pop(0)
            if k in self._recs and k not in seen:
                seen.add(k)
                out.append(self._view(k, self._recs[k]))
                todo.extend(self.trust_of(k).premises)
        return out

    def sources(self, nid: int) -> Set[str]:
        """The original sources a record finally rests on."""
        ends = [r.nid for r in self.trace(nid) if not self.trust_of(r.nid).premises]
        return {self.trust_of(n).source_id or str(n) for n in ends}

    def store_all(self, trees: Iterable[Tree], layer: str = LAYER_CURRENT, provenance=None) -> List[int]:
        return [self.store(t, layer, provenance) for t in trees]

    def _view(self, nid: int, r: _Rec) -> Stored:
        return Stored(nid, r.tree, r.layer, r.provenance, r, r.referents, r.concepts, r.parent_nid)

    def get(self, nid: int) -> Optional[Stored]:
        r = self._recs.get(nid)
        return None if r is None else self._view(nid, r)

    def trees(self, layer: Optional[str] = None) -> List[Stored]:
        return [self._view(n, r) for n, r in self._recs.items() if layer is None or r.layer == layer]

    def soft_children(self, parent_nid: int) -> List[Stored]:
        """Return lower-tier soft copies currently pointing up to ``parent_nid``."""
        return [self._view(n, self._recs[n]) for n in sorted(self._copies.get(parent_nid, ()))]

    def pull(
        self,
        query_or_nid,
        from_layer: Optional[str] = None,
        to_layer: str = LAYER_CURRENT,
        k: int = 3,
    ) -> List[int]:
        """Create soft copies in ``to_layer`` pointing up to matching parent records in upper tiers."""
        if to_layer not in LAYER_RANK:
            raise ValueError(f"Unknown target layer: {to_layer!r}")
        eligible = [
            L for L in LAYERS
            if LAYER_RANK[L] > LAYER_RANK[to_layer] and (from_layer is None or L == from_layer)
        ]
        if not eligible:
            return []

        if isinstance(query_or_nid, int):
            r = self._recs.get(query_or_nid)
            parent_ids = [query_or_nid] if (r is not None and r.layer in eligible) else []
        else:
            hits = self.similar(query_or_nid, k=k, layers=eligible)
            parent_ids = [st.nid for st, sc in hits if sc > 0.0]

        pulled: List[int] = []
        for pid in parent_ids:
            here = [n for n in sorted(self._copies.get(pid, ())) if self._recs[n].layer == to_layer]
            if here:
                pulled.append(here[-1])
                continue
            parent = self._recs[pid]
            nid = self._next_id
            self._next_id += 1
            self._wire_record(
                nid,
                copy_tree(parent.tree),
                to_layer,
                dict(parent.provenance),
                parent_nid=pid,
            )
            pulled.append(nid)
        return pulled

    def decouple(self, nid: int) -> bool:
        """Slip a soft copy's upward ``parent_nid`` pointer before modifying it in working memory."""
        r = self._recs.get(nid)
        if r is None or r.parent_nid is None:
            return False
        self._set_parent(nid, r, None)
        return True

    def promote(
        self,
        nid: int,
        to_layer: Optional[str] = None,
        keep_soft_copy: bool = True,
    ) -> Optional[int]:
        """Move canonical ownership of ``nid`` upward, optionally keeping a lower soft copy."""
        r = self._recs.get(nid)
        if r is None:
            return None
        cur_rank = LAYER_RANK[r.layer]
        target = LAYERS[cur_rank + 1] if (to_layer is None and cur_rank + 1 < len(LAYERS)) else to_layer
        if target is None:
            return nid
        self._require_writable_layer(target)
        if LAYER_RANK[target] <= cur_rank:
            return None
        if target == LAYER_FACT and self.trust_of(nid).status in (STATUS_HYPOTHESIS, STATUS_RETRACTED):
            raise PermissionError("Hypotheses and retracted statements cannot become facts")

        orig_layer = r.layer
        self._move(nid, r, target)
        self._set_parent(nid, r, None)

        if keep_soft_copy:
            copy_nid = self._next_id
            self._next_id += 1
            self._wire_record(
                copy_nid,
                copy_tree(r.tree),
                orig_layer,
                dict(r.provenance),
                parent_nid=nid,
            )
        return nid

    def demote(self, nid: int, to_layer: Optional[str] = None) -> bool:
        """Drop ``nid`` (or move it down to ``to_layer``) without disturbing upper parents."""
        r = self._recs.get(nid)
        if r is None:
            return False
        if to_layer is None:
            self._deindex_records({nid})
            return True
        if to_layer not in LAYER_RANK or LAYER_RANK[to_layer] >= LAYER_RANK[r.layer]:
            return False
        self._move(nid, r, to_layer)
        if r.parent_nid is not None:
            pr = self._recs.get(r.parent_nid)
            if pr is None or LAYER_RANK[pr.layer] <= LAYER_RANK[to_layer]:
                self._set_parent(nid, r, None)
        return True

    def consolidate(
        self, from_layer: str = LAYER_CURRENT, to_layer: str = LAYER_LONG, where=None,
    ) -> int:
        self._require_writable_layer(to_layer)
        targets = [
            nid for nid, r in list(self._recs.items())
            if r.layer == from_layer and (where is None or where(self._view(nid, r)))
        ]
        n = 0
        for nid in targets:
            if self.promote(nid, to_layer=to_layer, keep_soft_copy=False) is not None:
                n += 1
        return n

    def clear(self, layer: Optional[str] = None) -> None:
        """Forget trees (globally or in ``layer``) and prune orphaned web nodes & edges cleanly."""
        drop = {n for n, r in self._recs.items() if layer is None or r.layer == layer}
        self._deindex_records(drop)

    # -- query & web traversal ----------------------------------------------
    def similar(
        self, query_tree_or_vec, k: int = 10, layers: Optional[Sequence[str]] = None, query_referents: Iterable[str] = (),
    ) -> List[Tuple[Stored, float]]:
        """Retrieve trees ranked by USVS handle cosine + exact referent overlap."""
        if isinstance(query_tree_or_vec, Tree):
            q = self.handle_of(query_tree_or_vec)
            q_refs = {n.token for n in _nodes(query_tree_or_vec) if n.kind == KIND_NAME}
        else:
            q = np.asarray(query_tree_or_vec, dtype=np.float32)
            q_refs = set(query_referents)
        qn = float(np.linalg.norm(q))
        if not self._recs:
            return []
        if self._stacked is None:
            ids = list(self._recs)
            sizes = np.array([len(self._recs[i].points[0]) for i in ids])
            self._stacked = (ids, np.repeat(np.arange(len(ids)), sizes), np.concatenate([self._recs[i].points[0] for i in ids]),
                             np.concatenate([self._recs[i].points[1] for i in ids]))
        ids, row, at, val = self._stacked
        cos = np.bincount(row, weights=val * q[at], minlength=len(ids)) / qn if qn > 1e-8 else np.zeros(len(ids))
        out: List[Tuple[int, float]] = []
        for i, c in zip(ids, cos.tolist()):
            r = self._recs[i]
            if layers is not None and r.layer not in layers:
                continue
            if q_refs:
                r_refs = set(r.referents)
                c = 0.7 * c + 0.3 * len(q_refs & r_refs) / len(q_refs | r_refs)
            out.append((i, c))
        out.sort(key=lambda t: (-t[1], t[0]))
        return [(self._view(i, self._recs[i]), c) for i, c in out[:k]]

    def referent_trees(self, name: str, layers: Optional[Sequence[str]] = None) -> List[Stored]:
        """All stored episodes mentioning ``REFERENT`` ``name``."""
        wn = self.web_nodes.get(f"R:{name}")
        if wn is None:
            return []
        return [
            self._view(nid, self._recs[nid])
            for nid in sorted(wn.tree_ids)
            if nid in self._recs and (layers is None or self._recs[nid].layer in layers)
        ]

    def neighbours(self, web_key: str, layers: Optional[Sequence[str]] = None) -> List[WebEdge]:
        """All outgoing and incoming structural edges touching ``web_key``."""
        out = [e for es in self._adj_out.get(web_key, {}).values() for e in es if layers is None or e.layer in layers]
        inc = [e for es in self._adj_in.get(web_key, {}).values() for e in es if layers is None or e.layer in layers]
        return out + inc

    def find_paths(self, src_key: str, dst_key: str, max_hops: int = 4, layers: Optional[Sequence[str]] = None) -> List[List[WebEdge]]:
        """BFS shortest structural paths across the USVS tree-web between two nodes."""
        if src_key not in self.web_nodes or dst_key not in self.web_nodes or src_key == dst_key:
            return []
        q = deque([(src_key, [])])
        visited = {src_key}
        paths: List[List[WebEdge]] = []
        best_len: Optional[int] = None
        while q:
            u, p = q.popleft()
            if len(p) >= max_hops or (best_len is not None and len(p) >= best_len):
                continue
            for e in self.neighbours(u, layers=layers):
                nxt = e.dst if e.src == u else e.src
                np_path = p + [e]
                if nxt == dst_key:
                    best_len = len(np_path)
                    paths.append(np_path)
                elif nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, np_path))
        return paths

    # -- on disk --------------------------------------------------------------
    def save(self, path) -> None:
        """One JSON line per record. Everything else (web, index, handles) is rebuilt from the trees by ``load``."""
        path = Path(path)
        part = path.with_name(path.name + ".part")
        with gzip.open(part, "wt", encoding="utf-8") as f:
            for nid, r in self._recs.items():
                f.write(json.dumps({"nid": nid, "layer": r.layer, "parent": r.parent_nid, "provenance": r.provenance,
                                    "tree": tree_to_dict(r.tree)}, ensure_ascii=False) + "\n")
        os.replace(part, path)          # an interrupted save never leaves half a memory behind

    @classmethod
    def load(cls, path, usvs=None, trust_fact_ingest: bool = False, lang: str = "en") -> "Memory":
        mem = cls(usvs, trust_fact_ingest, lang)
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                mem._wire_record(d["nid"], tree_from_dict(d["tree"]), d["layer"], d["provenance"], d["parent"])
                mem._next_id = max(mem._next_id, d["nid"] + 1)
        for nid in sorted(mem._recs)[-WINDOW:]:             # whom the text was speaking of
            r = mem._recs[nid]
            if not r.provenance.get("premises"):
                mem.discourse(r.provenance.get("text", "")).read(r.tree, nid)
        return mem

    def stats(self) -> dict:
        by = {L: 0 for L in LAYERS}
        for r in self._recs.values():
            by[r.layer] += 1
        kinds = {
            k: sum(1 for wn in self.web_nodes.values() if wn.kind == k)
            for k in (WEB_REFERENT, WEB_CONCEPT, WEB_OPERATOR)
        }
        return {
            "trees": len(self._recs),
            "by_layer": by,
            "nodes": len(self.web_nodes),
            "node_kinds": kinds,
            "edges": len(self.edges),
        }

    def dump(self) -> str:
        lines = []
        for L in LAYERS:
            cs = self.trees(L)
            if not cs:
                continue
            lines.append(f"[{L}] ({len(cs)})")
            for c in cs:
                p_info = f" -> #{c.parent_nid}" if c.parent_nid is not None else ""
                lines.append(f"  #{c.nid}{p_info} {compact(c.tree)}  prov={c.provenance}")
        return "\n".join(lines)
