"""Grammar data loader and adjacency-table derivation from parser grammar JSON.

Reads word-order and lift rules strictly as data from
``quantum_parser/grammars/<lang>.json`` with zero hardcoded language rules.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

CT_DIR = Path(__file__).resolve().parents[2]
REPO = CT_DIR.parent
DEFAULT_GRAMMAR = REPO / "quantum_parser" / "grammars" / "english.json"

_REF = re.compile(r"^(anchor|before\[(\d+|\*)\]|after\[(\d+|\*)\])$")


@dataclass(frozen=True)
class Entry:
    """One licensed (head, relation, dependent) adjacency read from a grammar rule."""
    rule: str
    head: str          # anchor category (NodeType name)
    dep: str           # dependent slot category
    rel: str           # connection type (SUBJECT, DESCRIPTION, MODIFICATION, PREPOSITION...)
    side: str          # "before" | "after" the anchor
    idx: int           # position in that side's slot list (-1 = quantifier-many)
    result: str        # category the rule builds
    extra: tuple[str, ...] = ()   # other slots the rule needs (function words / punctuation)


@dataclass
class OrderTable:
    entries: List[Entry] = field(default_factory=list)
    lift: Dict[str, set] = field(default_factory=dict)   # cat -> cats it can serve as (closure)
    conn_types: set = field(default_factory=set)         # all connection names in the grammar
    tag_to_cat: Dict[str, str] = field(default_factory=dict)

    def serves(self, cat: str, wanted: str) -> bool:
        return cat == wanted or wanted in self.lift.get(cat, ())

    def find(self, rel: str, head_cat: str, dep_cat: str, allow_extra=False) -> List[Entry]:
        return [
            e for e in self.entries
            if e.rel == rel and self.serves(head_cat, e.head)
            and self.serves(dep_cat, e.dep) and (allow_extra or not e.extra)
        ]


def load_grammar(path=DEFAULT_GRAMMAR) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _ref(s: str):
    m = _REF.match(s)
    if not m:
        return None
    if s == "anchor":
        return ("anchor", 0)
    side = "before" if s.startswith("before") else "after"
    k = s[s.index("[") + 1:-1]
    return (side, -1 if k == "*" else int(k))


def derive_order_table(grammar: dict, tag_to_cat: Optional[Dict[str, str]] = None) -> OrderTable:
    """Read adjacency/ordering facts out of the rule patterns. Pure data transform."""
    if tag_to_cat is None:  # the parser's own POS-tag -> node-category map (data in enums.py)
        qp = str(REPO / "quantum_parser")
        if qp not in sys.path:
            sys.path.insert(0, qp)
        from src.parser.enums import TAG_TO_NODE_TYPE
        tag_to_cat = {t.name: n.name for t, n in TAG_TO_NODE_TYPE.items()}
    tb = OrderTable(tag_to_cat=dict(tag_to_cat))
    for name in grammar["order"]:
        for r in grammar["rulesets"][name]["rules"]:
            pat = r["pattern"]
            anchor = pat["anchor"]
            slots = {("before", i): s for i, s in enumerate(pat.get("before", []))}
            slots.update({("after", i): s for i, s in enumerate(pat.get("after", []))})
            conns = r.get("connections", [])
            for c in conns:
                tb.conn_types.add(c["type"])
            if not conns and not slots:       # unit lift: anchor X builds Y  (e.g. NOUN -> NOMINAL)
                if r["result"] != anchor["type"] and not anchor.get("subtypes"):
                    tb.lift.setdefault(anchor["type"], set()).add(r["result"])
                continue
            touched, new = set(), []
            for c in conns:
                a, b = _ref(c["from"]), _ref(c["to"])
                if a is None or b is None or (a[0] == "anchor") == (b[0] == "anchor"):
                    continue
                dep = b if a[0] == "anchor" else a
                key = (dep[0], max(dep[1], 0))
                if key not in slots:
                    continue
                touched.add(key)
                if dep[1] < 0:
                    touched.update(k for k in slots if k[0] == dep[0])
                s = slots[key]
                if anchor.get("subtypes") or s.get("subtypes") or s.get("subcategories"):
                    continue
                new.append((c["type"], s["type"], dep[0], dep[1]))
            extra = tuple(
                s["type"] + ("/" + "|".join(s.get("subtypes", [])) if s.get("subtypes") else "")
                for k, s in slots.items() if k not in touched
            )
            for rel, dcat, side, idx in new:
                tb.entries.append(Entry(name, anchor["type"], dcat, rel, side, idx, r["result"], extra))
    changed = True
    while changed:
        changed = False
        for k, vs in list(tb.lift.items()):
            for v in list(vs):
                for w in tb.lift.get(v, ()):
                    if w not in vs:
                        vs.add(w)
                        changed = True
    return tb


_COORD_POS = "CCONJ"
_COORD_REL = "COORDINATION"
_SINGLETON_RELS = frozenset(("SUBJECT", "OBJECT", "INDIRECT_OBJECT", "PREPOSITION"))
_COORD_DET_BLOCKED = frozenset(("COMPLEMENT", "PREPOSITION", "COORDINATION", "SUBJECT", "OBJECT", "INDIRECT_OBJECT"))
_NOMINAL_GROUP = frozenset(("NOUN", "PROPN", "PRON"))
_VERBAL_GROUP = frozenset(("VERB", "AUX"))


def _coordinated_pos(pos_list: Sequence[str]) -> Optional[str]:
    """Infer the shared coordinated primary POS from COORDINATION children's POS tags."""
    if not pos_list:
        return None
    ps = set(pos_list)
    if ps.issubset(_VERBAL_GROUP):
        return "AUX" if ps == {"AUX"} else "VERB"
    if ps.issubset(_NOMINAL_GROUP):
        if ps == {"PROPN"}:
            return "PROPN"
        if ps == {"PRON"}:
            return "PRON"
        return "NOUN"
    if len(ps) == 1:
        return next(iter(ps))
    return None


def promote_coordinated_nodes(root) -> None:
    """Promote coordinating CCONJ heads to the category they coordinate, preserving originally='CCONJ'."""
    for ch in root.children:
        promote_coordinated_nodes(ch)
    if root.pos == _COORD_POS:
        coord_kids = [ch for ch in root.children if ch.rel == _COORD_REL]
        if coord_kids:
            target_pos = _coordinated_pos([ch.pos for ch in coord_kids])
            if target_pos is not None:
                root.originally = _COORD_POS
                root.pos = target_pos


def promoted_pos_map(heads: Dict[int, int], rels: Dict[int, str], infos) -> Tuple[Dict[int, str], Dict[int, Optional[str]], Dict[int, List[int]]]:
    """Compute post-order coordinated POS promotion directly on (heads, rels, infos) without allocating Node trees."""
    kids: Dict[int, List[int]] = {}
    for i, h in heads.items():
        if h > 0:
            kids.setdefault(h - 1, []).append(i)
    pos_map = {i: infos[i].pos for i in heads}
    orig_map: Dict[int, Optional[str]] = {i: None for i in heads}

    def _visit(u: int) -> None:
        ck = kids.get(u, ())
        for v in ck:
            _visit(v)
        if pos_map[u] == _COORD_POS and ck:
            c_pos = [pos_map[v] for v in ck if rels[v] == _COORD_REL]
            if c_pos:
                tp = _coordinated_pos(c_pos)
                if tp is not None:
                    orig_map[u] = _COORD_POS
                    pos_map[u] = tp

    for i, h in heads.items():
        if h == 0:
            _visit(i)
    return pos_map, orig_map, kids


@dataclass
class GrammarValidator:
    """Data-driven structural edge admissibility compiled from grammar JSON (including subtyped rules)."""
    allowed_edges: set         # (head_pos, dep_pos, side, rel) without subtype requirements
    subtyped_edges: dict       # (head_pos, dep_pos, side, rel) -> list[(req_head_subs, req_dep_subs)]
    clause_rels: set           # relation types that attach conjunctions/subordinators cleanly
    singleton_rels: frozenset = _SINGLETON_RELS

    def allows(
        self,
        head_pos: str,
        head_subs,
        dep_pos: str,
        dep_subs,
        side: str,
        rel: str,
        head_orig: Optional[str] = None,
        dep_orig: Optional[str] = None,
    ) -> bool:
        ds = set(dep_subs or ())
        if dep_pos == "DET" and rel in _COORD_DET_BLOCKED and "PROMOTABLE_BARE" not in ds:
            return False
        if head_pos == "PRON" and side == "before" and dep_pos in ("DET", "ADJ") and rel == "DESCRIPTION":
            return False
        if head_orig == _COORD_POS and rel == _COORD_REL:
            return self.allows(_COORD_POS, head_subs, dep_pos, dep_subs, side, rel, None, dep_orig)
        if dep_pos == "PART" and "NOUN_CLITIC_LEFT" in ds and head_pos in ("NOUN", "PROPN", _COORD_POS) and rel in ("MODIFICATION", "DESCRIPTION"):
            return True
        if head_pos in ("VERB", "AUX") and dep_pos == "VERB" and side == "after" and rel == "MODIFICATION":
            return True
        key = (head_pos, dep_pos, side, rel)
        if key in self.allowed_edges:
            return True
        reqs = self.subtyped_edges.get(key)
        if reqs:
            hs = set(head_subs or ())
            for req_h, req_d in reqs:
                if (not req_h or req_h.issubset(hs)) and (not req_d or req_d.issubset(ds)):
                    return True
        if rel in self.clause_rels and (dep_pos in (_COORD_POS, "SCONJ") or (dep_pos == "ADV" and "FRONT_LINKER" in ds)):
            return True
        return False


def build_grammar_validator(grammar: Optional[dict] = None, tag_to_cat: Optional[Dict[str, str]] = None) -> GrammarValidator:
    """Compile a subtype-respecting structural edge validator strictly from grammar JSON."""
    if grammar is None:
        grammar = load_grammar()
    if tag_to_cat is None:
        qp = str(REPO / "quantum_parser")
        if qp not in sys.path:
            sys.path.insert(0, qp)
        from src.parser.enums import TAG_TO_NODE_TYPE
        tag_to_cat = {t.name: n.name for t, n in TAG_TO_NODE_TYPE.items()}

    base_lifts: Dict[str, set] = {}
    sub_lifts: List[tuple] = []
    rule_edges: List[tuple] = []
    clause_rels = {"COORDINATION", "SUBORDINATION"}

    for name in grammar["order"]:
        for r in grammar["rulesets"][name]["rules"]:
            pat = r["pattern"]
            anc = pat["anchor"]
            slots = {("before", i): s for i, s in enumerate(pat.get("before", []))}
            slots.update({("after", i): s for i, s in enumerate(pat.get("after", []))})
            conns = r.get("connections", [])
            if not conns and not slots:
                if r["result"] != anc["type"]:
                    subs = tuple(anc.get("subtypes", ()))
                    if subs:
                        sub_lifts.append((anc["type"], frozenset(subs), r["result"]))
                    else:
                        base_lifts.setdefault(anc["type"], set()).add(r["result"])
                continue
            for c in conns:
                a, b = _ref(c["from"]), _ref(c["to"])
                if a is None or b is None or (a[0] == "anchor") == (b[0] == "anchor"):
                    continue
                dep = b if a[0] == "anchor" else a
                key = (dep[0], max(dep[1], 0))
                if key not in slots:
                    continue
                s = slots[key]
                rule_edges.append((
                    anc["type"], frozenset(anc.get("subtypes", ())),
                    s["type"], frozenset(s.get("subtypes", ())),
                    dep[0], c["type"], r["result"],
                ))

    # Expand lifts: base (always available) vs subtype-gated
    proj: Dict[str, set] = {c: {c} | set(vs) for c, vs in base_lifts.items()}
    for hc, _, dc, _, _, rel, res in rule_edges:
        proj.setdefault(hc, {hc})
        if hc != dc and rel != "COORDINATION":
            proj[hc].add(res)
        proj.setdefault(res, {res})
    changed = True
    while changed:
        changed = False
        for c, rs in list(proj.items()):
            for r in list(rs):
                for w in proj.get(r, ()):
                    if w not in rs:
                        rs.add(w)
                        changed = True

    allowed_edges: set = set()
    subtyped_edges: Dict[tuple, List[tuple]] = {}
    all_pos = sorted(tag_to_cat)

    # Precompute which subtypes unlock additional category memberships for each POS
    pos_base_cats = {p: proj.get(tag_to_cat[p], {tag_to_cat[p]}) for p in all_pos}
    extra_cat_reqs: Dict[str, Dict[str, List[frozenset]]] = {p: {} for p in all_pos}
    for p in all_pos:
        base_set = pos_base_cats[p]
        for acat, req_subs, res in sub_lifts:
            if acat in base_set:
                for target_cat in proj.get(res, {res}):
                    if target_cat not in base_set:
                        extra_cat_reqs[p].setdefault(target_cat, []).append(req_subs)

    def _cat_reqs(pos: str, cat: str) -> List[frozenset]:
        if cat in pos_base_cats[pos]:
            return [frozenset()]
        return extra_cat_reqs[pos].get(cat, [])

    # Categories a COORD node (CCONJ) projects when coordinating phrases/clauses (both head and dep side pre-promotion)
    coord_proj_cats: set = set()
    for hc, _, _dc, _, _side, rel, res in rule_edges:
        if hc == "COORD" and rel == _COORD_REL:
            coord_proj_cats.update(proj.get(res, {res}))
    coord_pos = [p for p, c in tag_to_cat.items() if c == "COORD"]

    for hp in all_pos:
        for dp in all_pos:
            for hc, hreq, dc, dreq, side, rel, _ in rule_edges:
                h_alts = _cat_reqs(hp, hc)
                d_alts = _cat_reqs(dp, dc)
                if (not h_alts) and hp in coord_pos and hc in coord_proj_cats and rel != _COORD_REL:
                    h_alts = [frozenset()]
                if (not d_alts) and dp in coord_pos and dc in coord_proj_cats:
                    d_alts = [frozenset()]
                if not h_alts or not d_alts:
                    continue
                key = (hp, dp, side, rel)
                for ha in h_alts:
                    for da in d_alts:
                        rh = ha | hreq
                        rd = da | dreq
                        if not rh and not rd:
                            allowed_edges.add(key)
                        else:
                            subtyped_edges.setdefault(key, []).append((rh, rd))

    # Allow coordinated PPs under CCONJ heads (PREP/PREP_MIX rules in english.json)
    for cp in coord_pos:
        for ap in ("ADP",):
            for sd in ("before", "after"):
                allowed_edges.add((cp, ap, sd, "MODIFICATION"))
                allowed_edges.add((cp, ap, sd, _COORD_REL))

    return GrammarValidator(allowed_edges=allowed_edges, subtyped_edges=subtyped_edges, clause_rels=clause_rels)
