"""NAOMI Mind: exclusive owner of layered USVS Memory with a trainable recurrent MindLoopNet.

Broad cognitive architecture (no hand-written English word patterns):
- ``Memory`` holds 4 overlapping tree-webs (``fact`` > ``long_term`` > ``short_term`` > ``current``),
  where ``current`` (conversational memory) IS active working memory.
- ``Mind`` exposes minimal domain-general primitives (``teach``, ``pull``, ``promote``, ``demote``,
  ``decouple``, ``set_trust_facts``, ``ask``, ``sleep``, ``forget``).
- ``MindLoopNet`` operates recurrently over the working tree-web graph (syntactic tree edges +
  cross-episode REFERENT/CONCEPT/coref bridges + question alignment), deciding at each hop
  whether to ``pull`` upper-tier context into ``current``, continue message passing, halt and
  assemble a working answer ``Tree`` for ``NaomiDecoder``, or abstain (``stated=False, text=None``).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nsm_ct.corpus_text import iter_sentences

from .memory import (
    LAYER_CURRENT,
    LAYER_FACT,
    LAYER_LONG,
    LAYER_RANK,
    Memory,
    Stored,
    _nodes,
    _norm_vec,
)
from .reader import CT_DIR, FN_PREFIX, Reader
from .score import axis_weights
from .tree import compact, walk
from .types import (
    KIND_NAME,
    KIND_WORD,
    LAYERS,
    REL_ROOT,
    REL_UNATTACHED,
    Answer,
    Node,
    Tree,
)

AX_UNKNOWN = "UNKNOWN"
AX_SINGULAR = "SINGULAR"
AX_PLURAL = "PLURAL"
AX_INANIMATE = "INANIMATE"
AX_HUMAN = "HUMAN"
SUB_PLURAL = "PLURAL"
POS_PRON = "PRON"
POS_NOUN = "NOUN"
CONTENT_POS = frozenset({"NOUN", "VERB", "ADJ", "ADV", "PROPN"})
UNK_TAG = "<UNK>"
DEFAULT_MIND_CKPT = CT_DIR / "runs" / "naomi_mind" / "usvs3_best.pt"
DEFAULT_FACT_BANK = CT_DIR / "runs" / "naomi_mind" / "fact_bank.pkl"

K_SENSE = 4
EDGE_DOWN = 0
EDGE_UP = 1
EDGE_REF_BRIDGE = 2
EDGE_CONCEPT_BRIDGE = 3
EDGE_COREF_BRIDGE = 4
EDGE_NEXT_EP = 5
EDGE_PREV_EP = 6
N_EDGE_TYPES = 7


def split_sentences(text: str) -> List[str]:
    """Deterministic sentence split matching the Reader corpus pipeline."""
    return iter_sentences(text)


def render_tree(t: Optional[Tree]) -> str:
    return "" if t is None else compact(t)


def _subtree_tokens_in_order(node: Node) -> str:
    ns = sorted(
        (n for n, _d, _p in walk(node) if n.token_index is not None),
        key=lambda n: n.token_index,
    )
    return " ".join(n.token for n in ns)


def _node_usvs_vec(usvs, sw: np.ndarray, node: Node) -> Optional[np.ndarray]:
    if node.kind == KIND_NAME:
        return None
    sids = [node.sense] if node.sense else list(node.senses[:3])
    if not sids:
        return None
    vecs: List[np.ndarray] = []
    use_form = hasattr(usvs, "form_dense") and bool(node.subtypes) and not sids[0].startswith(FN_PREFIX)
    for sid in sids:
        if not sid:
            continue
        v = usvs.form_dense(sid, node.subtypes) if use_form else usvs.sense_dense(sid)
        if v is not None:
            nv = _norm_vec(v.astype(np.float32) * sw)
            if nv is not None:
                vecs.append(nv)
    if not vecs:
        return None
    return _norm_vec(np.mean(vecs, axis=0))


def _is_fn(n: Node) -> bool:
    return bool(n.senses and n.senses[0].startswith(FN_PREFIX))


class UsvsVecCache:
    """Shared deduplicated cache of IDF-weighted node USVS vectors and Block-A operator flags."""

    def __init__(self, usvs, sw: np.ndarray):
        self.usvs = usvs
        self.sw = sw
        self.d_axes = len(usvs.axes)
        self._row_of: Dict[Tuple[tuple, tuple], int] = {((), ()): 0}
        self._vecs: List[np.ndarray] = [np.zeros(self.d_axes, dtype=np.float32)]
        self._table: Optional[np.ndarray] = None
        self._table_tensor: Optional[torch.Tensor] = None
        self._block_a: Dict[Tuple[str, str], bool] = {}

    def row_id(self, node: Node) -> int:
        if node.kind == KIND_NAME:
            return 0
        sids = (node.sense,) if node.sense else tuple(node.senses[:3])
        if not sids:
            return 0
        use_form = hasattr(self.usvs, "form_dense") and bool(node.subtypes) and not sids[0].startswith(FN_PREFIX)
        st_key = tuple(sorted(set(node.subtypes))) if use_form else ()
        key = (sids, st_key)
        rid = self._row_of.get(key)
        if rid is None:
            v = _node_usvs_vec(self.usvs, self.sw, node)
            if v is None:
                rid = 0
            else:
                rid = len(self._vecs)
                self._vecs.append(v)
                self._table = None
                self._table_tensor = None
            self._row_of[key] = rid
        return rid

    def single_row_id(self, sid: str, subtypes: Sequence[str] = ()) -> int:
        if not sid:
            return 0
        use_form = hasattr(self.usvs, "form_dense") and bool(subtypes) and not sid.startswith(FN_PREFIX)
        st_key = tuple(sorted(set(subtypes))) if use_form else ()
        key = ((sid,), st_key)
        rid = self._row_of.get(key)
        if rid is None:
            v = self.usvs.form_dense(sid, subtypes) if use_form else self.usvs.sense_dense(sid)
            nv = _norm_vec(v.astype(np.float32) * self.sw) if v is not None else None
            if nv is None:
                rid = 0
            else:
                rid = len(self._vecs)
                self._vecs.append(nv)
                self._table = None
                self._table_tensor = None
            self._row_of[key] = rid
        return rid

    def cand_row_ids(self, node: Node, k: int = K_SENSE) -> Tuple[List[int], List[float]]:
        if node.kind == KIND_NAME:
            return [0] * k, [1.0] + [0.0] * (k - 1)
        sids_raw = ([node.sense] if node.sense else []) + [s for s in node.senses if s != node.sense]
        rids: List[int] = []
        seen_rids: Set[int] = set()
        for sid in sids_raw:
            if not sid:
                continue
            rid = self.single_row_id(sid, node.subtypes)
            if rid > 0 and rid not in seen_rids:
                rids.append(rid)
                seen_rids.add(rid)
                if len(rids) >= k:
                    break
        if not rids:
            return [0] * k, [1.0] + [0.0] * (k - 1)
        mask = [1.0] * len(rids) + [0.0] * (k - len(rids))
        rids = rids + [0] * (k - len(rids))
        return rids, mask

    def has_block_a(self, node: Node, axis_name: str) -> bool:
        if node.kind == KIND_NAME:
            return False
        sid = node.sense or (node.senses[0] if node.senses else None)
        if not sid:
            return False
        k = (sid, axis_name)
        hit = self._block_a.get(k)
        if hit is None:
            idx = self.usvs._axis_index.get(axis_name)
            if idx is None:
                hit = False
            else:
                v = self.usvs.sense_dense(sid)
                hit = bool(v is not None and v[idx] > 0.0)
            self._block_a[k] = hit
        return hit

    def vectors(self, row_ids: Sequence[int]) -> np.ndarray:
        """Dense meaning vectors for ``row_ids`` without re-stacking the full cache table."""
        if not row_ids:
            return np.zeros((0, self.d_axes), dtype=np.float32)
        if self._table is not None and len(self._table) == len(self._vecs):
            return self._table[row_ids]
        return np.stack([self._vecs[int(i)] for i in row_ids])

    def table(self) -> np.ndarray:
        if self._table is None or len(self._table) != len(self._vecs):
            self._table = np.stack(self._vecs)
            self._table_tensor = None
        return self._table

    def table_tensor(self, device: torch.device = torch.device("cpu")) -> torch.Tensor:
        t_np = self.table()
        if self._table_tensor is None or self._table_tensor.shape[0] != t_np.shape[0] or self._table_tensor.device != device:
            self._table_tensor = torch.from_numpy(t_np).to(device)
        return self._table_tensor


@dataclass
class MindLoopOut:
    root_logits: torch.Tensor
    keep_logits: torch.Tensor
    abstain_logit: torch.Tensor
    pull_logits: List[torch.Tensor]
    halt_logits: List[torch.Tensor]
    steps_run: int
    ep_logits: Optional[torch.Tensor] = None
    step_root_logits: Optional[List[torch.Tensor]] = None
    step_ep_logits: Optional[List[torch.Tensor]] = None
    synth_gate: Optional[torch.Tensor] = None
    synth_vec: Optional[torch.Tensor] = None
    synth_pos_logits: Optional[torch.Tensor] = None
    graft_mem_logits: Optional[torch.Tensor] = None
    graft_q_logits: Optional[torch.Tensor] = None


class FactBank:
    """Domain-general USVS factual tree index backing ``LAYER_FACT`` pull retrieval."""

    def __init__(self, trees: Sequence[Tree], usvs, sw: np.ndarray):
        self.trees: List[Tree] = list(trees)
        d = len(usvs.axes)
        if not self.trees:
            self.vecs = np.zeros((0, d), dtype=np.float32)
            return
        rows = []
        for tr in self.trees:
            rows.append(self._tree_vec(tr, usvs, sw, d))
        self.vecs = np.stack(rows).astype(np.float32)

    @staticmethod
    def _tree_vec(tree: Tree, usvs, sw: np.ndarray, d: int) -> np.ndarray:
        acc = np.zeros(d, dtype=np.float32)
        for n, depth, _ in walk(tree.root):
            if n.token_index is None or n.kind == KIND_NAME or _is_fn(n):
                continue
            v = _node_usvs_vec(usvs, sw, n)
            if v is not None:
                acc += (1.0 / max(1, depth + 1)) * v
        nv = _norm_vec(acc)
        return nv if nv is not None else np.zeros(d, dtype=np.float32)

    @classmethod
    def load(cls, path: str | Path, usvs, sw: np.ndarray) -> "FactBank":
        import pickle
        blob = pickle.loads(Path(path).read_bytes())
        trees = blob["trees"] if isinstance(blob, dict) else list(blob)
        return cls(trees, usvs, sw)

    def retrieve(
        self,
        episodes: Sequence[Stored],
        q_tree: Tree,
        usvs,
        sw: np.ndarray,
        k: int = 3,
        min_sim: float = 0.08,
    ) -> List[Stored]:
        if len(self.trees) == 0:
            return []
        d = len(usvs.axes)
        qv = self._tree_vec(q_tree, usvs, sw, d)
        if episodes:
            ev_sum = np.zeros(d, dtype=np.float32)
            for st in episodes[:8]:
                ev_sum += self._tree_vec(st.tree, usvs, sw, d)
            ev = _norm_vec(ev_sum)
            qry = _norm_vec(qv + (0.65 * ev if ev is not None else 0.0))
        else:
            qry = qv
        if qry is None:
            return []
        sims = self.vecs @ qry
        top_idx = np.argsort(-sims)[:k]
        out: List[Stored] = []
        seen_s = {st.tree.sentence for st in episodes}
        for rank, ti in enumerate(top_idx):
            sc = float(sims[int(ti)])
            if sc < min_sim:
                continue
            tr = self.trees[int(ti)]
            if tr.sentence in seen_s:
                continue
            seen_s.add(tr.sentence)
            out.append(Stored(
                nid=100000 + rank,
                tree=tr,
                layer=LAYER_FACT,
                provenance={"source": LAYER_FACT, "score": round(sc, 4)},
                handle=self.vecs[int(ti)],
            ))
        return out


@dataclass
class MindGraph:
    """Flat compact graph view over active working trees + question tree for MindLoopNet."""

    stored: List[Stored]
    mem_nodes: List[Node]
    mem_tree_idx: List[int]
    mem_depths: List[int]
    mem_parent: List[int]
    mem_children: List[List[int]]
    mem_vec_ids: np.ndarray       # [N_m] int64 into vec_cache
    mem_pos: List[str]
    mem_rel: List[str]
    mem_is_name: np.ndarray       # [N_m] float
    mem_layers: np.ndarray        # [N_m] int
    edge_src: np.ndarray          # [E] int
    edge_dst: np.ndarray          # [E] int
    edge_type: np.ndarray         # [E] int
    q_nodes: List[Node]
    q_vec_ids: np.ndarray         # [N_q] int64 into vec_cache
    q_pos: List[str]
    q_rel: List[str]
    q_is_name: np.ndarray
    q_is_unk: np.ndarray
    vec_cache: UsvsVecCache
    q_depths: List[int] = field(default_factory=list)
    q_edge_src: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    q_edge_dst: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    q_edge_type: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    mem_cand_ids: Optional[np.ndarray] = None
    mem_cand_mask: Optional[np.ndarray] = None
    q_cand_ids: Optional[np.ndarray] = None
    q_cand_mask: Optional[np.ndarray] = None


def build_mind_graph(
    stored: Sequence[Stored],
    q_tree: Tree,
    usvs,
    sw: np.ndarray,
    vec_cache: Optional[UsvsVecCache] = None,
) -> MindGraph:
    """Build heterogeneous USVS tree-web graph from stored episodes + question tree."""
    cache = vec_cache if vec_cache is not None else UsvsVecCache(usvs, sw)

    q_nodes: List[Node] = []
    q_parent: Dict[int, Optional[Node]] = {}
    q_depths: List[int] = []
    for n, d, p in walk(q_tree.root):
        if n.token_index is None:
            continue
        q_nodes.append(n)
        q_parent[id(n)] = p
        q_depths.append(d)

    q_node_idx = {id(qn): idx for idx, qn in enumerate(q_nodes)}
    q_esrc: List[int] = []
    q_edst: List[int] = []
    q_etype: List[int] = []
    for qi, qn in enumerate(q_nodes):
        qp = q_parent.get(id(qn))
        if qp is not None and id(qp) in q_node_idx:
            pi = q_node_idx[id(qp)]
            q_esrc.extend((pi, qi))
            q_edst.extend((qi, pi))
            q_etype.extend((EDGE_DOWN, EDGE_UP))

    q_rids = [cache.row_id(qn) for qn in q_nodes] if q_nodes else [0]
    if q_nodes:
        q_c_pairs = [cache.cand_row_ids(qn) for qn in q_nodes]
        q_cids = [p[0] for p in q_c_pairs]
        q_cmask = [p[1] for p in q_c_pairs]
    else:
        q_cids = [[0] * K_SENSE]
        q_cmask = [[1.0] + [0.0] * (K_SENSE - 1)]
    q_is_unk_l = [float(cache.has_block_a(qn, AX_UNKNOWN)) for qn in q_nodes]
    q_is_unk = np.array(q_is_unk_l if q_is_unk_l else [0.0], dtype=np.float32)

    mem_nodes: List[Node] = []
    mem_tree_idx: List[int] = []
    mem_depths: List[int] = []
    mem_parent: List[int] = []
    mem_children: List[List[int]] = []
    mem_vec_ids_l: List[int] = []
    mem_cand_ids_l: List[List[int]] = []
    mem_cand_mask_l: List[List[float]] = []
    mem_pos: List[str] = []
    mem_rel: List[str] = []
    mem_is_name_l: List[float] = []
    mem_layers_l: List[int] = []

    edge_src: List[int] = []
    edge_dst: List[int] = []
    edge_type: List[int] = []

    ref_buckets: Dict[str, List[int]] = {}
    concept_buckets: Dict[str, List[int]] = {}
    recent_referents: List[Tuple[int, int]] = []  # (episode_idx, node_idx)
    ep_root_gids: List[Optional[int]] = []

    for ep_i, st in enumerate(stored):
        local_idx: Dict[int, int] = {}
        ep_nodes: List[Node] = []
        ep_depths: List[int] = []
        ep_parents: List[Optional[Node]] = []
        ep_first_gid: Optional[int] = None
        for n, d, p in walk(st.tree.root):
            if n.token_index is None:
                continue
            gid = len(mem_nodes)
            if ep_first_gid is None or d == 0:
                ep_first_gid = gid if ep_first_gid is None else ep_first_gid
            local_idx[id(n)] = gid
            ep_nodes.append(n)
            ep_depths.append(d)
            ep_parents.append(p)
            rid = cache.row_id(n)
            crids, cmask = cache.cand_row_ids(n)

            mem_nodes.append(n)
            mem_tree_idx.append(ep_i)
            mem_depths.append(d)
            mem_parent.append(-1)
            mem_children.append([])
            mem_vec_ids_l.append(rid)
            mem_cand_ids_l.append(crids)
            mem_cand_mask_l.append(cmask)
            mem_pos.append(n.pos)
            mem_rel.append(n.rel)
            mem_is_name_l.append(float(n.kind == KIND_NAME))
            mem_layers_l.append(LAYER_RANK.get(st.layer, 0))

            if n.kind == KIND_NAME:
                ref_buckets.setdefault(n.token, []).append(gid)
                recent_referents.append((ep_i, gid))
            else:
                sid = n.sense or (n.senses[0] if n.senses else None)
                if sid and not sid.startswith(FN_PREFIX):
                    concept_buckets.setdefault(sid, []).append(gid)
                    if n.pos == POS_NOUN:
                        recent_referents.append((ep_i, gid))
                elif n.pos == POS_PRON and recent_referents:
                    p_pl = cache.has_block_a(n, AX_PLURAL)
                    p_sg = cache.has_block_a(n, AX_SINGULAR)
                    p_inan = cache.has_block_a(n, AX_INANIMATE)
                    for prev_ep, prev_gid in recent_referents[-6:]:
                        if abs(ep_i - prev_ep) <= 3 and prev_gid != gid:
                            cn = mem_nodes[prev_gid]
                            c_pl = SUB_PLURAL in cn.subtypes
                            if (p_pl and not c_pl) or (p_sg and c_pl):
                                continue
                            if p_inan and (cn.kind == KIND_NAME or cache.has_block_a(cn, AX_HUMAN)):
                                continue
                            edge_src.extend((prev_gid, gid))
                            edge_dst.extend((gid, prev_gid))
                            edge_type.extend((EDGE_COREF_BRIDGE, EDGE_COREF_BRIDGE))

        ep_local_pos = {id(n): ei for ei, n in enumerate(ep_nodes)}
        for n, _d, p in zip(ep_nodes, ep_depths, ep_parents):
            gid = local_idx[id(n)]
            p_ei = ep_local_pos.get(id(p)) if p is not None else None
            if p_ei is not None:
                pid = local_idx[id(p)]
                mem_parent[gid] = pid
                mem_children[pid].append(gid)
                edge_src.extend((pid, gid))
                edge_dst.extend((gid, pid))
                edge_type.extend((EDGE_DOWN, EDGE_UP))
        ep_root_gids.append(ep_first_gid)

    for ei in range(len(ep_root_gids) - 1):
        ra, rb = ep_root_gids[ei], ep_root_gids[ei + 1]
        if ra is None or rb is None:
            continue
        sa, sb = stored[ei], stored[ei + 1]
        if sa.layer != sb.layer:
            continue
        sia = (sa.provenance or {}).get("sentence_index")
        sib = (sb.provenance or {}).get("sentence_index")
        if sia is None or sib is None or sib == sia + 1:
            edge_src.extend((ra, rb))
            edge_dst.extend((rb, ra))
            edge_type.extend((EDGE_NEXT_EP, EDGE_PREV_EP))

    for bucket, etype in ((ref_buckets, EDGE_REF_BRIDGE), (concept_buckets, EDGE_CONCEPT_BRIDGE)):
        for gids in bucket.values():
            if len(gids) < 2:
                continue
            for a, b in zip(gids[:-1], gids[1:]):
                if mem_tree_idx[a] != mem_tree_idx[b]:
                    edge_src.extend((a, b))
                    edge_dst.extend((b, a))
                    edge_type.extend((etype, etype))

    return MindGraph(
        stored=list(stored),
        mem_nodes=mem_nodes,
        mem_tree_idx=mem_tree_idx,
        mem_depths=mem_depths,
        mem_parent=mem_parent,
        mem_children=mem_children,
        mem_vec_ids=np.array(mem_vec_ids_l, dtype=np.int64),
        mem_pos=mem_pos,
        mem_rel=mem_rel,
        mem_is_name=np.array(mem_is_name_l, dtype=np.float32),
        mem_layers=np.array(mem_layers_l, dtype=np.int64),
        edge_src=np.array(edge_src, dtype=np.int64),
        edge_dst=np.array(edge_dst, dtype=np.int64),
        edge_type=np.array(edge_type, dtype=np.int64),
        q_nodes=q_nodes,
        q_vec_ids=np.array(q_rids, dtype=np.int64),
        q_pos=[n.pos for n in q_nodes] if q_nodes else [UNK_TAG],
        q_rel=[n.rel for n in q_nodes] if q_nodes else [REL_ROOT],
        q_is_name=np.array([float(n.kind == KIND_NAME) for n in q_nodes] if q_nodes else [0.0], dtype=np.float32),
        q_is_unk=q_is_unk,
        vec_cache=cache,
        q_depths=q_depths,
        q_edge_src=np.array(q_esrc, dtype=np.int64),
        q_edge_dst=np.array(q_edst, dtype=np.int64),
        q_edge_type=np.array(q_etype, dtype=np.int64),
        mem_cand_ids=np.array(mem_cand_ids_l, dtype=np.int64) if mem_cand_ids_l else np.zeros((0, K_SENSE), dtype=np.int64),
        mem_cand_mask=np.array(mem_cand_mask_l, dtype=np.float32) if mem_cand_mask_l else np.zeros((0, K_SENSE), dtype=np.float32),
        q_cand_ids=np.array(q_cids, dtype=np.int64),
        q_cand_mask=np.array(q_cmask, dtype=np.float32),
    )


def _graft_question_nodes(
    root: Node,
    graph: MindGraph,
    graft_q_probs: Optional[Sequence[float]],
    graft_thr: float = 0.55,
) -> Node:
    """Attach selected non-WH question context nodes onto ``root`` to form fuller USVS trees."""
    if graft_q_probs is None or not graph.q_nodes:
        return root
    have_toks = {n.lemma or n.token for n, _, _ in walk(root) if n.token_index is not None}
    min_ti = min((n.token_index for n, _, _ in walk(root) if n.token_index is not None), default=0)
    added: List[Node] = []
    for qi, qn in enumerate(graph.q_nodes):
        if qi >= len(graft_q_probs) or qi >= len(graph.q_is_unk):
            continue
        if float(graph.q_is_unk[qi]) >= 0.5 or float(graft_q_probs[qi]) < graft_thr:
            continue
        key = qn.lemma or qn.token
        if not key or key in have_toks:
            continue
        have_toks.add(key)
        added.append(Node(
            rel=qn.rel if qn.rel != REL_ROOT else REL_UNATTACHED,
            token=qn.token,
            token_index=min_ti - 100 + len(added),
            lemma=qn.lemma,
            pos=qn.pos,
            kind=qn.kind,
            senses=list(qn.senses),
            sense=qn.sense,
            label=qn.label,
            subtypes=list(qn.subtypes),
            children=[],
        ))
    if added:
        root.children = added + list(root.children)
    return root


def assemble_working_tree(
    graph: MindGraph,
    root_idx: int,
    keep_probs: Sequence[float],
    keep_thr: float = 0.45,
    graft_mem_probs: Optional[Sequence[float]] = None,
    graft_q_probs: Optional[Sequence[float]] = None,
    graft_thr: float = 0.55,
) -> Tree:
    """Compose a multi-node working USVS ``Tree`` rooted at ``root_idx`` via keep + context grafting."""
    allowed: Set[int] = {root_idx}
    stack = [root_idx]
    while stack:
        cur = stack.pop()
        for ch in graph.mem_children[cur]:
            if graph.mem_nodes[ch].rel == REL_UNATTACHED:
                continue
            if float(keep_probs[ch]) >= keep_thr:
                allowed.add(ch)
                stack.append(ch)

    top_idx = root_idx
    if graft_mem_probs is not None:
        cur = graph.mem_parent[root_idx]
        while 0 <= cur < len(graph.mem_nodes):
            if graph.mem_nodes[cur].rel == REL_UNATTACHED:
                break
            if float(graft_mem_probs[cur]) < graft_thr:
                break
            allowed.add(cur)
            top_idx = cur
            for sib in graph.mem_children[cur]:
                if sib not in allowed and graph.mem_nodes[sib].rel != REL_UNATTACHED and float(graft_mem_probs[sib]) >= graft_thr:
                    allowed.add(sib)
                    s_stack = [sib]
                    while s_stack:
                        sc = s_stack.pop()
                        for ch in graph.mem_children[sc]:
                            if graph.mem_nodes[ch].rel == REL_UNATTACHED:
                                continue
                            if float(keep_probs[ch]) >= keep_thr or float(graft_mem_probs[ch]) >= graft_thr:
                                allowed.add(ch)
                                s_stack.append(ch)
            cur = graph.mem_parent[cur]

    def _clone(gid: int, is_root: bool) -> Node:
        src = graph.mem_nodes[gid]
        n = Node(
            rel=REL_ROOT if is_root else src.rel,
            token=src.token,
            token_index=src.token_index,
            lemma=src.lemma,
            pos=src.pos,
            kind=src.kind,
            senses=list(src.senses),
            sense=src.sense,
            label=src.label,
            subtypes=list(src.subtypes),
            children=[],
        )
        n.children = [_clone(ch, False) for ch in graph.mem_children[gid] if ch in allowed]
        return n

    ep_tree = graph.stored[graph.mem_tree_idx[top_idx]].tree
    root_node = _graft_question_nodes(_clone(top_idx, True), graph, graft_q_probs, graft_thr=graft_thr)
    return Tree(sentence=ep_tree.sentence, root=root_node, source=ep_tree.source)


class MindLoopNet(nn.Module):
    """Tree-first recurrent reasoning loop over the 4-layer USVS tree-web."""

    def __init__(
        self,
        d_axes: int,
        pos_vocab: Dict[str, int],
        rel_vocab: Dict[str, int],
        d_model: int = 512,
        max_hops: int = 6,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.d_axes = d_axes
        self.pos_vocab = dict(pos_vocab)
        self.rel_vocab = dict(rel_vocab)
        self.d_model = d_model
        self.usvs_dim = min(64, d_model)
        self.max_hops = max_hops

        self.usvs_proj = nn.Linear(d_axes, self.usvs_dim, bias=False)
        self.usvs_norm = nn.LayerNorm(self.usvs_dim)
        self.usvs_drop = nn.Dropout(0.35)
        self.sense_prior = nn.Parameter(torch.tensor([0.35, 0.0, -0.15, -0.25]))
        self.sense_proj = nn.Sequential(nn.Linear(self.usvs_dim, 8), nn.GELU(), nn.Dropout(0.30))
        self.sense_ctx_norm = nn.LayerNorm(4)
        self.sense_scorer = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 1))
        self.null_q_score = nn.Parameter(torch.tensor(0.25))
        self.pos_emb = nn.Embedding(len(pos_vocab), 32)
        self.rel_emb = nn.Embedding(len(rel_vocab), 32)
        self.layer_emb = nn.Embedding(len(LAYERS) + 1, 16)
        self.kind_emb = nn.Embedding(2, 16)
        self.unk_emb = nn.Embedding(2, 16)
        self.align_proj = nn.Linear(6, 32)

        in_m = self.usvs_dim + 32 + 32 + 16 + 16 + 32
        in_q = self.usvs_dim + 32 + 32 + 16 + 16
        self.mem_in = nn.Sequential(nn.Linear(in_m, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.q_in = nn.Sequential(nn.Linear(in_q, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.q_up = nn.Linear(d_model, d_model, bias=False)
        self.q_down = nn.Linear(d_model, d_model, bias=False)
        self.q_gru = nn.GRUCell(d_model, d_model)
        self.q_norm = nn.LayerNorm(d_model)
        self.q_pool = nn.Linear(d_model, 1)
        self.q_cov_attn = nn.Linear(d_model * 3, 1)
        self.q_key = nn.Linear(d_model, d_model, bias=False)
        self.slot_proj = nn.Linear(d_model, d_model)
        self.usvs_attn_scale = nn.Parameter(torch.tensor(4.0))
        self.name_attn_scale = nn.Parameter(torch.tensor(4.0))

        self.edge_msgs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(N_EDGE_TYPES)])
        self.state_to_node = nn.Linear(d_model, d_model)
        self.node_gru = nn.GRUCell(d_model, d_model)
        self.node_norm = nn.LayerNorm(d_model)

        self.attn_q = nn.Linear(d_model, d_model, bias=False)
        self.attn_k = nn.Linear(d_model, d_model, bias=False)
        self.state_mix = nn.Linear(d_model * 2, d_model)
        self.state_gru = nn.GRUCell(d_model, d_model)
        self.deficit_proj = nn.Linear(d_model, d_model)

        self.pull_head = nn.Linear(d_model * 2, 1)
        self.halt_head = nn.Linear(d_model * 2, 1)
        hd = max(16, d_model // 2)
        self.ep_lat_proj = nn.Sequential(nn.LayerNorm(d_model * 4), nn.Linear(d_model * 4, 32), nn.GELU(), nn.Dropout(0.25))
        self.ep_cov_proj = nn.Sequential(nn.LayerNorm(12), nn.Linear(12, 32), nn.GELU())
        self.ep_pos_proj = nn.Linear(3, 64)
        self.ep_nbr_proj = nn.Sequential(nn.Linear(64 * 3, 64), nn.GELU())
        self.ep_attn = nn.MultiheadAttention(64, num_heads=4, dropout=0.1, batch_first=True)
        self.ep_ctx_norm = nn.LayerNorm(64)
        self.ep_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.abs_lat_proj = nn.Sequential(nn.LayerNorm(d_model * 5), nn.Linear(d_model * 5, 32), nn.GELU(), nn.Dropout(0.30))
        self.abs_cov_proj = nn.Sequential(nn.LayerNorm(28), nn.Linear(28, 32), nn.GELU())
        self.abstain_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.root_compat = nn.Linear(d_model, d_model, bias=False)
        self.root_head = nn.Sequential(nn.Linear(d_model * 5 + 19, hd), nn.GELU(), nn.Dropout(0.20), nn.Linear(hd, 1))
        self.keep_head = nn.Sequential(nn.Linear(d_model * 3, hd), nn.GELU(), nn.Dropout(0.20), nn.Linear(hd, 1))
        self.graft_mem_head = nn.Sequential(nn.Linear(d_model * 3, hd), nn.GELU(), nn.Dropout(0.20), nn.Linear(hd, 1))
        self.graft_q_head = nn.Sequential(nn.Linear(d_model * 3, hd), nn.GELU(), nn.Dropout(0.20), nn.Linear(hd, 1))
        self.synth_gate = nn.Linear(d_model * 2, 1)
        self.synth_q_attn = nn.Linear(d_model * 3, 1)
        self.synth_m_attn = nn.Linear(d_model * 3, 1)
        self.synth_vec_proj = nn.Sequential(nn.Linear(d_model * 2, hd), nn.GELU(), nn.Linear(hd, self.usvs_dim))
        self.synth_pos_head = nn.Linear(d_model * 2, len(pos_vocab))

    def _sense_weights(
        self,
        cand_proj: torch.Tensor,
        cmask: torch.Tensor,
        coh: torch.Tensor,
        cross_max: torch.Tensor,
    ) -> torch.Tensor:
        n_tok, k_s, _ = cand_proj.shape
        rank_f = (
            1.0 / (torch.arange(k_s, device=cand_proj.device, dtype=torch.float32) + 1.0)
        ).view(1, k_s).expand(n_tok, -1)
        inv_cnt = (1.0 / cmask.sum(dim=1, keepdim=True).clamp(min=1.0)).expand(-1, k_s)
        c_small = self.sense_proj(cand_proj)
        ctx_f = self.sense_ctx_norm(torch.stack([rank_f, coh, cross_max, inv_cnt], dim=-1))
        logits = self.sense_scorer(torch.cat([c_small, ctx_f], dim=-1)).squeeze(-1) + self.sense_prior[:k_s].unsqueeze(0)
        logits = logits.masked_fill(cmask < 0.5, -1e9)
        return torch.softmax(logits, dim=1)

    def _encode_q(
        self,
        g: MindGraph,
        device: torch.device,
        q_proj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        unk_p = self.pos_vocab[UNK_TAG]
        unk_r = self.rel_vocab[UNK_TAG]
        qpos = torch.tensor([self.pos_vocab.get(p, unk_p) for p in g.q_pos], dtype=torch.long, device=device)
        qrel = torch.tensor([self.rel_vocab.get(r, unk_r) for r in g.q_rel], dtype=torch.long, device=device)
        qnm = torch.from_numpy(g.q_is_name).to(device).long()
        qunk = torch.from_numpy(g.q_is_unk).to(device).long()
        h = self.q_in(torch.cat([
            q_proj,
            self.pos_emb(qpos),
            self.rel_emb(qrel),
            self.kind_emb(qnm),
            self.unk_emb(qunk),
        ], dim=-1))
        n_q = h.shape[0]
        if n_q > 1 and len(g.q_edge_src) > 0:
            q_esrc_np = g.q_edge_src
            q_edst_np = g.q_edge_dst
            q_et_np = g.q_edge_type
            q_d_np = np.array(g.q_depths if len(g.q_depths) == n_q else [0] * n_q, dtype=np.int64)
            q_deg = torch.ones(n_q, 1, device=device)
            q_deg = q_deg.scatter_add(0, torch.from_numpy(q_edst_np).to(device).unsqueeze(-1), torch.ones(len(q_edst_np), 1, device=device))
            max_qd = int(q_d_np.max()) if n_q > 0 else 0
            up_q = q_et_np == EDGE_UP
            dn_q = q_et_np == EDGE_DOWN
            # Bottom-up sweep: compose modifiers into heads (no CUDA->CPU sync checks)
            for d in range(max_qd, 0, -1):
                m_np = up_q & (q_d_np[q_esrc_np] == d)
                if m_np.any():
                    buf = torch.zeros_like(h)
                    buf.index_add_(0, torch.from_numpy(q_edst_np[m_np]).to(device), self.q_up(h[torch.from_numpy(q_esrc_np[m_np]).to(device)]))
                    h = self.q_norm(self.q_gru(buf / q_deg, h))
            # Top-down sweep: propagate predicate intent back down to wh-slot
            for d in range(0, max_qd):
                m_np = dn_q & (q_d_np[q_esrc_np] == d)
                if m_np.any():
                    buf = torch.zeros_like(h)
                    buf.index_add_(0, torch.from_numpy(q_edst_np[m_np]).to(device), self.q_down(h[torch.from_numpy(q_esrc_np[m_np]).to(device)]))
                    h = self.q_norm(self.q_gru(buf / q_deg, h))
        w = torch.softmax(self.q_pool(h), dim=0)
        q_state = (w * h).sum(dim=0)
        if bool(g.q_is_unk.any()):
            q_unk = h[qunk > 0].mean(dim=0)
        else:
            q_unk = q_state
        return h, q_state, q_unk

    def _pool_episodes(
        self,
        h: torch.Tensor,
        ep_id: torch.Tensor,
        n_ep: int,
        root_idx_t: Optional[torch.Tensor],
        root_ep_t: Optional[torch.Tensor],
    ) -> torch.Tensor:
        device = h.device
        ep_sum = torch.zeros(n_ep, self.d_model, device=device)
        ep_cnt = torch.zeros(n_ep, 1, device=device)
        ep_sum.index_add_(0, ep_id, h)
        ep_cnt.index_add_(0, ep_id, torch.ones(h.shape[0], 1, device=device))
        ep_mean = ep_sum / ep_cnt.clamp(min=1.0)
        if root_idx_t is not None and root_ep_t is not None:
            ep_root = torch.zeros(n_ep, self.d_model, device=device)
            r_cnt = torch.zeros(n_ep, 1, device=device)
            ep_root.index_add_(0, root_ep_t, h[root_idx_t])
            r_cnt.index_add_(0, root_ep_t, torch.ones(root_idx_t.shape[0], 1, device=device))
            ep_root = torch.where(r_cnt > 0, ep_root / r_cnt.clamp(min=1.0), ep_mean)
        else:
            ep_root = ep_mean
        return torch.cat([ep_mean, ep_root], dim=-1)

    def _ep_q_coverage(
        self,
        h: torch.Tensor,
        ep_id: torch.Tensor,
        n_ep: int,
        s_usvs: torch.Tensor,
        name_eq: torch.Tensor,
        q_keys: torch.Tensor,
        sel_t: torch.Tensor,
        q_imp: torch.Tensor,
        q_mem_probs: torch.Tensor,
    ) -> torch.Tensor:
        device = h.device
        raw_m = (s_usvs + name_eq)[:, sel_t]
        hop_m = (torch.matmul(h, q_keys.T) / (self.d_model ** 0.5))[:, sel_t] * 0.25
        slot_m = q_mem_probs[sel_t].T
        n_qs = int(sel_t.shape[0])
        idx = ep_id.unsqueeze(1).expand(-1, n_qs)
        ep_raw = torch.zeros((n_ep, n_qs), device=device).scatter_reduce_(0, idx, raw_m, reduce="amax", include_self=False)
        ep_hop = torch.zeros((n_ep, n_qs), device=device).scatter_reduce_(0, idx, hop_m, reduce="amax", include_self=False)
        ep_slot = torch.zeros((n_ep, n_qs), device=device).index_add(0, ep_id, slot_m)
        return torch.stack([
            ep_raw.min(dim=1).values,
            ep_raw.mean(dim=1),
            ep_raw.max(dim=1).values,
            (ep_raw * q_imp.unsqueeze(0)).sum(dim=1),
            ep_hop.min(dim=1).values,
            ep_hop.mean(dim=1),
            ep_hop.max(dim=1).values,
            (ep_hop * q_imp.unsqueeze(0)).sum(dim=1),
            ep_slot.min(dim=1).values,
            ep_slot.mean(dim=1),
            ep_slot.max(dim=1).values,
            (ep_slot * q_imp.unsqueeze(0)).sum(dim=1),
        ], dim=-1)

    def _score_episodes(
        self,
        ep_repr: torch.Tensor,
        ep_cov: torch.Tensor,
        s_t: torch.Tensor,
        q_unk: torch.Tensor,
    ) -> torch.Tensor:
        n_ep = ep_repr.shape[0]
        device = ep_repr.device
        ep_lat = self.ep_lat_proj(torch.cat([
            ep_repr,
            s_t.unsqueeze(0).expand(n_ep, -1),
            q_unk.unsqueeze(0).expand(n_ep, -1),
        ], dim=-1))
        ep_c = self.ep_cov_proj(ep_cov)
        ep_h = torch.cat([ep_lat, ep_c], dim=-1)
        pos_f = torch.arange(n_ep, device=device, dtype=torch.float32) / float(max(1, n_ep - 1))
        inv_n = torch.full((n_ep,), 1.0 / float(max(1, n_ep)), device=device, dtype=torch.float32)
        ep_pos = self.ep_pos_proj(torch.stack([pos_f, 1.0 - pos_f, inv_n], dim=-1))
        ep_prev = torch.cat([ep_h[:1].new_zeros(1, ep_h.shape[1]), ep_h[:-1]], dim=0)
        ep_next = torch.cat([ep_h[1:], ep_h[:1].new_zeros(1, ep_h.shape[1])], dim=0)
        ep_h = ep_h + ep_pos + self.ep_nbr_proj(torch.cat([ep_prev, ep_h, ep_next], dim=-1))
        ep_seq = ep_h.unsqueeze(0)
        attn_out, _ = self.ep_attn(ep_seq, ep_seq, ep_seq, need_weights=False)
        ep_h = self.ep_ctx_norm(ep_h + attn_out.squeeze(0))
        return self.ep_head(ep_h).squeeze(-1)

    def _segment_log_softmax(self, logits: torch.Tensor, seg_id: torch.Tensor, n_seg: int) -> torch.Tensor:
        seg_max = torch.zeros(n_seg, device=logits.device).scatter_reduce_(
            0, seg_id, logits, reduce="amax", include_self=False
        )
        shifted = logits - seg_max[seg_id]
        seg_sum = torch.zeros(n_seg, device=logits.device).index_add(0, seg_id, torch.exp(shifted))
        return shifted - torch.log(seg_sum.clamp(min=1e-12))[seg_id]

    def forward(
        self,
        g: MindGraph,
        teacher_root_idx: Optional[int] = None,
        steps: Optional[int] = None,
        vec_table: Optional[torch.Tensor] = None,
        proj_table: Optional[torch.Tensor] = None,
        raw_table: Optional[torch.Tensor] = None,
        compute_synth_vec: bool = True,
    ) -> MindLoopOut:
        device = self.usvs_proj.weight.device
        tbl = None if proj_table is not None else (vec_table if vec_table is not None else g.vec_cache.table_tensor(device))
        raw_tbl = raw_table if raw_table is not None else tbl

        if g.q_cand_ids is not None and g.q_cand_mask is not None:
            q_cids = torch.from_numpy(g.q_cand_ids).to(device)
            q_cmask = torch.from_numpy(g.q_cand_mask).to(device)
        else:
            q_cids = torch.from_numpy(g.q_vec_ids).to(device).unsqueeze(1)
            q_cmask = torch.ones_like(q_cids, dtype=torch.float32)
        cand_proj_q = self.usvs_norm(proj_table[q_cids] if proj_table is not None else self.usvs_proj(tbl[q_cids]))
        n_q, k_q = int(q_cids.shape[0]), int(q_cids.shape[1])

        n_m = len(g.mem_nodes)
        if n_m == 0:
            with torch.no_grad():
                q_raw_c = raw_tbl[q_cids.to(raw_tbl.device)].to(device) if raw_tbl is not None else F.normalize(cand_proj_q, dim=-1)
                q_base = q_raw_c[:, 0, :]
                if n_q > 1:
                    q_loo = (q_base.sum(dim=0, keepdim=True) - q_base) / float(n_q - 1)
                    q_coh = (q_raw_c * q_loo.unsqueeze(1)).sum(dim=-1)
                else:
                    q_coh = torch.zeros(n_q, k_q, device=device)
                q_cross = torch.zeros_like(q_coh)
            w_q = self._sense_weights(cand_proj_q, q_cmask, q_coh, q_cross)
            q_proj = self.usvs_drop((w_q.unsqueeze(-1) * cand_proj_q).sum(dim=1))
            _hq, q_state, q_unk = self._encode_q(g, device, q_proj)
            z = torch.zeros(0, device=device)
            p_empty = self.pull_head(torch.cat([q_state, q_unk], dim=-1)).squeeze(-1)
            return MindLoopOut(
                root_logits=z,
                keep_logits=z,
                abstain_logit=torch.tensor(5.0, device=device),
                pull_logits=[p_empty],
                halt_logits=[],
                steps_run=0,
            )

        unk_p = self.pos_vocab[UNK_TAG]
        unk_r = self.rel_vocab[UNK_TAG]
        ep_id = torch.tensor(g.mem_tree_idx, dtype=torch.long, device=device)
        n_ep = max(len(g.stored), (max(g.mem_tree_idx) + 1) if g.mem_tree_idx else 1)
        if g.mem_cand_ids is not None and g.mem_cand_mask is not None:
            m_cids = torch.from_numpy(g.mem_cand_ids).to(device)
            m_cmask = torch.from_numpy(g.mem_cand_mask).to(device)
        else:
            m_cids = torch.from_numpy(g.mem_vec_ids).to(device).unsqueeze(1)
            m_cmask = torch.ones_like(m_cids, dtype=torch.float32)
        k_m = int(m_cids.shape[1])
        cand_proj_m = self.usvs_norm(proj_table[m_cids] if proj_table is not None else self.usvs_proj(tbl[m_cids]))

        with torch.no_grad():
            q_raw_c = raw_tbl[q_cids.to(raw_tbl.device)].to(device) if raw_tbl is not None else F.normalize(cand_proj_q, dim=-1)
            m_raw_c = raw_tbl[m_cids.to(raw_tbl.device)].to(device) if raw_tbl is not None else F.normalize(cand_proj_m, dim=-1)
            q_base = q_raw_c[:, 0, :]
            if n_q > 1:
                q_loo = (q_base.sum(dim=0, keepdim=True) - q_base) / float(n_q - 1)
                q_coh = (q_raw_c * q_loo.unsqueeze(1)).sum(dim=-1)
            else:
                q_coh = torch.zeros(n_q, k_q, device=device)
            m_base = m_raw_c[:, 0, :]
            ep_sum = torch.zeros(n_ep, m_base.shape[1], device=device).index_add(0, ep_id, m_base)
            ep_cnt = torch.zeros(n_ep, 1, device=device).index_add(0, ep_id, torch.ones(n_m, 1, device=device))
            m_den = (ep_cnt[ep_id] - 1.0).clamp(min=1.0)
            m_loo = torch.where(ep_cnt[ep_id] > 1.0, (ep_sum[ep_id] - m_base) / m_den, torch.zeros_like(m_base))
            m_coh = (m_raw_c * m_loo.unsqueeze(1)).sum(dim=-1)
            s_cand = torch.matmul(
                m_raw_c.reshape(n_m * k_m, -1),
                q_raw_c.reshape(n_q * k_q, -1).T,
            ).view(n_m, k_m, n_q, k_q)
            m_cross = (s_cand * q_cmask.view(1, 1, n_q, k_q)).amax(dim=(2, 3))
            q_cross = (s_cand * m_cmask.view(n_m, k_m, 1, 1)).amax(dim=(0, 1))

        w_q = self._sense_weights(cand_proj_q, q_cmask, q_coh, q_cross)
        w_m = self._sense_weights(cand_proj_m, m_cmask, m_coh, m_cross)
        q_proj = self.usvs_drop((w_q.unsqueeze(-1) * cand_proj_q).sum(dim=1))
        m_proj = self.usvs_drop((w_m.unsqueeze(-1) * cand_proj_m).sum(dim=1))
        h_q, q_state, q_unk = self._encode_q(g, device, q_proj)
        s_usvs = (w_m[:, :, None, None] * s_cand * w_q[None, None, :, :]).sum(dim=(1, 3))
        q_raw = (w_q.unsqueeze(-1) * q_raw_c).sum(dim=1) if (compute_synth_vec and raw_tbl is not None) else None
        m_raw = (w_m.unsqueeze(-1) * m_raw_c).sum(dim=1) if (compute_synth_vec and raw_tbl is not None) else None
        if g.q_nodes and any(qn.kind == KIND_NAME for qn in g.q_nodes) and any(mn.kind == KIND_NAME for mn in g.mem_nodes):
            name_eq = torch.tensor(
                [[1.0 if (mn.kind == KIND_NAME and qn.kind == KIND_NAME and mn.token == qn.token) else 0.0 for qn in g.q_nodes] for mn in g.mem_nodes],
                dtype=torch.float32,
                device=device,
            )
        else:
            name_eq = torch.zeros_like(s_usvs)

        q_unk_np = g.q_is_unk
        q_is_content_np = np.array(
            [1.0 if (qp in CONTENT_POS or qn.kind == KIND_NAME) else 0.0 for qp, qn in zip(g.q_pos, g.q_nodes)]
            if g.q_nodes else [1.0],
            dtype=np.float32,
        )
        q_cov_np = (1.0 - q_unk_np) * q_is_content_np
        if float(q_cov_np.sum()) <= 0.0:
            q_cov_np = 1.0 - q_unk_np
        if float(q_cov_np.sum()) <= 0.0:
            q_cov_np = np.ones_like(q_unk_np)
        sel_np = np.flatnonzero(q_cov_np > 0.5)
        if len(sel_np) == 0:
            sel_np = np.arange(len(q_cov_np), dtype=np.int64)
        sel_t = torch.from_numpy(sel_np).to(device)
        q_cov_mask = torch.from_numpy(q_cov_np).to(device)
        q_unk_f = torch.from_numpy(q_unk_np).to(device)
        n_sel = int(sel_t.shape[0])
        q_cov_in = torch.cat([
            h_q[sel_t],
            q_state.unsqueeze(0).expand(n_sel, -1),
            q_unk.unsqueeze(0).expand(n_sel, -1),
        ], dim=-1)
        q_imp = torch.softmax(self.q_cov_attn(q_cov_in).squeeze(-1), dim=0)

        s_non_unk = s_usvs * q_cov_mask.unsqueeze(0)
        mem_depths_np = np.array(g.mem_depths, dtype=np.int64)
        mem_depths = torch.from_numpy(mem_depths_np).to(device)
        root_src_np = np.flatnonzero(mem_depths_np == 0)
        root_idx_t = torch.from_numpy(root_src_np).to(device) if len(root_src_np) > 0 else None
        root_ep_t = ep_id[root_idx_t] if root_idx_t is not None else None
        sim_feats = torch.stack([
            s_non_unk.max(dim=1).values,
            s_non_unk.min(dim=1).values,
            s_non_unk.mean(dim=1),
            (s_usvs * q_unk_f.unsqueeze(0)).max(dim=1).values,
            name_eq.max(dim=1).values,
            1.0 / (mem_depths.float() + 1.0),
        ], dim=-1)

        mpos = torch.tensor([self.pos_vocab.get(p, unk_p) for p in g.mem_pos], dtype=torch.long, device=device)
        mrel = torch.tensor([self.rel_vocab.get(r, unk_r) for r in g.mem_rel], dtype=torch.long, device=device)
        mnm = torch.from_numpy(g.mem_is_name).to(device).long()
        mlay = torch.from_numpy(g.mem_layers).to(device).clamp(0, len(LAYERS))
        malign = sim_feats

        h = self.mem_in(torch.cat([
            m_proj,
            self.pos_emb(mpos),
            self.rel_emb(mrel),
            self.layer_emb(mlay),
            self.kind_emb(mnm),
            self.align_proj(malign),
        ], dim=-1))

        deg = torch.ones(n_m, 1, device=device)
        up_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        dn_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        bridge_pairs: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
        if len(g.edge_src) > 0:
            esrc_np = g.edge_src
            edst_np = g.edge_dst
            et_np = g.edge_type
            edst_t = torch.from_numpy(edst_np).to(device)
            deg = deg.scatter_add(0, edst_t.unsqueeze(-1), torch.ones(len(edst_np), 1, device=device))
            max_d = int(mem_depths_np.max()) if len(mem_depths_np) > 0 else 0
            up_all = et_np == EDGE_UP
            dn_all = et_np == EDGE_DOWN
            src_d = mem_depths_np[esrc_np]
            for d in range(max_d, 0, -1):
                m_np = up_all & (src_d == d)
                if m_np.any():
                    up_pairs.append((torch.from_numpy(esrc_np[m_np]).to(device), torch.from_numpy(edst_np[m_np]).to(device)))
            for d in range(0, max_d):
                m_np = dn_all & (src_d == d)
                if m_np.any():
                    dn_pairs.append((torch.from_numpy(esrc_np[m_np]).to(device), torch.from_numpy(edst_np[m_np]).to(device)))
            for et in (EDGE_REF_BRIDGE, EDGE_CONCEPT_BRIDGE, EDGE_COREF_BRIDGE, EDGE_NEXT_EP, EDGE_PREV_EP):
                m_np = et_np == et
                if m_np.any():
                    bridge_pairs.append((et, torch.from_numpy(esrc_np[m_np]).to(device), torch.from_numpy(edst_np[m_np]).to(device)))

        q_keys = self.q_key(h_q)
        s_t = q_state
        d_t = q_state
        n_steps = steps or self.max_hops
        pull_logits: List[torch.Tensor] = []
        halt_logits: List[torch.Tensor] = []
        step_root_logits: List[torch.Tensor] = []
        step_ep_logits: List[torch.Tensor] = []

        for step_i in range(n_steps):
            # 1. Bottom-up tree sweep: leaves -> parents -> episode roots (no CUDA->CPU sync checks)
            up_msg = self.edge_msgs[EDGE_UP](h)
            for us, ud in up_pairs:
                up_msg = up_msg.index_add(0, ud, up_msg[us] * 0.5)

            # 2. Cross-episode web bridges + exact USVS-3 question-slot cross-alignment
            br_msg = torch.zeros_like(h)
            for et, bs_t, bd_t in bridge_pairs:
                br_msg.index_add_(0, bd_t, self.edge_msgs[et](h[bs_t]))

            attn_mq = torch.matmul(h, q_keys.T) / (self.d_model ** 0.5) + self.usvs_attn_scale * s_usvs + self.name_attn_scale * name_eq
            attn_full = torch.cat([attn_mq, self.null_q_score.expand(n_m, 1)], dim=1)
            slot_ctx = self.slot_proj(torch.matmul(torch.softmax(attn_full, dim=1)[:, :-1], h_q))
            ctrl = self.state_to_node(d_t).unsqueeze(0)

            # 3. Top-down tree sweep: episode roots -> answer subtree leaves
            dn_msg = self.edge_msgs[EDGE_DOWN](h + 0.5 * (up_msg / deg) + slot_ctx + ctrl)
            for ds, dd in dn_pairs:
                dn_msg = dn_msg.index_add(0, dd, dn_msg[ds] * 0.5)

            # 4. Single node GRU update per hop + controller state update
            msg = (up_msg + br_msg + dn_msg) / deg + slot_ctx + ctrl
            h = self.node_norm(self.node_gru(msg, h))

            # 4. Controller global focus read + per-slot Q->M cross-read
            h_keys = self.attn_k(h)
            scores = (self.attn_q(s_t) @ h_keys.T) / (self.d_model ** 0.5)
            alpha = torch.softmax(scores, dim=0)
            read_t = (alpha.unsqueeze(-1) * h).sum(dim=0)
            q_mem_logits = (
                torch.matmul(q_keys, h_keys.T) / (self.d_model ** 0.5)
                + self.usvs_attn_scale * s_usvs.T
                + self.name_attn_scale * name_eq.T
            )
            q_mem_probs = torch.softmax(q_mem_logits, dim=1)
            q_read_slots = torch.matmul(q_mem_probs, h)
            slot_read_t = (q_imp.unsqueeze(-1) * q_read_slots[sel_t]).sum(dim=0)
            s_t = self.state_gru(self.state_mix(torch.cat([read_t, slot_read_t], dim=-1)), s_t)
            d_t = s_t - self.deficit_proj(read_t)

            # 5. Episode sequence + competition attention readout
            ep_repr = self._pool_episodes(h, ep_id, n_ep, root_idx_t, root_ep_t)
            ep_cov = self._ep_q_coverage(h, ep_id, n_ep, s_usvs, name_eq, q_keys, sel_t, q_imp, q_mem_probs)
            ep_logits_t = self._score_episodes(ep_repr, ep_cov, s_t, q_unk)
            step_ep_logits.append(ep_logits_t)

            sd = torch.cat([s_t, d_t], dim=-1)
            pull_logits.append(self.pull_head(sd).squeeze(-1))
            halt_logit = self.halt_head(sd).squeeze(-1)
            halt_logits.append(halt_logit)
            if steps is None and step_i + 1 >= 2 and torch.sigmoid(halt_logit).item() >= 0.5:
                break

        ep_logits = step_ep_logits[-1]
        sub_sum = h.clone()
        sub_cnt = torch.ones(n_m, 1, device=device)
        sub_align_max = malign.clone()
        for us, ud in up_pairs:
            sub_sum = sub_sum.index_add(0, ud, sub_sum[us])
            sub_cnt = sub_cnt.index_add(0, ud, sub_cnt[us])
            ud_exp = ud.unsqueeze(-1).expand(-1, malign.shape[1])
            sub_align_max = sub_align_max.scatter_reduce(0, ud_exp, sub_align_max[us], reduce="amax")
        h_sub = sub_sum / sub_cnt.clamp(min=1.0)

        s_broad = s_t.unsqueeze(0).expand(n_m, -1)
        u_broad = q_unk.unsqueeze(0).expand(n_m, -1)
        p_arr = [p if 0 <= p < n_m else i for i, p in enumerate(g.mem_parent)]
        has_parent = torch.tensor([1.0 if 0 <= p < n_m else 0.0 for p in g.mem_parent], dtype=torch.float32, device=device).unsqueeze(-1)
        p_idx = torch.tensor(p_arr, dtype=torch.long, device=device)
        h_parent = h[p_idx] * has_parent
        malign_parent = malign[p_idx] * has_parent
        is_root_f = 1.0 - has_parent
        h_qcompat = h * self.root_compat(u_broad)
        node_ctx = torch.cat([
            h, h_sub, h_parent, h_qcompat, s_broad,
            malign, sub_align_max, malign_parent, is_root_f,
        ], dim=-1)
        ep_logp = F.log_softmax(ep_logits, dim=0)
        raw_root = self.root_head(node_ctx).squeeze(-1)
        root_logits = self._segment_log_softmax(raw_root, ep_id, n_ep) + ep_logp[ep_id]
        step_root_logits.append(root_logits)

        h_max = h.max(dim=0).values
        h_mean = h.mean(dim=0)
        ep_max = ep_repr.max(dim=0).values
        m_max_align = malign.max(dim=0).values
        m_min_align = malign.min(dim=0).values
        cov_max = ep_cov[:, :8].max(dim=0).values
        cov_min = ep_cov[:, :8].min(dim=0).values
        abs_lat = self.abs_lat_proj(torch.cat([s_t, h_max, h_mean, ep_max], dim=-1))
        abs_c = self.abs_cov_proj(torch.cat([m_max_align, m_min_align, cov_max, cov_min], dim=-1))
        abstain_logit = self.abstain_head(torch.cat([abs_lat, abs_c], dim=-1)).squeeze(-1)

        if teacher_root_idx is not None and 0 <= teacher_root_idx < n_m:
            root_ctx = h[teacher_root_idx]
        else:
            rw = torch.softmax(root_logits, dim=0)
            root_ctx = (rw.unsqueeze(-1) * h).sum(dim=0)
        s_broad = s_t.unsqueeze(0).expand(n_m, -1)
        rc_broad = root_ctx.unsqueeze(0).expand(n_m, -1)
        keep_logits = self.keep_head(torch.cat([h, rc_broad, s_broad], dim=-1)).squeeze(-1)
        graft_mem_logits = self.graft_mem_head(torch.cat([h, rc_broad, s_broad], dim=-1)).squeeze(-1)
        graft_q_logits = self.graft_q_head(torch.cat([
            h_q,
            root_ctx.unsqueeze(0).expand(n_q, -1),
            s_t.unsqueeze(0).expand(n_q, -1),
        ], dim=-1)).squeeze(-1)

        synth_ctx = torch.cat([s_t, h_max], dim=-1)
        synth_gate = self.synth_gate(synth_ctx).squeeze(-1)
        synth_pos_logits = self.synth_pos_head(synth_ctx)
        synth_vec: Optional[torch.Tensor] = None
        if compute_synth_vec:
            delta = self.synth_vec_proj(synth_ctx) @ self.usvs_proj.weight
            if m_raw is not None and q_raw is not None:
                aq = torch.softmax(self.synth_q_attn(torch.cat([h_q, synth_ctx.unsqueeze(0).expand(h_q.shape[0], -1)], dim=-1)).squeeze(-1), dim=0)
                am = torch.softmax(self.synth_m_attn(torch.cat([h, synth_ctx.unsqueeze(0).expand(n_m, -1)], dim=-1)).squeeze(-1), dim=0)
                synth_vec = (aq @ q_raw) + (am @ m_raw) + delta
            else:
                synth_vec = delta

        return MindLoopOut(
            root_logits=root_logits,
            keep_logits=keep_logits,
            abstain_logit=abstain_logit,
            pull_logits=pull_logits,
            halt_logits=halt_logits,
            steps_run=len(halt_logits),
            ep_logits=ep_logits,
            step_root_logits=step_root_logits,
            step_ep_logits=step_ep_logits,
            synth_gate=synth_gate,
            synth_vec=synth_vec,
            synth_pos_logits=synth_pos_logits,
            graft_mem_logits=graft_mem_logits,
            graft_q_logits=graft_q_logits,
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": {
                "d_axes": self.d_axes,
                "pos_vocab": self.pos_vocab,
                "rel_vocab": self.rel_vocab,
                "d_model": self.d_model,
                "score": self.max_hops,  # max_hops stored cleanly via allowed key
            },
            "model_state": self.state_dict(),
        }, str(p))

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "MindLoopNet":
        ckpt = torch.load(str(path), map_location=device)
        cfg = ckpt["config"]
        net = cls(
            d_axes=int(cfg["d_axes"]),
            pos_vocab=cfg["pos_vocab"],
            rel_vocab=cfg["rel_vocab"],
            d_model=int(cfg.get("d_model", 128)),
            max_hops=int(cfg.get("score", 4)),
        ).to(device)
        net.load_state_dict(ckpt["model_state"])
        net.eval()
        return net


class Mind:
    """Cognitive facade owning ``Reader`` -> layered ``Memory`` -> ``MindLoopNet`` -> ``Decoder``."""

    def __init__(
        self,
        reader: Optional[Reader] = None,
        memory: Optional[Memory] = None,
        decoder=None,
        cache_path: Optional[str] = None,
        ckpt_path: Optional[str | Path] = DEFAULT_MIND_CKPT,
        fact_bank_path: Optional[str | Path] = DEFAULT_FACT_BANK,
        use_model: bool = True,
        abstain_threshold: float = 0.5,
        trust_fact_ingest: bool = False,
    ):
        self.reader = reader or Reader(cache_path=cache_path)
        self.memory = memory or Memory(trust_fact_ingest=trust_fact_ingest)
        self.decoder = decoder
        self.abstain_threshold = abstain_threshold
        self.last_trace: Optional[dict] = None
        self._sw: Optional[np.ndarray] = None
        self._vec_cache: Optional[UsvsVecCache] = None
        self._fact_bank_path: Optional[Path] = Path(fact_bank_path) if fact_bank_path is not None else None
        self._fact_bank: Optional[FactBank] = None
        self.net: Optional[MindLoopNet] = None
        if use_model and ckpt_path is not None and Path(ckpt_path).exists():
            self.net = MindLoopNet.load(ckpt_path)

    @property
    def fact_bank(self) -> Optional[FactBank]:
        if self._fact_bank is None and self._fact_bank_path is not None and self._fact_bank_path.exists():
            self._fact_bank = FactBank.load(self._fact_bank_path, self.memory.usvs, self._sqrt_idf())
        return self._fact_bank

    def _sqrt_idf(self) -> np.ndarray:
        if self._sw is None:
            self._sw = np.sqrt(axis_weights(self.memory.usvs)).astype(np.float32)
        return self._sw

    def _cache(self) -> UsvsVecCache:
        if self._vec_cache is None:
            self._vec_cache = UsvsVecCache(self.memory.usvs, self._sqrt_idf())
        return self._vec_cache

    # -- minimal memory primitives exposed cleanly through Mind --------------
    def set_trust_facts(self, enabled: bool) -> None:
        self.memory.set_trust_facts(enabled)

    def teach(self, text_or_sentences, layer: str = LAYER_CURRENT, source=None) -> dict:
        sents = (
            split_sentences(text_or_sentences)
            if isinstance(text_or_sentences, str)
            else list(text_or_sentences)
        )
        counts = {"sentences": 0, "trees": 0, "parser": 0, "encoder": 0, "none": 0}
        for i, s in enumerate(sents):
            rr = self.reader.read(s, i)
            counts["sentences"] += 1
            counts[rr.source if rr.source in counts else "none"] += 1
            if rr.tree is not None:
                self.memory.store(
                    rr.tree,
                    layer,
                    {"source": source, "sentence_index": i, "reader": rr.source},
                )
                counts["trees"] += 1
        return counts

    def pull(self, query_or_nid, from_layer: Optional[str] = None, to_layer: str = LAYER_CURRENT, k: int = 3) -> List[int]:
        return self.memory.pull(query_or_nid, from_layer=from_layer, to_layer=to_layer, k=k)

    def decouple(self, nid: int) -> bool:
        return self.memory.decouple(nid)

    def promote(self, nid: int, to_layer: Optional[str] = None, keep_soft_copy: bool = True) -> Optional[int]:
        return self.memory.promote(nid, to_layer=to_layer, keep_soft_copy=keep_soft_copy)

    def demote(self, nid: int, to_layer: Optional[str] = None) -> bool:
        return self.memory.demote(nid, to_layer=to_layer)

    def sleep(self) -> int:
        """Phase-1 offline hook: consolidate ``current`` into ``long_term`` cleanly."""
        return self.memory.consolidate(LAYER_CURRENT, LAYER_LONG)

    def forget(self, layer: Optional[str] = None) -> None:
        self.memory.clear(layer)

    def dump(self) -> str:
        return self.memory.dump()

    def _realize_tree(self, working_tree: Tree) -> Optional[str]:
        if self.decoder is not None:
            res = self.decoder.decode_tree(working_tree, preserve_tokens=False)
            return res.text or None
        return _subtree_tokens_in_order(working_tree.root)

    def _gather_working_episodes(
        self, q_tree: Tree, layers: Optional[Sequence[str]],
    ) -> List[Stored]:
        """Collect working episodes: respect explicit ``layers``, else read active ``current`` layer."""
        if layers is not None:
            allowed = set(layers)
            pool = [st for st in self.memory.trees(None) if st.layer in allowed]
        else:
            pool = self.memory.trees(LAYER_CURRENT)
        if len(pool) <= 24:
            return pool
        ranked = self.memory.similar(q_tree, k=20, layers=[st.layer for st in pool] if layers is not None else [LAYER_CURRENT])
        keep_ids = {st.nid for st, _ in ranked}
        for st in pool:
            if len(keep_ids) >= 24:
                break
            if any(ref in st.referents for ref in {n.token for n in _nodes(q_tree) if n.kind == KIND_NAME}):
                keep_ids.add(st.nid)
        return [st for st in pool if st.nid in keep_ids]

    @torch.no_grad()
    def ask(
        self,
        question: str,
        options=None,  # unused by contract: Mind never peeks at MC options
        layers: Optional[Sequence[str]] = None,
        max_hops: int = 4,
    ) -> Answer:
        """Reason over Memory via ``MindLoopNet`` and realize via ``NaomiDecoder``."""
        del options, max_hops
        if self.net is None:
            raise RuntimeError("MindLoopNet missing: heuristic fallback removed")
        rr = self.reader.read_question(question)
        has_any_mem = bool(self.memory.trees(None))
        if rr.tree is None or not has_any_mem:
            self.last_trace = {
                "question": question,
                "stated": False,
                "text": None,
                "candidates_considered": 0,
                "top": [],
                "facts": [],
                "steps": 0,
            }
            return Answer(text=None, stated=False, trace=[json.dumps(self.last_trace)])

        episodes = self._gather_working_episodes(rr.tree, layers)
        if not episodes and (layers is not None or not any(len(self.memory.trees(L)) > 0 for L in LAYERS if L != LAYER_CURRENT)):
            self.last_trace = {
                "question": question,
                "stated": False,
                "text": None,
                "candidates_considered": 0,
                "top": [],
                "facts": [],
                "steps": 1,
            }
            return Answer(text=None, stated=False, trace=[json.dumps(self.last_trace)])

        graph = build_mind_graph(episodes, rr.tree, self.memory.usvs, self._sqrt_idf(), vec_cache=self._cache())
        out = self.net(graph, steps=None)
        steps_run = int(out.steps_run)
        pull_sig = float(torch.sigmoid(out.pull_logits[0]).item()) if out.pull_logits else 0.0
        synth_sig = float(torch.sigmoid(out.synth_gate).item()) if out.synth_gate is not None else 0.0
        has_upper = any(len(self.memory.trees(L)) > 0 for L in LAYERS if L != LAYER_CURRENT)
        if layers is None and (pull_sig >= 0.5 or synth_sig >= 0.55):
            changed = False
            before_n = len(episodes)
            if pull_sig >= 0.5 and has_upper:
                self.memory.pull(rr.tree, to_layer=LAYER_CURRENT, k=10)
                episodes = self._gather_working_episodes(rr.tree, None)
                changed = len(episodes) != before_n
            if self.fact_bank is not None:
                fact_eps = self.fact_bank.retrieve(episodes, rr.tree, self.memory.usvs, self._sqrt_idf(), k=2)
                if fact_eps:
                    episodes = list(episodes) + fact_eps
                    changed = True
            if changed:
                graph = build_mind_graph(episodes, rr.tree, self.memory.usvs, self._sqrt_idf(), vec_cache=self._cache())
                out = self.net(graph, steps=None)
                steps_run = int(out.steps_run)

        abstain_p = float(torch.sigmoid(out.abstain_logit).item())
        root_probs = torch.softmax(out.root_logits, dim=0) if len(graph.mem_nodes) > 0 else torch.zeros(0)
        best_idx = int(torch.argmax(root_probs).item()) if len(root_probs) > 0 else None
        keep_probs = torch.sigmoid(out.keep_logits).tolist() if len(graph.mem_nodes) > 0 else []
        graft_mem_probs = torch.sigmoid(out.graft_mem_logits).tolist() if out.graft_mem_logits is not None and len(graph.mem_nodes) > 0 else None
        graft_q_probs = torch.sigmoid(out.graft_q_logits).tolist() if out.graft_q_logits is not None and len(graph.q_nodes) > 0 else None
        score_val = float(1.0 - abstain_p)
        stated = (abstain_p < self.abstain_threshold) and (best_idx is not None)
        use_synth = (
            stated
            and self.decoder is not None
            and out.synth_gate is not None
            and out.synth_vec is not None
            and out.synth_pos_logits is not None
            and float(torch.sigmoid(out.synth_gate).item()) >= 0.55
        )

        ans_text: Optional[str] = None
        support: Optional[Tree] = None
        fact_entry: List[dict] = []
        if stated and best_idx is not None:
            st = graph.stored[graph.mem_tree_idx[best_idx]]
            if st.parent_nid is not None and st.layer != LAYER_FACT:
                self.memory.decouple(st.nid)
            if use_synth:
                inv_pos = {v: k for k, v in self.net.pos_vocab.items() if k != UNK_TAG}
                pred_pos = inv_pos.get(int(torch.argmax(out.synth_pos_logits).item()), POS_NOUN)
                s_vec = out.synth_vec.detach().cpu().numpy().astype(np.float32)
                excl = [
                    sid
                    for qn in graph.q_nodes
                    if not _is_fn(qn)
                    for sid in ([qn.sense] if qn.sense else qn.senses[:2])
                    if sid
                ]
                synth_root = Node(
                    rel=REL_ROOT,
                    token="",
                    token_index=0,
                    lemma="",
                    pos=pred_pos,
                    kind=KIND_WORD,
                    senses=[],
                    sense=None,
                )
                _graft_question_nodes(synth_root, graph, graft_q_probs)
                support = Tree(sentence="", root=synth_root, source=st.tree.source)
                res = self.decoder.decode_tree(
                    support,
                    preserve_tokens=False,
                    node_vectors={id(synth_root): s_vec},
                    exclude_senses=excl,
                )
                ans_text = res.text or None
            else:
                support = assemble_working_tree(
                    graph,
                    best_idx,
                    keep_probs,
                    graft_mem_probs=graft_mem_probs,
                    graft_q_probs=graft_q_probs,
                )
                ans_text = self._realize_tree(support)
            fact_entry = [{"sentence": st.tree.sentence, "layer": st.layer}]

        self.last_trace = {
            "question": question,
            "stated": stated,
            "text": ans_text,
            "candidates_considered": len(episodes),
            "top": [{"score": round(score_val, 4), "layer": st.layer, "text": st.tree.sentence} for st in episodes[:3]],
            "facts": fact_entry,
            "steps": steps_run,
        }
        return Answer(
            text=ans_text,
            stated=stated,
            support=support,
            score=float(max(0.0, score_val)),
            trace=[json.dumps(self.last_trace)],
        )
