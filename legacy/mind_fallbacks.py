"""Archived heuristic fallbacks and hand-crafted alignment features removed from naomi.mind.

Kept strictly for historical reference / ablation comparison — NOT imported by live NAOMI.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from naomi.types import KIND_NAME, REL_ROOT, REL_UNATTACHED, Node

STRUCT_KEEP_RELS = ("COORDINATION", "PREPOSITION", "COMPLEMENT", "OBJECT", "APPOSITION")
OP_FOLD_RELS = ("SPECIFICATION", "MODIFICATION", "DESCRIPTION")


def legacy_sim_matrix(
    vec_cache,
    q_nodes: Sequence[Node],
    q_rids: Sequence[int],
    ep_nodes: Sequence[Node],
    ep_rids: Sequence[int],
    is_fn_fn,
) -> np.ndarray:
    """Discrete 1.0/0.80/-1.0 thresholded similarity matrix previously used for mem_align."""
    nq, ne = len(q_nodes), len(ep_nodes)
    if nq == 0 or ne == 0:
        return np.zeros((ne, nq), dtype=np.float32)
    mat = (vec_cache.vectors(ep_rids) @ vec_cache.vectors(q_rids).T).astype(np.float32)
    for ei, cn in enumerate(ep_nodes):
        cn_fn = is_fn_fn(cn)
        ca = [cn.sense] if cn.sense else list(cn.senses[:2])
        for qi, qn in enumerate(q_nodes):
            if qn.kind == KIND_NAME or cn.kind == KIND_NAME:
                mat[ei, qi] = (1.0 if qn.token == cn.token else -1.0) if (qn.kind == KIND_NAME and cn.kind == KIND_NAME) else 0.0
                continue
            if is_fn_fn(qn) != cn_fn:
                mat[ei, qi] = 0.0
                continue
            qa = [qn.sense] if qn.sense else list(qn.senses)
            if not qa or not ca:
                mat[ei, qi] = 1.0 if qn.lemma == cn.lemma else 0.0
                continue
            if set(qa) & set(ca):
                mat[ei, qi] = 1.0
                continue
            if set(qa[:2]) & set(cn.senses):
                mat[ei, qi] = 0.80
                continue
            if vec_cache.is_opposite(qa, ca):
                mat[ei, qi] = -1.0
                continue
            if ep_rids[ei] == 0 or q_rids[qi] == 0:
                mat[ei, qi] = 1.0 if qn.lemma == cn.lemma else 0.0
    return mat


def legacy_baseline_pick(graph, max_hops: int, q_refs: set, has_unk: bool, is_fn_fn) -> Tuple[Optional[int], List[float], float, bool]:
    """Archived zero-parameter heuristic fallback scorer."""
    if not graph.mem_nodes:
        return None, [], 0.0, True

    ep_act = np.where(graph.mem_align[:, 4] > 0.5, 0.0, 0.55 * graph.mem_align[:, 5] + 0.35 * graph.mem_align[:, 6])
    act = ep_act.copy()
    bridge_entry = np.zeros(len(graph.mem_nodes), dtype=np.float32)
    for _ in range(max(4, max_hops * 3)):
        nxt = act.copy()
        if len(graph.edge_src) > 0:
            for s, d, t in zip(graph.edge_src, graph.edge_dst, graph.edge_type):
                if graph.mem_align[d, 4] > 0.5:
                    continue
                is_br = t in (2, 3, 4)
                w = 0.96 if t in (2, 4) else (0.75 if t == 3 else 0.90)
                cand_v = w * act[s]
                if cand_v > nxt[d]:
                    nxt[d] = cand_v
                    if is_br and cand_v > ep_act[d] + 0.05:
                        bridge_entry[d] = 1.0
        act = nxt

    mem_tokens = {mn.token for mn in graph.mem_nodes}
    for qn, q_vid, qunk in zip(graph.q_nodes, graph.q_vec_ids, graph.q_is_unk):
        if float(qunk) >= 0.5 or is_fn_fn(qn):
            continue
        if qn.kind == KIND_NAME and qn.token not in mem_tokens:
            return None, [0.0] * len(graph.mem_nodes), 0.0, True

    scores = np.full(len(graph.mem_nodes), -1.0, dtype=np.float32)
    ep_head_match = np.zeros(len(graph.stored), dtype=np.float32)
    for i in range(len(graph.mem_nodes)):
        ti = graph.mem_tree_idx[i]
        if graph.mem_align[i, 1] >= 0.35 or (graph.mem_nodes[i].rel == REL_ROOT and graph.mem_align[i, 0] >= 0.35):
            ep_head_match[ti] = 1.0

    for i, node in enumerate(graph.mem_nodes):
        if node.rel == REL_UNATTACHED or graph.mem_align[i, 4] > 0.5:
            continue
        ti = graph.mem_tree_idx[i]
        support = float(act[i]) + 0.35 * float(ep_head_match[ti])
        if support < 0.22:
            continue
        q_match = max(0.0, float(graph.mem_align[i, 0]))
        if has_unk and (q_match >= 0.45 or bridge_entry[i] > 0.5):
            continue
        is_fn = is_fn_fn(node)
        novelty = max(0.0, 1.0 - q_match) if has_unk else q_match
        head_match = float(graph.mem_align[i, 1] >= 0.35)
        root_penalty = -0.35 if (has_unk and node.rel == REL_ROOT and not head_match) else 0.0
        rel_bonus = 0.25 * graph.mem_align[i, 2] + 0.35 * head_match
        has_kids = 0.12 if (graph.mem_children[i] and not is_fn and node.rel != REL_ROOT) else 0.0
        arg_bonus = 0.12 if (has_unk and node.rel != REL_ROOT and (node.kind == KIND_NAME or not is_fn)) else 0.0
        depth_bias = 0.08 * graph.mem_align[i, 7]
        scores[i] = support + 0.25 * novelty + rel_bonus + has_kids + arg_bonus + depth_bias + root_penalty - (0.35 if is_fn else 0.0)

    best_idx = int(np.argmax(scores))
    best_sc = float(scores[best_idx])
    if best_sc < 0.35:
        return None, [0.0] * len(graph.mem_nodes), max(0.0, best_sc), True
    keep = [1.0 if graph.mem_align[j, 4] < 0.5 else 0.0 for j in range(len(graph.mem_nodes))]
    return best_idx, keep, min(1.0, best_sc), False
