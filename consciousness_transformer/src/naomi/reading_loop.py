"""Unranked USVS-reading deliberation loop (pure USVS graphs, zero token or score leaks)."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .encoder import ReadingBundle, USVSGraph, USVSNode, USVSReading
from .score import axis_weights
from .tree import walk
from .types import REL_ROOT, Answer, Node, Tree


def _norm_vec(v: Optional[np.ndarray]) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v)) if v is not None else 0.0
    return (v / n).astype(np.float32) if n > 1e-12 else None


def _sparse_to_dense(coords: Tuple[Tuple[int, float], ...], sw: Optional[np.ndarray], dim: Optional[int] = None) -> np.ndarray:
    n = len(sw) if sw is not None else int(dim or 0)
    v = np.zeros(n, dtype=np.float32)
    for idx, val in coords:
        v[idx] = val * (sw[idx] if sw is not None else 1.0)
    normed = _norm_vec(v)
    return normed if normed is not None else v


def _node_dense_map(graph: USVSGraph, sw: Optional[np.ndarray], dim: Optional[int] = None) -> Dict[int, np.ndarray]:
    return {n.id: _sparse_to_dense(n.coords, sw, dim) for n in graph.nodes}


def _node_dense_opts(
    graph: USVSGraph,
    sw: Optional[np.ndarray],
    dim: Optional[int] = None,
    active_opts: Optional[Dict[int, List[int]]] = None,
) -> Dict[int, np.ndarray]:
    n_dim = len(sw) if sw is not None else int(dim or 0)
    out: Dict[int, np.ndarray] = {}
    for n in graph.nodes:
        opts = n.coord_options or ((n.coords,) if n.coords else ())
        if active_opts and n.id in active_opts:
            idxs = [k for k in active_opts[n.id] if 0 <= k < len(opts)]
            opts = tuple(opts[k] for k in idxs) if idxs else opts
        if not opts:
            out[n.id] = np.zeros((1, n_dim), dtype=np.float32)
        else:
            out[n.id] = np.stack([_sparse_to_dense(c, sw, dim) for c in opts], axis=0)
    return out


def _pair_max_sim(ma: np.ndarray, mb: np.ndarray) -> float:
    if ma.size == 0 or mb.size == 0:
        return 0.0
    return float(np.max(ma @ mb.T))


def _edges_by_parent(graph: USVSGraph) -> Dict[int, List[Tuple[str, int]]]:
    out: Dict[int, List[Tuple[str, int]]] = {}
    for p, rel, c in graph.edges:
        out.setdefault(p, []).append((rel, c))
    return out


def _parent_of(graph: USVSGraph) -> Dict[int, Tuple[int, str]]:
    return {c: (p, rel) for p, rel, c in graph.edges}


@dataclass
class SentenceSlot:
    """Stored unranked USVS readings for one passage sentence."""
    readings: Tuple[USVSReading, ...]
    graphs: Tuple[USVSGraph, ...]
    active: List[int] = field(default_factory=list)
    active_opts: List[Dict[int, List[int]]] = field(default_factory=list)


class ReadingLoop:
    """Deliberates over unranked USVSGraph readings using passage-to-passage USVS coherence."""

    def __init__(self, usvs=None):
        if usvs is None:
            from .reader import _sense_space
            usvs = _sense_space()
        self.usvs = usvs
        try:
            self.sw = np.sqrt(axis_weights(usvs)).astype(np.float32)
        except AttributeError:
            self.sw = np.ones(len(usvs.axes), dtype=np.float32)
        self._ax = getattr(usvs, "_axis_index", None) or {a: i for i, a in enumerate(usvs.axes)}
        self._ax_unknown = self._ax.get("UNKNOWN")
        self._ax_someone = self._ax.get("SOMEONE")
        self._ax_something = self._ax.get("SOMETHING")
        self._ax_mine = self._ax.get("MINE")
        self._verb_axes = frozenset(i for a, i in self._ax.items() if a.startswith("lex:verb."))
        self.slots: List[SentenceSlot] = []

    def clear(self) -> None:
        self.slots.clear()

    def observe(self, bundle: ReadingBundle) -> int:
        src = bundle.packed or bundle.readings
        readings = tuple(src)
        graphs = tuple(r.to_usvs_graph(self.usvs) for r in readings)
        init_opts = [
            {n.id: list(range(len(n.coord_options or ((n.coords,) if n.coords else ()))))
             for n in g.nodes}
            for g in graphs
        ]
        slot = SentenceSlot(readings=readings, graphs=graphs, active=list(range(len(readings))), active_opts=init_opts)
        self.slots.append(slot)
        # Re-open ambiguity across all stored slots whenever new passage context arrives
        for s in self.slots:
            s.active = list(range(len(s.readings)))
            s.active_opts = [
                {n.id: list(range(len(n.coord_options or ((n.coords,) if n.coords else ()))))
                 for n in g.nodes}
                for g in s.graphs
            ]
        return len(self.slots) - 1

    def evidence_digest(self) -> str:
        """Cryptographic digest of stored USVS evidence + active reading sets (question-independent)."""
        h = hashlib.sha256()
        for s in self.slots:
            h.update(repr(s.active).encode("utf-8"))
            h.update(repr(s.active_opts).encode("utf-8"))
            for g in s.graphs:
                h.update(repr(g).encode("utf-8"))
        return h.hexdigest()

    def _is_unknown(self, node: USVSNode) -> bool:
        return any(idx == self._ax_unknown and val > 0.0 for idx, val in node.coords)

    def _has_axis(self, node: USVSNode, ax_id: Optional[int]) -> bool:
        return ax_id is not None and any(idx == ax_id and val > 0.0 for idx, val in node.coords)

    def _effective_pairs(self, graph: USVSGraph) -> List[Tuple[int, int]]:
        """Direct content edges, collapsing intermediate prepositional heads (A -> MOD -> ADP -> PREP -> B)."""
        by_id = {n.id: n for n in graph.nodes}
        kids = _edges_by_parent(graph)
        pairs: List[Tuple[int, int]] = []
        for p, rel, c in graph.edges:
            if p not in by_id or c not in by_id:
                continue
            if rel == "MODIFICATION" and len(by_id[c].coords) <= 4:
                for grel, gc in kids.get(c, []):
                    if grel == "PREPOSITION" and gc in by_id:
                        pairs.append((p, gc))
            elif len(by_id[p].coords) > 4 and len(by_id[c].coords) > 4:
                pairs.append((p, c))
        return pairs

    def _cross_graph_coherence(
        self,
        ga: USVSGraph,
        gb: USVSGraph,
        opts_a: Optional[Dict[int, List[int]]] = None,
        opts_b: Optional[Dict[int, List[int]]] = None,
        include_harmony: bool = True,
    ) -> float:
        """DP USVS node + effective edge-pair coherence over factored node sense options."""
        da = _node_dense_opts(ga, self.sw, active_opts=opts_a)
        db = _node_dense_opts(gb, self.sw, active_opts=opts_b)
        total = 0.0
        for na in ga.nodes:
            va = da[na.id]
            if float(np.linalg.norm(va)) < 1e-8 or self._is_unknown(na):
                continue
            is_func = na.role in ("DESCRIPTION", "COORDINATION", "SUBORDINATION", "MODIFICATION") and len(na.coords) <= 4
            node_sum = 0.0
            for nb in gb.nodes:
                vb = db[nb.id]
                if float(np.linalg.norm(vb)) < 1e-8 or self._is_unknown(nb):
                    continue
                sim = _pair_max_sim(va, vb)
                if self._has_axis(na, self._ax_someone) and self._has_axis(nb, self._ax_someone):
                    a_mine = self._has_axis(na, self._ax_mine)
                    b_mine = self._has_axis(nb, self._ax_mine)
                    if a_mine != b_mine and nb.role == "SUBJECT" and na.role == "INDIRECT_OBJECT":
                        sim *= 1.15
                if is_func and len(nb.coords) <= 4:
                    sim *= 0.25
                if sim > 0.08:
                    node_sum += sim
            total += node_sum

        # Effective edge-pair structural-semantic coherence (resolves PP attachment & argument roles)
        pa = self._effective_pairs(ga)
        pb = self._effective_pairs(gb)
        for a1, a2 in pa:
            best_pair = 0.0
            for b1, b2 in pb:
                ps = _pair_max_sim(da[a1], db[b1]) * _pair_max_sim(da[a2], db[b2])
                if ps > best_pair:
                    best_pair = ps
            if best_pair > 0.02:
                total += 2.5 * best_pair

        if not include_harmony:
            return total

        # Weight candidate coherence by continuation reading's own internal semantic harmony
        harm_b = sum(max(0.0, _pair_max_sim(db[b1], db[b2])) for b1, b2 in pb)
        harm_a = sum(max(0.0, _pair_max_sim(da[a1], da[a2])) for a1, a2 in pa)
        return total + 0.6 * harm_b + 0.4 * harm_a

    def deliberate(self, margin: float = 0.05) -> List[List[int]]:
        """Score stored unranked readings and prune factored node sense options via USVS coherence."""
        if len(self.slots) <= 1:
            for s in self.slots:
                s.active = list(range(len(s.readings)))
            return [list(s.active) for s in self.slots]

        updated: List[List[int]] = []
        for idx, slot in enumerate(self.slots):
            other_pairs = [
                (g, s.active_opts[rj] if rj < len(s.active_opts) else None)
                for j, s in enumerate(self.slots)
                if j != idx
                for rj, g in enumerate(s.graphs)
            ]
            if not other_pairs or not slot.graphs:
                slot.active = list(range(len(slot.readings)))
                updated.append(list(slot.active))
                continue
            scores = []
            for ri, gi in enumerate(slot.graphs):
                oa = slot.active_opts[ri] if ri < len(slot.active_opts) else None
                best = max(self._cross_graph_coherence(gi, go, oa, ob) for go, ob in other_pairs)
                scores.append(best)
            top = max(scores)
            slot.active = [k for k, sc in enumerate(scores) if sc >= top - margin]

            # Prune per-node sense options on active readings via pure cross-graph coherence (no self-harmony bias)
            for ri in slot.active:
                ga = slot.graphs[ri]
                oa = slot.active_opts[ri]
                for na in ga.nodes:
                    cur_opts = oa.get(na.id, [])
                    if len(cur_opts) <= 1 or self._is_unknown(na):
                        continue
                    oa_trial = dict(oa)
                    opt_scores = []
                    for oi in cur_opts:
                        oa_trial[na.id] = [oi]
                        sc_o = max(
                            self._cross_graph_coherence(ga, go, oa_trial, ob, include_harmony=False)
                            for go, ob in other_pairs
                        )
                        opt_scores.append(sc_o)
                    best_node_sc = max(opt_scores)
                    kept_opts = [oi for oi, sc in zip(cur_opts, opt_scores) if sc >= best_node_sc - margin]
                    if kept_opts and len(kept_opts) < len(cur_opts):
                        oa[na.id] = kept_opts
            updated.append(list(slot.active))
        return updated

    def _answer_from_reading(
        self,
        qgraph: USVSGraph,
        qtree: Tree,
        reading: USVSReading,
        pgraph: USVSGraph,
        p_active_opts: Optional[Dict[int, List[int]]] = None,
        sim_thr: float = 0.35,
    ) -> Optional[Tuple[int, Node, Tuple[tuple, ...]]]:
        """Match a question USVSGraph to a single candidate passage reading (DP over factored options)."""
        dq = _node_dense_opts(qgraph, self.sw)
        dp = _node_dense_opts(pgraph, self.sw, active_opts=p_active_opts)
        dq_raw = _node_dense_opts(qgraph, None, len(self.sw))
        dp_raw = _node_dense_opts(pgraph, None, len(self.sw), active_opts=p_active_opts)
        q_by_id = {n.id: n for n in qgraph.nodes}
        p_by_id = {n.id: n for n in pgraph.nodes}
        q_par = _parent_of(qgraph)
        p_par = _parent_of(pgraph)
        q_kids = _edges_by_parent(qgraph)
        p_kids = _edges_by_parent(pgraph)

        wh_nodes = [n for n in qgraph.nodes if self._is_unknown(n)]
        if not wh_nodes:
            return None
        q_wh = wh_nodes[0]

        # Collect semantic anchor nodes from question (predicate root + non-WH participants)
        q_root = q_by_id.get(qgraph.root)
        if q_root is None:
            return None

        # Restriction vectors if WH is "what animal" / "which room" (uses raw USVS axes to preserve taxonomy)
        restrict_rows: Optional[np.ndarray] = None
        prep_mod_role: Optional[str] = None
        if q_wh.id in q_par:
            wp_id, wrel = q_par[q_wh.id]
            wp_node = q_by_id[wp_id]
            if wrel == "DESCRIPTION" and not self._is_unknown(wp_node) and float(np.linalg.norm(dq_raw[wp_id])) > 1e-8:
                restrict_rows = dq_raw[wp_id]
                target_role = q_par[wp_id][1] if wp_id in q_par else wp_node.role
                anchor_q_id = q_par[wp_id][0] if wp_id in q_par else qgraph.root
                anc_n = q_by_id.get(anchor_q_id)
                if anchor_q_id == qgraph.root and anc_n is not None and len(anc_n.coords) <= 3:
                    verb_kids = [c for rel, c in q_kids.get(anchor_q_id, [])
                                 if c != wp_id and rel in ("MODIFICATION", "OBJECT", "COMPLEMENT") and len(q_by_id[c].coords) > 4]
                    if verb_kids:
                        anchor_q_id = verb_kids[0]
                        target_role = "OBJECT"
            elif wrel == "PREPOSITION" and wp_id in q_par:
                prep_mod_role = q_par[wp_id][1]
                target_role = wrel
                anchor_q_id = q_par[wp_id][0]
            else:
                target_role = wrel
                anchor_q_id = wp_id
                # Handle WH-fronting across an auxiliary root (e.g. "What [animal] did they see [with]?")
                # when wp_node is a light AUX/ROOT with a lexical content verb child.
                if wp_id == qgraph.root and len(wp_node.coords) <= 3:
                    verb_kids = [c for rel, c in q_kids.get(wp_id, []) if rel in ("MODIFICATION", "OBJECT", "COMPLEMENT") and len(q_by_id[c].coords) > 4]
                    if verb_kids:
                        v_id = verb_kids[0]
                        anchor_q_id = v_id
                        # Check for stranded ADP (MODIFICATION child on v_id or wp_id with no PREPOSITION child)
                        adp_kids = [c for rel, c in (q_kids.get(v_id, []) + q_kids.get(wp_id, []))
                                    if c not in (v_id, q_wh.id) and rel == "MODIFICATION"
                                    and len(q_by_id[c].coords) <= 4
                                    and not any(gr == "PREPOSITION" for gr, _ in q_kids.get(c, []))]
                        if adp_kids:
                            prep_mod_role = "MODIFICATION"
                            target_role = "PREPOSITION"
                        else:
                            target_role = "OBJECT"
                            # Check sibling nominal next to WH (e.g. "what [animal] did...") attached to wp_id
                            sib_nouns = [c for rel, c in q_kids.get(wp_id, []) if c != q_wh.id and c != v_id and len(q_by_id[c].coords) > 4 and q_by_id[c].id == q_wh.id + 1]
                            if sib_nouns:
                                restrict_rows = dq_raw[sib_nouns[0]]
        else:
            return None

        # Align question anchor predicate/head to nodes in passage graph
        anchor_q = q_by_id.get(anchor_q_id)
        if anchor_q is None:
            return None
        va_q = dq[anchor_q.id]
        anchor_matches = []
        for pn in pgraph.nodes:
            sim = _pair_max_sim(va_q, dp[pn.id])
            if sim >= sim_thr:
                anchor_matches.append((sim, pn))
        if not anchor_matches:
            return None
        anchor_matches.sort(key=lambda x: -x[0])

        # Verify non-WH content arguments in Q (excluding AUX root & restriction noun) appear in P
        skip_ids = {q_wh.id, anchor_q.id, qgraph.root}
        if q_wh.id in q_par and q_by_id[q_par[q_wh.id][0]].id == qgraph.root:
            skip_ids.add(q_par[q_wh.id][0])
        q_content_anchors = [
            n for n in qgraph.nodes
            if n.id not in skip_ids and not self._is_unknown(n)
            and float(np.linalg.norm(dq[n.id])) > 1e-8 and len(n.coords) > 4
            and (restrict_rows is None or n.id != q_wh.id + 1)
        ]

        candidates = []
        for anc_sim, p_anc in anchor_matches:
            # Check extra Q content anchors align somewhere in P
            args_ok = True
            for qa in q_content_anchors:
                best_arg = max((_pair_max_sim(dq[qa.id], dp[pn.id]) for pn in pgraph.nodes), default=0.0)
                if best_arg < sim_thr:
                    args_ok = False
                    break
            if not args_ok:
                continue

            # Resolve target role on p_anc:
            # 1) Direct matching edge role (e.g. SUBJECT, OBJECT, MODIFICATION)
            # 2) Actor of embedded perception clause: if p_anc is OBJECT verb child of matrix verb,
            #    check sibling INDIRECT_OBJECT on matrix verb; or PP child (PREPOSITION under ADP MODIFICATION).
            matched_ids: List[int] = []
            if prep_mod_role is not None:
                for rel, cid in p_kids.get(p_anc.id, []):
                    if rel == prep_mod_role:
                        matched_ids.extend(gc for grel, gc in p_kids.get(cid, []) if grel == "PREPOSITION")
            else:
                for rel, cid in p_kids.get(p_anc.id, []):
                    if rel == target_role:
                        if rel == "MODIFICATION" and p_by_id[cid].coords:
                            prep_kids = [gc for grel, gc in p_kids.get(cid, []) if grel == "PREPOSITION"]
                            if prep_kids:
                                matched_ids.extend(prep_kids)
                            else:
                                matched_ids.append(cid)
                        else:
                            matched_ids.append(cid)
                    elif target_role == "OBJECT" and rel == "MODIFICATION":
                        prep_kids = [gc for grel, gc in p_kids.get(cid, []) if grel == "PREPOSITION"]
                        matched_ids.extend(prep_kids)

            is_event_obj = (any(a in self._verb_axes for a, _ in p_anc.coords)
                            if self._verb_axes else not self._has_axis(p_anc, self._ax_something))
            if target_role == "SUBJECT" and not matched_ids and p_anc.id in p_par and is_event_obj:
                mat_id, mat_rel = p_par[p_anc.id]
                if mat_rel == "OBJECT":
                    for rel, cid in p_kids.get(mat_id, []):
                        if rel == "INDIRECT_OBJECT":
                            matched_ids.append(cid)

            # Check WH semantic constraints (SOMEONE vs SOMETHING vs explicit restrict_rows)
            for mid in matched_ids:
                mnode = p_by_id[mid]
                all_m_opts = mnode.coord_options or ((mnode.coords,) if mnode.coords else ())
                surv_idxs = p_active_opts.get(mid, list(range(len(all_m_opts)))) if p_active_opts else list(range(len(all_m_opts)))
                surv_coords = [all_m_opts[k] for k in surv_idxs if 0 <= k < len(all_m_opts)] or [mnode.coords]
                if self._has_axis(q_wh, self._ax_someone):
                    if not (self._has_axis(mnode, self._ax_someone) or mnode.referent is not None):
                        # Accept animate nouns whose USVS signature contains person/human/someone
                        person_ax = self._ax.get("anc:person.n.01")
                        if person_ax is None or not any(a == person_ax and v > 0.0 for sc in surv_coords for a, v in sc):
                            continue
                if restrict_rows is not None:
                    # Require every surviving option on the target referent to satisfy the WH restriction
                    sims_m = dp_raw[mid] @ restrict_rows.T
                    if sims_m.size == 0 or not bool(np.all(np.max(sims_m, axis=1) >= 0.015)):
                        continue
                elif self._has_axis(q_wh, self._ax_something) and target_role == "OBJECT":
                    if any(a in self._verb_axes for a, _ in mnode.coords):
                        continue
                    if not self._verb_axes and not self._has_axis(mnode, self._ax_something):
                        continue
                candidates.append((anc_sim, mid, surv_coords[0]))

        if not candidates:
            return None
        candidates.sort(key=lambda x: -x[0])
        _, win_id, win_coords = candidates[0]
        pnodes = {n.token_index: n for n, _, _ in walk(reading.tree.root) if n.token_index is not None}
        wnode = pnodes.get(win_id)
        if wnode is None:
            return None
        return win_id, wnode, tuple((int(a), round(float(v), 4)) for a, v in win_coords)

    def answer(self, question_bundle: ReadingBundle, decoder=None) -> Answer:
        """Answer iff all active surviving readings agree (withholding on unresolved ambiguity)."""
        q_src = question_bundle.packed or question_bundle.readings
        if not self.slots or not q_src:
            return Answer(None, False)

        # Evaluate across stored slots; within each slot, every active reading must agree if >1 active
        slot_answers = []
        for slot in self.slots:
            per_reading = []
            for r_idx in slot.active:
                reading = slot.readings[r_idx]
                pgraph = slot.graphs[r_idx]
                p_opts = slot.active_opts[r_idx] if r_idx < len(slot.active_opts) else None
                hits = []
                for qr in q_src:
                    qg = qr.to_usvs_graph(self.usvs)
                    res = self._answer_from_reading(qg, qr.tree, reading, pgraph, p_active_opts=p_opts)
                    if res is not None:
                        hits.append(res)
                # Prefer exact hit with highest anchor similarity if Q had multiple senses
                per_reading.append(hits[0] if hits else None)
            if not per_reading:
                continue
            # If every active reading in this slot answered and agreed on USVS vector, slot commits!
            if all(h is not None for h in per_reading):
                sigs = {h[2] for h in per_reading if h is not None}
                if len(sigs) == 1:
                    slot_answers.append(per_reading[0])
                else:
                    # Active readings disagree on the answer
                    return Answer(None, False)
            elif any(h is not None for h in per_reading):
                # Some active reading answers while another does not -> unresolved ambiguity
                return Answer(None, False)

        if not slot_answers:
            return Answer(None, False)

        _win_id, wnode, _sig = slot_answers[0]
        out_node = Node(
            rel=REL_ROOT,
            token=wnode.token,
            token_index=0,
            lemma=wnode.lemma,
            pos=wnode.pos,
            kind=wnode.kind,
            senses=[wnode.sense] if wnode.sense else list(wnode.senses),
            sense=wnode.sense,
            subtypes=list(wnode.subtypes),
        )
        out_tree = Tree("", out_node, source="encoder")
        text = decoder.decode_tree(out_tree).text if decoder is not None else out_node.token
        return Answer(text, True, support=out_tree)

    def reason_with(
        self,
        model,
        question_bundle: ReadingBundle,
        decoder=None,
        *,
        extra_trees: Sequence[Tuple[str, Tree]] = (),
        max_assignments: int = 4,
        sim_agree_thr: float = 0.80,
        steps: Optional[int] = None,
    ) -> Answer:
        """Deliberate with UnifiedThoughtLoop over coherent USVS readings; abstain if active readings disagree."""
        from .thought_loop import encode_readings
        q_src = question_bundle.packed or question_bundle.readings
        if not self.slots or not q_src:
            return Answer(None, False)

        # Ensure slot ambiguity is narrowed by current USVS evidence without touching stored evidence on Q
        if any(len(s.active) != 1 and len(self.slots) > 1 for s in self.slots):
            self.deliberate()

        dev = next(model.parameters()).device
        answers: List[Tuple[Tree, np.ndarray, str]] = []
        for _combo, sources, vectors, q_vectors in encode_readings(
            self.slots, q_src[0], self.usvs, extra_trees=extra_trees, max_assignments=max_assignments
        ):
            if not sources:
                return Answer(None, False)
            chosen = None
            for qr in q_src[:max_assignments]:
                if qr is not q_src[0]:
                    _, _, q_alt = self._encode_q_for_reason(sources, qr)
                    q_use = q_alt
                else:
                    q_use = q_vectors
                choice, _kids, ws, _trace = model.predict(
                    sources, vectors.to(dev), q_use.to(dev), steps=steps
                )
                ans_tree = ws.answer_tree()
                if ans_tree is not None and choice < len(sources):
                    root_vec = vectors[choice].detach().cpu().numpy().astype(np.float32)
                    text = decoder.decode_tree(ans_tree).text if decoder is not None else (ans_tree.root.token or "")
                    chosen = (ans_tree, root_vec, text)
                    break
            if chosen is None:
                return Answer(None, False)
            answers.append(chosen)

        if not answers:
            return Answer(None, False)
        ref_vec = _norm_vec(answers[0][1])
        for _tr, vec, _txt in answers[1:]:
            nv = _norm_vec(vec)
            if ref_vec is None or nv is None or float(ref_vec @ nv) < sim_agree_thr:
                return Answer(None, False)
        win_tree, _vec, win_text = answers[0]
        return Answer(win_text or None, bool(win_text), support=win_tree)

    def _encode_q_for_reason(self, sources, qr):
        from .thought_loop import encode_context
        return encode_context([], qr, self.usvs)
