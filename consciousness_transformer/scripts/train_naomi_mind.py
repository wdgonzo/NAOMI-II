"""Prepare FairytaleQA + short-context + 2-hop graph caches and train MindLoopNet.

Usage:
  python scripts/train_naomi_mind.py --prep-only --workers 6
  python scripts/train_naomi_mind.py --epochs 10 --resume runs/naomi_mind/usvs2_best.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.memory import LAYER_CURRENT, LAYER_FACT, LAYER_LONG, Memory, Stored, _norm_vec  # noqa: E402
from naomi.mind import (  # noqa: E402
    DEFAULT_FACT_BANK,
    DEFAULT_MIND_CKPT,
    FactBank,
    MindGraph,
    MindLoopNet,
    UNK_TAG,
    UsvsVecCache,
    _is_fn,
    _node_usvs_vec,
    assemble_working_tree,
    build_mind_graph,
)
from naomi.reader import FN_PREFIX, Reader, make_node, normalize  # noqa: E402
from naomi.score import axis_weights  # noqa: E402
from naomi.tree import walk  # noqa: E402
from naomi.types import KIND_NAME, Node, REL_ROOT, REL_UNATTACHED, Tree  # noqa: E402
from nsm_ct.corpus_text import iter_sentences  # noqa: E402

DATA_DIR = ROOT / "data" / "fairytaleqa_full"
RUN_DIR = ROOT / "runs" / "naomi_mind"
CACHE_PKL = RUN_DIR / "fairytaleqa_trees.pkl"
GRAPHS_PKL = RUN_DIR / "mind_graphs_v7.pkl"
TRIAL_GRAPHS_PKL = RUN_DIR / "trial24_v7_graphs.pkl"
TRIAL_TRAIN_STORIES = (
    "happy-prince", "the-golden-crab", "the-white-cat", "the-flying-trunk",
    "the-magic-mirror", "the-golden-blackbird", "why-the-sea-is-salt", "three-aunts",
    "the-old-woman-and-her-pig", "the-bannocky", "peter-ox", "the-giant-who-had-no-heart-in-his-body",
    "the-envious-neighbour", "tattercoats", "how-three-hundred-moths-fell-in-love-with-a-lantern",
    "the-wind-demon", "the-three-princesses-of-whiteland", "the-son-of-an-hunter",
    "the-ship-that-went-on-the-water-and-the-land", "the-peacock-king", "the-man-of-tears",
    "the-magpie-and-her-children", "the-little-match-girl", "the-king-and-his-three-sons",
)
TRIAL_VALID_STORIES = (
    "little-boy-blue",
    "old-dschang",
    "why-dog-and-cat-are-enemies",
    "magic-apples",
    "finn-the-giant-and-the-minister-of-lund",
    "prince-hyacinth-and-thedear-little-princess",
)


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            cur = dp[j + 1]
            dp[j + 1] = prev + 1 if x == y else max(dp[j], dp[j + 1])
            prev = cur
    return dp[-1]


def rouge_l_and_f1(pred_toks: Sequence[str], gold_toks: Sequence[str]) -> Tuple[float, float]:
    if not pred_toks or not gold_toks:
        return 0.0, 0.0
    lcs = _lcs_len(pred_toks, gold_toks)
    r_rl = lcs / len(gold_toks)
    p_rl = lcs / len(pred_toks)
    rl = (2 * p_rl * r_rl / (p_rl + r_rl)) if (p_rl + r_rl) > 0 else 0.0

    g_set: Dict[str, int] = {}
    for t in gold_toks:
        g_set[t] = g_set.get(t, 0) + 1
    common = 0
    for t in pred_toks:
        if g_set.get(t, 0) > 0:
            common += 1
            g_set[t] -= 1
    p_f1 = common / len(pred_toks)
    r_f1 = common / len(gold_toks)
    f1 = (2 * p_f1 * r_f1 / (p_f1 + r_f1)) if (p_f1 + r_f1) > 0 else 0.0
    return rl, f1


_WORKER_READER: Optional[Reader] = None


def _init_worker():
    global _WORKER_READER
    _WORKER_READER = Reader(use_parser=False, use_encoder=True, cache_path=None)


def _parse_chunk(sents: List[str]) -> List[Tuple[str, Optional[Tree]]]:
    assert _WORKER_READER is not None
    return [(s, _WORKER_READER.read(s).tree) for s in sents]


def prepare_tree_cache(workers: int = 6, max_rows: Optional[int] = None) -> Dict[str, Optional[Tree]]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    cache: Dict[str, Optional[Tree]] = {}
    if CACHE_PKL.exists():
        cache = pickle.loads(CACHE_PKL.read_bytes())

    needed: List[str] = []
    seen = set(cache.keys())
    for split in ("valid", "test", "train"):
        p = DATA_DIR / f"{split}.json"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        if max_rows is not None:
            rows = rows[:max_rows]
        for r in rows:
            for s in iter_sentences(r["content"]):
                if s not in seen:
                    seen.add(s)
                    needed.append(s)
            q = r["question"]
            if q not in seen:
                seen.add(q)
                needed.append(q)

    if not needed:
        print(f"[prep] cache complete ({len(cache)} sentences) at {CACHE_PKL}")
    else:
        print(f"[prep] parsing {len(needed)} new sentences with {workers} encoder workers...")
        t0 = time.time()
        chunk_sz = max(64, (len(needed) + workers * 4 - 1) // (workers * 4))
        chunks = [needed[i:i + chunk_sz] for i in range(0, len(needed), chunk_sz)]
        with mp.Pool(processes=workers, initializer=_init_worker) as pool:
            for ci, res in enumerate(pool.imap_unordered(_parse_chunk, chunks), 1):
                for s, tr in res:
                    cache[s] = tr
                if ci % 8 == 0 or ci == len(chunks):
                    print(f"  chunk {ci}/{len(chunks)} ({len(cache)} cached, {time.time() - t0:.1f}s)")
                    tmp = CACHE_PKL.with_suffix(".tmp")
                    tmp.write_bytes(pickle.dumps(cache))
                    tmp.replace(CACHE_PKL)
        CACHE_PKL.write_bytes(pickle.dumps(cache))

    from naomi.reader import _INFLECTED_SUBS, _WN_POS, _wn_lemmas, sense_candidates
    from naomi.types import KIND_WORD
    refreshed = 0
    for tr in cache.values():
        if tr is None:
            continue
        for n, _, _ in walk(tr.root):
            if n.token_index is None or n.kind != KIND_WORD:
                continue
            wp = _WN_POS.get(n.pos)
            lp = wp or ("v" if n.pos == "AUX" else None)
            if not lp:
                continue
            lemmas = _wn_lemmas(n.token, lp)
            if len(lemmas) > 1:
                if any(st in _INFLECTED_SUBS for st in (n.subtypes or [])):
                    lemmas = tuple([lm for lm in lemmas if lm != n.token] + [lm for lm in lemmas if lm == n.token])
                n.lemma = lemmas[0]
                n.senses = sense_candidates(n.token, n.lemma, wp, n.pos, extra_lemmas=lemmas[1:])
                refreshed += 1
    print(f"[prep] refreshed multi-lemma candidates on {refreshed} cached nodes")
    return cache


def _find_best_subtree_target(
    graph: MindGraph,
    gold_toks: Sequence[str],
    usvs,
    sw: np.ndarray,
) -> Tuple[Optional[int], List[float], List[float], float]:
    n_m = len(graph.mem_nodes)
    if n_m == 0 or not gold_toks:
        return None, [], [], 0.0
    gold_set = set(gold_toks)
    best_idx: Optional[int] = None
    best_key: Tuple[float, int, int] = (-1.0, -1, -1)
    best_sc = -1.0
    best_keep: Optional[set] = None

    sub_nodes: List[List[int]] = [[] for _ in range(n_m)]
    for i in range(n_m - 1, -1, -1):
        sub_nodes[i].append(i)
        for ch in graph.mem_children[i]:
            sub_nodes[i].extend(sub_nodes[ch])

    for i in range(n_m):
        if graph.mem_nodes[i].rel == REL_UNATTACHED or graph.mem_nodes[i].token_index is None:
            continue
        keep_set = {i}
        for j in sub_nodes[i]:
            nd = graph.mem_nodes[j]
            if nd.token in gold_set or nd.lemma in gold_set:
                cur = j
                while cur != -1 and cur != i:
                    keep_set.add(cur)
                    cur = graph.mem_parent[cur]
        allowed = {i}
        stack = [i]
        while stack:
            cur = stack.pop()
            for ch in graph.mem_children[cur]:
                if ch in keep_set and graph.mem_nodes[ch].rel != REL_UNATTACHED:
                    allowed.add(ch)
                    stack.append(ch)
        ns = sorted(
            (graph.mem_nodes[j] for j in allowed if graph.mem_nodes[j].token_index is not None),
            key=lambda x: x.token_index,
        )
        ptoks = [x.token for x in ns]
        rl, f1 = rouge_l_and_f1(ptoks, gold_toks)
        sc = 0.55 * rl + 0.45 * f1
        # Score by achievable oracle-pruned answer; break ties toward tightest/deepest root.
        key = (round(sc, 4), -len(sub_nodes[i]), graph.mem_depths[i])
        if key > best_key:
            best_key = key
            best_sc = sc
            best_idx = i
            best_keep = allowed

    if best_idx is None or best_sc < 0.08 or best_keep is None:
        return None, [0.0] * n_m, [0.0] * n_m, best_sc

    keep = [1.0 if j in best_keep else 0.0 for j in range(n_m)]
    keep_mask = [0.0] * n_m
    for j in sub_nodes[best_idx]:
        keep_mask[j] = 1.0
    return best_idx, keep, keep_mask, best_sc


def _compute_graft_targets(
    graph: MindGraph,
    root_idx: int,
    keep_tgt: Sequence[float],
    keep_mask: Sequence[float],
    gold_toks: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build node-grafting targets for same-episode context branches and non-WH question words."""
    n_m = len(graph.mem_nodes)
    n_q = max(1, len(graph.q_nodes))
    g_mem = np.zeros(n_m, dtype=np.float32)
    g_mem_mask = np.zeros(n_m, dtype=np.float32)
    g_q = np.zeros(n_q, dtype=np.float32)
    gold_set = set(gold_toks)
    if not (0 <= root_idx < n_m) or not gold_set:
        return g_mem, g_mem_mask, g_q

    ep_id = graph.mem_tree_idx[root_idx]
    r_ancs: List[int] = []
    cur = root_idx
    while 0 <= cur < n_m:
        r_ancs.append(cur)
        cur = graph.mem_parent[cur]
    r_anc_set = set(r_ancs)

    for j in range(n_m):
        if graph.mem_tree_idx[j] != ep_id or keep_mask[j] > 0.5:
            continue
        nd = graph.mem_nodes[j]
        if nd.rel == REL_UNATTACHED or nd.token_index is None:
            continue
        g_mem_mask[j] = 1.0
        if nd.token in gold_set or nd.lemma in gold_set:
            c = j
            path: List[int] = []
            while 0 <= c < n_m and c not in r_anc_set:
                path.append(c)
                c = graph.mem_parent[c]
            if 0 <= c < n_m and c in r_anc_set:
                for pnode in path:
                    if graph.mem_nodes[pnode].rel != REL_UNATTACHED:
                        g_mem[pnode] = 1.0
                rc = graph.mem_parent[root_idx]
                while 0 <= rc < n_m:
                    if graph.mem_nodes[rc].rel == REL_UNATTACHED:
                        break
                    g_mem[rc] = 1.0
                    if rc == c:
                        break
                    rc = graph.mem_parent[rc]

    kept_toks = set()
    for j in range(n_m):
        if keep_tgt[j] > 0.5 or g_mem[j] > 0.5:
            kept_toks.add(graph.mem_nodes[j].token)
            kept_toks.add(graph.mem_nodes[j].lemma)
    for qi, qn in enumerate(graph.q_nodes):
        if qi >= n_q or (qi < len(graph.q_is_unk) and float(graph.q_is_unk[qi]) >= 0.5):
            continue
        if (qn.token in gold_set or qn.lemma in gold_set) and qn.token not in kept_toks and qn.lemma not in kept_toks:
            g_q[qi] = 1.0
    return g_mem, g_mem_mask, g_q


def _find_best_fact_anchor(
    graph: MindGraph,
    vec_cache: UsvsVecCache,
    ans_vid: int,
) -> Optional[int]:
    """Locate the highest USVS-aligned evidence node for implicit/unmatched answer synthesis."""
    if len(graph.mem_nodes) == 0:
        return None
    q_vecs = [vec_cache._vecs[int(rid)] for rid in graph.q_vec_ids if int(rid) > 0]
    a_vec = vec_cache._vecs[ans_vid] if 0 < ans_vid < len(vec_cache._vecs) else None
    parts = list(q_vecs)
    if a_vec is not None:
        parts.extend([a_vec, a_vec])
    qry = _norm_vec(np.mean(parts, axis=0)) if parts else None
    if qry is None:
        return None
    best_idx: Optional[int] = None
    best_sim = -1e9
    for i, nd in enumerate(graph.mem_nodes):
        if nd.token_index is None or nd.rel == REL_UNATTACHED or _is_fn(nd):
            continue
        if graph.stored[graph.mem_tree_idx[i]].layer == LAYER_FACT:
            continue
        rid = int(graph.mem_vec_ids[i])
        if rid <= 0:
            continue
        sim = float(np.dot(vec_cache._vecs[rid], qry))
        if sim > best_sim:
            best_sim = sim
            best_idx = i
    if best_idx is None:
        for i, nd in enumerate(graph.mem_nodes):
            if nd.token_index is not None and nd.rel != REL_UNATTACHED:
                return i
    return best_idx


def _add_short_calibration_examples(
    usvs,
    sw: np.ndarray,
    vec_cache: UsvsVecCache,
    pos_vocab: Dict[str, int],
    rel_vocab: Dict[str, int],
    n_episodes: int = 450,
    seed: int = 999,
) -> List[dict]:
    """Generate short 1-2 hop & negation/antonym calibration episodes with names disjoint from unit tests."""
    rng = random.Random(seed)
    reader = Reader(use_encoder=False, cache_path=None)
    names = ["alice", "bob", "clara", "david", "eva", "frank", "grace", "henry", "iris", "leo"]
    places = ["kitchen", "forest", "valley", "village", "tower", "cellar", "river", "market", "meadow", "castle"]
    items = ["key", "coin", "ring", "lantern", "map", "scroll", "cup", "crown", "flute", "basket"]
    adjs = [("bright", "dark"), ("warm", "cold"), ("brave", "afraid"), ("strong", "weak"), ("calm", "angry")]
    verbs = [("found", "find"), ("saw", "see"), ("kept", "keep"), ("held", "hold"), ("carried", "carry"), ("placed", "place")]
    loc_verbs = [("walked", "walk"), ("ran", "run"), ("rode", "ride"), ("travelled", "travel")]
    mem = Memory(usvs=usvs)
    out: List[dict] = []

    def _read_c(s: str):
        t = reader.read(s).tree
        if t is not None:
            for n, _, _ in walk(t.root):
                pos_vocab.setdefault(n.pos, len(pos_vocab))
                rel_vocab.setdefault(n.rel, len(rel_vocab))
        return t

    import copy as _copy

    d_pool = []
    for nm, pl, it2 in zip(names, places[1:] + places[:1], items[2:] + items[:2]):
        dt = _read_c(f"{nm} visited the {pl} with a {it2} .")
        if dt is not None:
            d_pool.append((dt, {nm, pl, it2}))

    def _pick_distractors(used: set) -> list:
        if rng.random() < 0.30:
            return []
        avail = [dt for dt, toks in d_pool if not (toks & used)]
        k = min(len(avail), rng.randint(4, 6))
        return [_copy.deepcopy(dt) for dt in rng.sample(avail, k)] if k > 0 else []

    for _ in range(n_episodes):
        n1, n2, n3 = rng.sample(names, 3)
        pl1, pl2 = rng.sample(places, 2)
        it = rng.choice(items)
        v_past, v_inf = rng.choice(verbs)
        lv_past, lv_inf = rng.choice(loc_verbs)
        adj_pos, adj_neg = rng.choice(adjs)
        used_toks = {n1, n2, n3, pl1, pl2, it}

        kind = rng.randrange(5)
        mem.clear()
        if kind == 0:
            # Multi-episode 1-hop positive + unmentioned negative (balanced between object and location queries)
            s1, s2 = f"{n1} {lv_past} to the {pl1} .", f"{n2} {v_past} the {adj_pos} {it} ."
            if rng.random() < 0.5:
                q_pos, ans = f"where did {n1} {lv_inf} ?", pl1
                q_neg = f"where did {n3} {lv_inf} ?"
            else:
                q_pos, ans = f"what did {n2} {v_inf} ?", f"{adj_pos} {it}"
                q_neg = f"what did {n3} {v_inf} ?"
            trs = [t for t in (_read_c(s1), _read_c(s2)) if t is not None] + _pick_distractors(used_toks)
            rng.shuffle(trs)
            for tr in trs:
                mem.store(tr, LAYER_CURRENT)
            eps = mem.trees(LAYER_CURRENT)
            for _st in eps:
                _st.vec = None
            qp_t, qn_t = _read_c(q_pos), _read_c(q_neg)
            if eps and qp_t:
                g = build_mind_graph(eps, qp_t, usvs, sw, vec_cache=vec_cache)
                r_idx, keep, kmask, _ = _find_best_subtree_target(g, ans.split(), usvs, sw)
                if r_idx is not None:
                    out.append({"graph": g, "root_idx": r_idx, "keep_tgt": np.array(keep, dtype=np.float32), "keep_mask": np.array(kmask, dtype=np.float32), "abstain": 0.0, "pull": 0.0, "synth_tgt": 0.0, "synth_vec_id": -1, "synth_pos_id": -1, "gold_toks": ans.split()})
            if eps and qn_t:
                gn = build_mind_graph(eps, qn_t, usvs, sw, vec_cache=vec_cache)
                out.append({"graph": gn, "root_idx": -1, "keep_tgt": np.zeros(len(gn.mem_nodes), dtype=np.float32), "abstain": 1.0, "pull": 0.0, "gold_toks": []})
        elif kind == 1:
            # Multi-episode 2-hop bridge across REFERENT hub n2: n1 -> gave item -> n2 -> n2 is in pl2
            s1, s2 = f"{n1} gave the {it} to {n2} .", f"{n2} is in the {pl2} ."
            trs = [t for t in (_read_c(s1), _read_c(s2)) if t is not None] + _pick_distractors(used_toks)
            rng.shuffle(trs)
            for tr in trs:
                mem.store(tr, LAYER_CURRENT)
            eps = mem.trees(LAYER_CURRENT)
            for _st in eps:
                _st.vec = None
            q_1h = _read_c(f"where is {n2} ?")
            q_2h = _read_c(f"where is the {it} ?")
            for qt in (q_1h, q_2h):
                if eps and qt:
                    g = build_mind_graph(eps, qt, usvs, sw, vec_cache=vec_cache)
                    r_idx, keep, kmask, _ = _find_best_subtree_target(g, [pl2], usvs, sw)
                    if r_idx is not None:
                        out.append({"graph": g, "root_idx": r_idx, "keep_tgt": np.array(keep, dtype=np.float32), "keep_mask": np.array(kmask, dtype=np.float32), "abstain": 0.0, "pull": 0.0, "synth_tgt": 0.0, "synth_vec_id": -1, "synth_pos_id": -1, "gold_toks": [pl2]})
        elif kind == 2:
            # Negation and antonym contradiction abstain with distractors
            s1, s2 = f"{n1} did not {lv_inf} to the {pl1} .", f"{n2} is {adj_neg} ."
            trs = [t for t in (_read_c(s1), _read_c(s2)) if t is not None] + _pick_distractors(used_toks)
            rng.shuffle(trs)
            for tr in trs:
                mem.store(tr, LAYER_CURRENT)
            eps = mem.trees(LAYER_CURRENT)
            for _st in eps:
                _st.vec = None
            for q in (f"where did {n1} {lv_inf} ?", f"is {n2} {adj_pos} ?"):
                qt = _read_c(q)
                if eps and qt:
                    gn = build_mind_graph(eps, qt, usvs, sw, vec_cache=vec_cache)
                    out.append({"graph": gn, "root_idx": -1, "keep_tgt": np.zeros(len(gn.mem_nodes), dtype=np.float32), "abstain": 1.0, "pull": 0.0, "gold_toks": []})
        elif kind == 3:
            # Layer pull positive + missing current abstain
            s1 = f"{n1} {lv_past} to the {pl1} ."
            trs = [t for t in (_read_c(s1),) if t is not None] + _pick_distractors(used_toks)
            rng.shuffle(trs)
            for tr in trs:
                mem.store(tr, LAYER_LONG)
            qt = _read_c(f"where did {n1} {lv_inf} ?")
            if qt:
                g_empty = build_mind_graph([], qt, usvs, sw, vec_cache=vec_cache)
                out.append({"graph": g_empty, "root_idx": -1, "keep_tgt": np.zeros(0, dtype=np.float32), "abstain": 1.0, "pull": 1.0, "gold_toks": []})
                _all = mem.trees(None)
                for _st in _all:
                    _st.vec = None
                g_full = build_mind_graph(_all, qt, usvs, sw, vec_cache=vec_cache)
                r_idx, keep, kmask, _ = _find_best_subtree_target(g_full, [pl1], usvs, sw)
                if r_idx is not None:
                    out.append({"graph": g_full, "root_idx": r_idx, "keep_tgt": np.array(keep, dtype=np.float32), "keep_mask": np.array(kmask, dtype=np.float32), "abstain": 0.0, "pull": 1.0, "synth_tgt": 0.0, "synth_vec_id": -1, "synth_pos_id": -1, "gold_toks": [pl1]})
        else:
            # Direct short positive among distractors
            s1 = f"{n1} is in the {pl1} ."
            trs = [t for t in (_read_c(s1),) if t is not None] + _pick_distractors(used_toks)
            rng.shuffle(trs)
            qt = _read_c(f"where is {n1} ?")
            if trs and qt:
                for tr in trs:
                    mem.store(tr, LAYER_CURRENT)
                _cur = mem.trees(LAYER_CURRENT)
                for _st in _cur:
                    _st.vec = None
                g = build_mind_graph(_cur, qt, usvs, sw, vec_cache=vec_cache)
                r_idx, keep, kmask, _ = _find_best_subtree_target(g, [pl1], usvs, sw)
                if r_idx is not None:
                    out.append({"graph": g, "root_idx": r_idx, "keep_tgt": np.array(keep, dtype=np.float32), "keep_mask": np.array(kmask, dtype=np.float32), "abstain": 0.0, "pull": 0.0, "synth_tgt": 0.0, "synth_vec_id": -1, "synth_pos_id": -1, "gold_toks": [pl1]})
    return out


def _add_usvs_composition_examples(
    usvs,
    sw: np.ndarray,
    vec_cache: UsvsVecCache,
    pos_vocab: Dict[str, int],
    rel_vocab: Dict[str, int],
    ans_reader: Reader,
    n_examples: int = 600,
    seed: int = 777,
) -> List[dict]:
    """Generate WordNet/USVS vector-composition episodes (`what is a <adj> <hypernym> ? -> <hyponym>`)."""
    from nsm_ct import wordnet as _wn
    from naomi.types import KIND_WORD, Node

    rng = random.Random(seed)
    mem = Memory(usvs=usvs)
    wn_corpus = _wn._wn()
    noun_sids = [sid for sid in usvs.sense_ids if ".n." in sid]
    rng.shuffle(noun_sids)
    out: List[dict] = []
    pos_noun = pos_vocab.setdefault("NOUN", len(pos_vocab))

    for sid in noun_sids:
        if len(out) >= n_examples:
            break
        try:
            syn = wn_corpus.synset(sid)
            t_lemmas = [l.name().lower() for l in syn.lemmas() if l.name().isalpha() and "_" not in l.name()]
            if not t_lemmas:
                continue
            t_w = t_lemmas[0]
            hyps = syn.hypernyms()
            if not hyps:
                continue
            h_lemmas = [l.name().lower() for l in hyps[0].lemmas() if l.name().isalpha() and "_" not in l.name()]
            if not h_lemmas:
                continue
            hyp_w = h_lemmas[0]
            if hyp_w == t_w:
                continue
            defn = syn.definition().lower().split()
        except Exception:
            continue

        adj_w = None
        for raw_tok in defn:
            w = raw_tok.strip(".,;:()\"'")
            if not w.isalpha() or len(w) < 3 or w == t_w or w == hyp_w:
                continue
            sids = usvs.senses_of(w)
            if sids and (".a." in sids[0] or ".s." in sids[0]):
                adj_w = w
                break
        if adj_w is None:
            continue

        t_node = Node(
            rel="ROOT",
            token=t_w,
            token_index=0,
            lemma=t_w,
            pos="NOUN",
            kind=KIND_WORD,
            senses=[syn.name()],
            sense=syn.name(),
        )
        svid = vec_cache.row_id(t_node)
        if svid <= 0:
            continue

        qt = ans_reader.read(f"what is a {adj_w} {hyp_w} ?").tree
        ctx_t = ans_reader.read(f"tell about {hyp_w} .").tree
        if qt is None or ctx_t is None:
            continue
        for n, _, _ in walk(qt.root):
            pos_vocab.setdefault(n.pos, len(pos_vocab))
            rel_vocab.setdefault(n.rel, len(rel_vocab))
        for n, _, _ in walk(ctx_t.root):
            pos_vocab.setdefault(n.pos, len(pos_vocab))
            rel_vocab.setdefault(n.rel, len(rel_vocab))

        mem.clear()
        mem.store(ctx_t, LAYER_CURRENT)
        eps = mem.trees(LAYER_CURRENT)
        for _st in eps:
            _st.vec = None
        g = build_mind_graph(eps, qt, usvs, sw, vec_cache=vec_cache)
        if not g.mem_nodes:
            continue
        out.append({
            "graph": g,
            "root_idx": 0,
            "skip_root": True,
            "keep_tgt": np.zeros(len(g.mem_nodes), dtype=np.float32),
            "keep_mask": np.zeros(len(g.mem_nodes), dtype=np.float32),
            "abstain": 0.0,
            "pull": 0.0,
            "synth_tgt": 1.0,
            "synth_vec_id": svid,
            "synth_pos_id": pos_noun,
            "gold_toks": [t_w],
        })
    return out


def _compact_graph(g: MindGraph) -> MindGraph:
    """Drop redundant Tree/Node/cache references without mutating cached disambig_cache trees."""
    def _shell_node(n: Node) -> Node:
        return Node(
            rel=n.rel,
            token=n.token,
            token_index=n.token_index,
            lemma=n.lemma,
            pos=n.pos,
            kind=n.kind,
            senses=[],
            sense=n.sense,
            label=n.label,
            subtypes=list(n.subtypes),
            children=[],
        )

    g.vec_cache = None
    g.stored = [
        Stored(
            nid=st.nid,
            tree=Tree(
                sentence=st.tree.sentence,
                root=Node(rel=REL_ROOT, token="", token_index=None, lemma="", pos=""),
                source=st.tree.source,
            ),
            layer=st.layer,
            provenance={},
            handle=np.zeros(0, dtype=np.float32),
            parent_nid=st.parent_nid,
        )
        for st in g.stored
    ]
    g.mem_nodes = [_shell_node(mn) for mn in g.mem_nodes]
    g.q_nodes = [_shell_node(qn) for qn in g.q_nodes]
    return g


def build_examples(
    split: str,
    tree_cache: Dict[str, Optional[Tree]],
    usvs,
    sw: np.ndarray,
    vec_cache: UsvsVecCache,
    neg_ratio: float = 0.25,
    pull_ratio: float = 0.18,
    short_ratio: float = 0.25,
    max_rows: Optional[int] = None,
    seed: int = 42,
    story_filter: Optional[Sequence[str]] = None,
    include_aux: bool = True,
    cal_n: int = 500,
    comp_n: int = 600,
    shard_dir: Optional[Path] = None,
    shard_every: int = 1000,
    fact_bank: Optional[FactBank] = None,
) -> Tuple[List[dict], Dict[str, int], Dict[str, int]]:
    rows = [json.loads(l) for l in open(DATA_DIR / f"{split}.json", encoding="utf-8")]
    if story_filter is not None:
        allow = set(story_filter)
        rows = [r for r in rows if r.get("story_name") in allow]
    if max_rows is not None:
        rows = rows[:max_rows]
    rng = random.Random(seed)
    pos_vocab: Dict[str, int] = {UNK_TAG: 0}
    rel_vocab: Dict[str, int] = {UNK_TAG: 0}
    examples: List[dict] = []

    mem = Memory(usvs=usvs)
    ans_reader = Reader(use_parser=True, use_encoder=False, cache_path=None)
    ans_synth_cache: Dict[str, Tuple[int, int]] = {}
    all_contents = list({r["content"] for r in rows})
    disambig_cache: Dict[str, List[Tree]] = {}
    for tr in tree_cache.values():
        if tr is not None:
            for n, _, _ in walk(tr.root):
                pos_vocab.setdefault(n.pos, len(pos_vocab))
                rel_vocab.setdefault(n.rel, len(rel_vocab))

    def _ans_synth_target(ans_str: str) -> Tuple[int, int]:
        if ans_str in ans_synth_cache:
            return ans_synth_cache[ans_str]
        toks, poses, subs = ans_reader.tag_full(normalize(ans_str))
        res = (-1, -1)
        for idx, (tok, pos, sub) in enumerate(zip(toks, poses, subs)):
            if pos == "PUNCT":
                continue
            n = make_node(REL_UNATTACHED, tok, idx, pos, None, sub)
            if n.kind == KIND_NAME:
                continue
            sid = n.sense or (n.senses[0] if n.senses else None)
            if sid and not sid.startswith(FN_PREFIX):
                vid = vec_cache.row_id(n)
                if vid > 0:
                    pos_vocab.setdefault(n.pos, len(pos_vocab))
                    res = (vid, pos_vocab[n.pos])
                    break
        ans_synth_cache[ans_str] = res
        return res

    def _get_stored_trees(content_str: str, sents: Sequence[str], split_at: int, layered: bool) -> List:
        if not layered and content_str in disambig_cache:
            mem.clear()
            for si, dtr in enumerate(disambig_cache[content_str]):
                mem._wire_record(mem._next_id, dtr, LAYER_CURRENT, {"sentence_index": si}, parent_nid=None)
                mem._next_id += 1
            eps = mem.trees(LAYER_CURRENT)
            for _st in eps:
                _st.vec = None
            return eps
        mem.clear()
        for si, s in enumerate(sents):
            tr = tree_cache[s]
            assert tr is not None
            layer = LAYER_LONG if (layered and si < split_at) else LAYER_CURRENT
            mem.store(tr, layer=layer, provenance={"sentence_index": si})
        eps = mem.trees(None)
        if not layered:
            disambig_cache[content_str] = [copy.deepcopy(st.tree) for st in eps]
        for _st in eps:
            _st.vec = None
        return eps

    if sdir := ((Path(shard_dir) / split) if (shard_dir is not None and max_rows is None and story_filter is None) else None):
        sdir.mkdir(parents=True, exist_ok=True)
    start_ri = 0
    saved_ex = 0
    saved_vecs = len(vec_cache._vecs)
    aux_done = False
    state_p = (sdir / "state.pkl") if sdir is not None else None
    if state_p is not None and state_p.exists():
        st_blob = pickle.loads(state_p.read_bytes())
        start_ri = int(st_blob["next_ri"])
        saved_ex = int(st_blob["saved_ex"])
        saved_vecs = int(st_blob["saved_vecs"])
        aux_done = bool(st_blob.get("aux_done", False))
        pos_vocab.update(st_blob["pos_vocab"])
        rel_vocab.update(st_blob["rel_vocab"])
        vec_cache._row_of = st_blob["row_of"]
        for vp in sorted(sdir.glob("vec_shard_*.npy")):
            arr = np.load(vp)
            vec_cache._vecs.extend(arr[i] for i in range(len(arr)))
        vec_cache._table = None
        vec_cache._table_tensor = None
        for ep_f in sorted(sdir.glob("ex_part_*.pkl")):
            examples.extend(pickle.loads(ep_f.read_bytes()))
        rng.setstate(st_blob["rng_state"])
        print(f"[shard] resumed {split} at row {start_ri}/{len(rows)} (examples={len(examples)}, vecs={len(vec_cache._vecs)}, aux_done={aux_done})")

    def _flush_shard(tag: str, next_ri: int, mark_aux: bool = False) -> None:
        nonlocal saved_ex, saved_vecs
        if sdir is None:
            return
        new_exs = examples[saved_ex:]
        if new_exs:
            (sdir / f"ex_part_{tag}.pkl").write_bytes(pickle.dumps(new_exs, protocol=pickle.HIGHEST_PROTOCOL))
            saved_ex = len(examples)
        if len(vec_cache._vecs) > saved_vecs:
            np.save(sdir / f"vec_shard_{tag}.npy", np.stack(vec_cache._vecs[saved_vecs:]))
            saved_vecs = len(vec_cache._vecs)
        tmp_st = sdir / "state.tmp"
        tmp_st.write_bytes(pickle.dumps({
            "next_ri": next_ri,
            "saved_ex": saved_ex,
            "saved_vecs": saved_vecs,
            "aux_done": mark_aux,
            "pos_vocab": pos_vocab,
            "rel_vocab": rel_vocab,
            "row_of": vec_cache._row_of,
            "rng_state": rng.getstate(),
        }, protocol=pickle.HIGHEST_PROTOCOL))
        tmp_st.replace(state_p)
        print(f"  [shard] saved {split} up to {next_ri}/{len(rows)} (examples={saved_ex}, vecs={saved_vecs}, aux_done={mark_aux})")

    for ri in range(start_ri, len(rows)):
        row = rows[ri]
        if ri > 0 and ri % 1000 == 0:
            print(f"  [build {split}] {ri}/{len(rows)} examples={len(examples)} vecs={len(vec_cache._vecs)}")
        if len(disambig_cache) > 64:
            disambig_cache.clear()
        q_tree = tree_cache.get(row["question"])
        if q_tree is None:
            if sdir is not None and (ri + 1) % shard_every == 0:
                _flush_shard(f"{ri + 1:05d}", ri + 1)
            continue
        sents = [s for s in iter_sentences(row["content"]) if tree_cache.get(s) is not None]
        if not sents:
            if sdir is not None and (ri + 1) % shard_every == 0:
                _flush_shard(f"{ri + 1:05d}", ri + 1)
            continue

        want_pull = (split == "train") and (rng.random() < pull_ratio) and len(sents) >= 3
        split_at = max(1, len(sents) - 2) if want_pull else len(sents)
        all_eps = _get_stored_trees(row["content"], sents, split_at, want_pull)

        if want_pull:
            cur_eps = [st for st in all_eps if st.layer == LAYER_CURRENT]
            full_graph = build_mind_graph(all_eps, q_tree, usvs, sw, vec_cache=vec_cache)
            cur_graph = build_mind_graph(cur_eps, q_tree, usvs, sw, vec_cache=vec_cache)
        else:
            full_graph = build_mind_graph(all_eps, q_tree, usvs, sw, vec_cache=vec_cache)
            cur_graph = None

        gold_toks = [t for t in normalize(row["answer"]).split() if t]
        root_idx, keep_tgt, keep_mask, best_sc = _find_best_subtree_target(full_graph, gold_toks, usvs, sw)
        fact_eps = fact_bank.retrieve(all_eps, q_tree, usvs, sw, k=2) if fact_bank is not None else []
        fact_pulled = False
        weak_root = False
        if root_idx is None:
            svid, spid = _ans_synth_target(row["answer"])
            if fact_eps:
                fg = build_mind_graph(all_eps + fact_eps, q_tree, usvs, sw, vec_cache=vec_cache)
                fr_idx, fk_tgt, fk_mask, f_sc = _find_best_subtree_target(fg, gold_toks, usvs, sw)
                if fr_idx is not None:
                    full_graph, root_idx, keep_tgt, keep_mask, best_sc = fg, fr_idx, fk_tgt, fk_mask, f_sc
                    fact_pulled = True
            if root_idx is None and svid >= 0:
                anchor_g = build_mind_graph(all_eps + fact_eps, q_tree, usvs, sw, vec_cache=vec_cache) if fact_eps else full_graph
                anc_idx = _find_best_fact_anchor(anchor_g, vec_cache, svid)
                if anc_idx is not None:
                    full_graph = anchor_g
                    root_idx = anc_idx
                    keep_tgt = [0.0] * len(full_graph.mem_nodes)
                    keep_mask = [0.0] * len(full_graph.mem_nodes)
                    best_sc = 0.0
                    fact_pulled = bool(fact_eps)
                    weak_root = True
            if root_idx is None:
                if sdir is not None and (ri + 1) % shard_every == 0:
                    _flush_shard(f"{ri + 1:05d}", ri + 1)
                continue

        needs_pull = False
        if cur_graph is not None:
            _, _, _, cur_sc = _find_best_subtree_target(cur_graph, gold_toks, usvs, sw)
            needs_pull = best_sc > cur_sc + 0.15

        is_synth = weak_root or (best_sc < 0.35) or (row.get("ex_or_im") == "implicit" and best_sc < 0.45)
        svid, spid = _ans_synth_target(row["answer"]) if (split == "train" and is_synth) else (-1, -1)
        if not weak_root:
            gm_tgt, gm_mask, gq_tgt = _compute_graft_targets(full_graph, root_idx, keep_tgt, keep_mask, gold_toks)
        else:
            gm_tgt = np.zeros(len(full_graph.mem_nodes), dtype=np.float32)
            gm_mask = np.zeros(len(full_graph.mem_nodes), dtype=np.float32)
            gq_tgt = np.zeros(max(1, len(full_graph.q_nodes)), dtype=np.float32)
        examples.append({
            "graph": _compact_graph(full_graph),
            "root_idx": root_idx,
            "keep_tgt": np.array(keep_tgt, dtype=np.float32),
            "keep_mask": np.array(keep_mask, dtype=np.float32),
            "graft_mem_tgt": gm_tgt,
            "graft_mem_mask": gm_mask,
            "graft_q_tgt": gq_tgt,
            "abstain": 0.0,
            "pull": 1.0 if (needs_pull or fact_pulled or (is_synth and bool(fact_eps))) else 0.0,
            "synth_tgt": 1.0 if (is_synth and svid >= 0) else 0.0,
            "synth_vec_id": svid,
            "synth_pos_id": spid,
            "gold_toks": gold_toks,
        })

        # Post-pull LAYER_FACT example when FactBank improves grounding on weak/implicit rows
        if not weak_root and split == "train" and fact_eps and (is_synth or best_sc < 0.45):
            fg = build_mind_graph(all_eps + fact_eps, q_tree, usvs, sw, vec_cache=vec_cache)
            fr_idx, fk_tgt, fk_mask, f_sc = _find_best_subtree_target(fg, gold_toks, usvs, sw)
            if fr_idx is not None and f_sc > best_sc + 0.05:
                fgm, fgm_m, fgq = _compute_graft_targets(fg, fr_idx, fk_tgt, fk_mask, gold_toks)
                examples.append({
                    "graph": _compact_graph(fg),
                    "root_idx": fr_idx,
                    "keep_tgt": np.array(fk_tgt, dtype=np.float32),
                    "keep_mask": np.array(fk_mask, dtype=np.float32),
                    "graft_mem_tgt": fgm,
                    "graft_mem_mask": fgm_m,
                    "graft_q_tgt": fgq,
                    "abstain": 0.0,
                    "pull": 0.0,
                    "synth_tgt": 1.0 if (f_sc < 0.35 and svid >= 0) else 0.0,
                    "synth_vec_id": svid if f_sc < 0.35 else -1,
                    "synth_pos_id": spid if f_sc < 0.35 else -1,
                    "gold_toks": gold_toks,
                })

        # Short 2-sentence window positive slice (bridges short vs long working memories)
        if not weak_root and split == "train" and len(all_eps) >= 3 and rng.random() < short_ratio:
            ep_idx = full_graph.mem_tree_idx[root_idx]
            if ep_idx < len(all_eps):
                other_i = (ep_idx - 1) if ep_idx > 0 else (ep_idx + 1)
                short_eps = sorted({ep_idx, other_i})
                sg = build_mind_graph([all_eps[k] for k in short_eps], q_tree, usvs, sw, vec_cache=vec_cache)
                sr_idx, sk_tgt, sk_mask, _ = _find_best_subtree_target(sg, gold_toks, usvs, sw)
                if sr_idx is not None:
                    sgm, sgm_m, sgq = _compute_graft_targets(sg, sr_idx, sk_tgt, sk_mask, gold_toks)
                    examples.append({
                        "graph": _compact_graph(sg),
                        "root_idx": sr_idx,
                        "keep_tgt": np.array(sk_tgt, dtype=np.float32),
                        "keep_mask": np.array(sk_mask, dtype=np.float32),
                        "graft_mem_tgt": sgm,
                        "graft_mem_mask": sgm_m,
                        "graft_q_tgt": sgq,
                        "abstain": 0.0,
                        "pull": 0.0,
                        "synth_tgt": 1.0 if (is_synth and svid >= 0) else 0.0,
                        "synth_vec_id": svid,
                        "synth_pos_id": spid,
                        "gold_toks": gold_toks,
                    })

        if cur_graph is not None and needs_pull:
            examples.append({
                "graph": _compact_graph(cur_graph),
                "root_idx": -1,
                "keep_tgt": np.zeros(len(cur_graph.mem_nodes), dtype=np.float32),
                "abstain": 1.0,
                "pull": 1.0,
                "gold_toks": [],
            })

        if rng.random() < neg_ratio and len(all_contents) > 1:
            wrong_c = rng.choice(all_contents)
            if wrong_c != row["content"]:
                wsents = [s for s in iter_sentences(wrong_c) if tree_cache.get(s) is not None][:8]
                if wsents:
                    weps = _get_stored_trees(wrong_c, wsents, len(wsents), False)
                    if split == "train" and len(weps) > 2 and rng.random() < 0.3:
                        weps = weps[:2]
                    ng = build_mind_graph(weps, q_tree, usvs, sw, vec_cache=vec_cache)
                    examples.append({
                        "graph": _compact_graph(ng),
                        "root_idx": -1,
                        "keep_tgt": np.zeros(len(ng.mem_nodes), dtype=np.float32),
                        "abstain": 1.0,
                        "pull": 0.0,
                        "gold_toks": [],
                    })

        if sdir is not None and (ri + 1) % shard_every == 0:
            _flush_shard(f"{ri + 1:05d}", ri + 1)

    if sdir is not None and start_ri < len(rows) and not aux_done and len(rows) % shard_every != 0:
        _flush_shard(f"{len(rows):05d}", len(rows))

    if include_aux and max_rows is None and not aux_done:
        for _ax in _add_short_calibration_examples(usvs, sw, vec_cache, pos_vocab, rel_vocab, n_episodes=cal_n, seed=999):
            _ax["graph"] = _compact_graph(_ax["graph"])
            examples.append(_ax)
        for _ax in _add_usvs_composition_examples(usvs, sw, vec_cache, pos_vocab, rel_vocab, ans_reader, n_examples=comp_n, seed=777):
            _ax["graph"] = _compact_graph(_ax["graph"])
            examples.append(_ax)
        if sdir is not None:
            _flush_shard("z_aux", len(rows), mark_aux=True)

    return examples, pos_vocab, rel_vocab


def save_graph_dataset(path: Path, train_ex: List[dict], valid_ex: List[dict], pos_vocab: dict, rel_vocab: dict, vec_table: np.ndarray) -> None:
    def _strip(exs: List[dict]):
        for ex in exs:
            ex["graph"].vec_cache = None
    _strip(train_ex)
    _strip(valid_ex)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(
            {
                "train": train_ex,
                "valid": valid_ex,
                "pos_vocab": pos_vocab,
                "rel_vocab": rel_vocab,
                "vec_table": vec_table,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    tmp.replace(path)


def evaluate_examples(net: MindLoopNet, examples: Sequence[dict], vec_table: torch.Tensor, abstain_thr: float = 0.5) -> dict:
    net.eval()
    dev = next(net.parameters()).device
    pos_rl, pos_f1, all_rl, all_f1 = [], [], [], []
    neg_ok, neg_n = 0, 0
    pos_cov, pos_n = 0, 0
    ep_ok, ep_root_ok, synth_fires, steps_list = 0, 0, 0, []
    with torch.no_grad():
        if vec_table.device == dev:
            proj_table = net.usvs_proj(vec_table)
        else:
            proj_table = torch.cat(
                [net.usvs_proj(vec_table[i:i + 4096].to(dev)) for i in range(0, vec_table.shape[0], 4096)],
                dim=0,
            )
        for ex in examples:
            g: MindGraph = ex["graph"]
            out = net(g, steps=None, proj_table=proj_table, raw_table=vec_table, compute_synth_vec=False)
            steps_list.append(int(out.steps_run))
            if out.synth_gate is not None and float(torch.sigmoid(out.synth_gate).item()) >= 0.55:
                synth_fires += 1
            ab_p = float(torch.sigmoid(out.abstain_logit).item())
            best_i = int(torch.argmax(out.root_logits).item()) if len(g.mem_nodes) > 0 else None
            pred_abs = (ab_p >= abstain_thr) or (best_i is None)
            if ex["abstain"] > 0.5:
                neg_n += 1
                if pred_abs:
                    neg_ok += 1
                continue
            pos_n += 1
            if best_i is not None and ex["root_idx"] >= 0 and g.mem_tree_idx[best_i] == g.mem_tree_idx[ex["root_idx"]]:
                ep_ok += 1
                if best_i == ex["root_idx"]:
                    ep_root_ok += 1
            if pred_abs:
                all_rl.append(0.0)
                all_f1.append(0.0)
                continue
            pos_cov += 1
            kprobs = torch.sigmoid(out.keep_logits).tolist()
            gm_probs = torch.sigmoid(out.graft_mem_logits).tolist() if out.graft_mem_logits is not None else None
            gq_probs = torch.sigmoid(out.graft_q_logits).tolist() if out.graft_q_logits is not None else None
            wt = assemble_working_tree(g, best_i, kprobs, graft_mem_probs=gm_probs, graft_q_probs=gq_probs)
            ns = sorted((n for n, _, _ in walk(wt.root) if n.token_index is not None), key=lambda x: x.token_index)
            ptoks = [n.token for n in ns]
            rl, f1 = rouge_l_and_f1(ptoks, ex["gold_toks"])
            pos_rl.append(rl)
            pos_f1.append(f1)
            all_rl.append(rl)
            all_f1.append(f1)
    return {
        "n_pos": pos_n,
        "coverage": round(pos_cov / max(1, pos_n), 4),
        "ep_acc": round(ep_ok / max(1, pos_n), 4),
        "oracle_ep_root_acc": round(ep_root_ok / max(1, ep_ok), 4),
        "mean_steps": round(float(np.mean(steps_list)) if steps_list else 0.0, 2),
        "synth_fires": synth_fires,
        "rouge_l_all": round(float(np.mean(all_rl)) if all_rl else 0.0, 4),
        "rouge_l_answered": round(float(np.mean(pos_rl)) if pos_rl else 0.0, 4),
        "f1_all": round(float(np.mean(all_f1)) if all_f1 else 0.0, 4),
        "neg_abstain_acc": round(neg_ok / max(1, neg_n), 4),
        "n_neg": neg_n,
    }


def _metric_score(vm: dict) -> float:
    cov_pen = 0.0 if vm.get("coverage", 0.0) >= 0.70 else -0.25
    return float(vm["rouge_l_all"]) + 0.25 * float(vm["neg_abstain_acc"]) + cov_pen


def _load_resume_weights(net: MindLoopNet, resume_path: str) -> dict:
    try:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(resume_path, map_location="cpu")
    old_sd = ckpt["model_state"]
    new_sd = net.state_dict()
    for k, v in old_sd.items():
        if k in new_sd:
            if v.shape == new_sd[k].shape:
                new_sd[k].copy_(v)
            elif len(v.shape) == 2 and v.shape[1] == new_sd[k].shape[1] and v.shape[0] <= new_sd[k].shape[0]:
                new_sd[k][:v.shape[0]].copy_(v)
    net.load_state_dict(new_sd)
    return ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--graphs-only", action="store_true")
    ap.add_argument("--trial-small", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--max-hops", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-valid", type=int, default=None)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--start-epoch", type=int, default=None)
    ap.add_argument("--last-out", type=str, default=None)
    ap.add_argument("--rebuild-graphs", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--cpu-table", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--cache-dir", type=str, default=str(RUN_DIR))
    ap.add_argument("--fact-bank", type=str, default=str(DEFAULT_FACT_BANK))
    ap.add_argument("--out", type=str, default=str(DEFAULT_MIND_CKPT))
    args = ap.parse_args()
    torch.set_num_threads(max(1, args.threads))
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_str)
    if device.type == "cuda" and torch.cuda.is_available():
        print(f"[device] using {device} ({torch.cuda.get_device_name(0)})")
    else:
        print(f"[device] using {device}")

    import gc
    import shutil

    t0 = time.time()
    cdir = Path(args.cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    shard_root = cdir / "shards_v7"
    if args.rebuild_graphs and shard_root.exists():
        shutil.rmtree(shard_root, ignore_errors=True)
    cache_path = cdir / (TRIAL_GRAPHS_PKL.name if args.trial_small else GRAPHS_PKL.name)
    if cache_path.exists() and not args.rebuild_graphs and args.max_train is None and args.max_valid is None:
        with open(cache_path, "rb") as f:
            blob = pickle.load(f)
        train_ex, valid_ex = blob["train"], blob["valid"]
        pos_vocab, rel_vocab = blob["pos_vocab"], blob["rel_vocab"]
        vec_table = torch.from_numpy(blob["vec_table"])
        d_axes = int(vec_table.shape[1])
        del blob
        gc.collect()
        print(f"[data] loaded cached graphs ({cache_path.name}) train={len(train_ex)} valid={len(valid_ex)} unique_vecs={vec_table.shape[0]} in {time.time() - t0:.1f}s")
    else:
        tree_cache = prepare_tree_cache(workers=args.workers)
        if args.prep_only:
            return
        from nsm_ct.ground.usvs import load_usvs
        usvs = load_usvs(str(ROOT / "data" / "usvs"))
        sw = np.sqrt(axis_weights(usvs)).astype(np.float32)
        d_axes = len(usvs.axes)
        fb = FactBank.load(args.fact_bank, usvs, sw) if (args.fact_bank and Path(args.fact_bank).exists()) else None
        if fb is not None:
            print(f"[fact_bank] loaded {len(fb.trees)} LAYER_FACT trees from {args.fact_bank}")

        vec_cache = UsvsVecCache(usvs, sw)
        if args.trial_small:
            train_ex, pos_vocab, rel_vocab = build_examples(
                "train", tree_cache, usvs, sw, vec_cache,
                neg_ratio=0.35, story_filter=TRIAL_TRAIN_STORIES, include_aux=True, cal_n=180, comp_n=140, seed=42,
                fact_bank=fb,
            )
            valid_ex, pos_v2, rel_v2 = build_examples(
                "valid", tree_cache, usvs, sw, vec_cache,
                neg_ratio=0.30, pull_ratio=0.0, short_ratio=0.0,
                story_filter=TRIAL_VALID_STORIES, include_aux=False, seed=101,
                fact_bank=fb,
            )
        else:
            tr_scale = args.max_train or 8548
            train_ex, pos_vocab, rel_vocab = build_examples(
                "train", tree_cache, usvs, sw, vec_cache,
                max_rows=args.max_train,
                cal_n=max(500, int(tr_scale * 0.25)),
                comp_n=max(500, int(tr_scale * 0.20)),
                shard_dir=shard_root if (args.max_train is None and args.max_valid is None) else None,
                seed=42,
                fact_bank=fb,
            )
            valid_ex, pos_v2, rel_v2 = build_examples(
                "valid", tree_cache, usvs, sw, vec_cache,
                include_aux=False, max_rows=args.max_valid,
                shard_dir=shard_root if (args.max_train is None and args.max_valid is None) else None,
                seed=101,
                fact_bank=fb,
            )
        del fb
        for k in pos_v2:
            pos_vocab.setdefault(k, len(pos_vocab))
        for k in rel_v2:
            rel_vocab.setdefault(k, len(rel_vocab))
        del tree_cache, usvs
        gc.collect()

        n_v = len(vec_cache._vecs)
        vec_np = np.empty((n_v, d_axes), dtype=np.float32)
        for vi in range(n_v):
            vec_np[vi] = vec_cache._vecs[vi]
            vec_cache._vecs[vi] = None
        del vec_cache
        gc.collect()
        if args.max_train is None and args.max_valid is None:
            save_graph_dataset(cache_path, train_ex, valid_ex, pos_vocab, rel_vocab, vec_np)
        vec_table = torch.from_numpy(vec_np)
        del vec_np
        gc.collect()
        print(f"[data] built train={len(train_ex)} valid={len(valid_ex)} unique_vecs={vec_table.shape[0]} in {time.time() - t0:.1f}s")

    if args.graphs_only:
        return

    net = MindLoopNet(
        d_axes=d_axes,
        pos_vocab=pos_vocab,
        rel_vocab=rel_vocab,
        d_model=args.d_model,
        max_hops=args.max_hops,
    )
    resume_ckpt: Optional[dict] = None
    if args.resume and Path(args.resume).exists():
        resume_ckpt = _load_resume_weights(net, args.resume)
        print(f"[init] resumed weights from {args.resume}")
    else:
        def _ex_ids(ex):
            g = ex["graph"]
            parts = [g.mem_vec_ids, g.q_vec_ids]
            if g.mem_cand_ids is not None and g.mem_cand_ids.size > 0:
                parts.append(g.mem_cand_ids.ravel())
            if g.q_cand_ids is not None and g.q_cand_ids.size > 0:
                parts.append(g.q_cand_ids.ravel())
            return np.concatenate(parts)

        tr_ids = np.unique(np.concatenate([_ex_ids(ex) for ex in train_ex]))
        tr_vecs = vec_table[torch.from_numpy(tr_ids)].to(device)
        k_svd = min(net.usvs_dim, tr_vecs.shape[0], tr_vecs.shape[1])
        if k_svd > 0:
            with torch.no_grad():
                _u, _s, v_svd = torch.svd_lowrank(tr_vecs, q=k_svd, niter=4)
                net.usvs_proj.weight[:k_svd].copy_(v_svd.T.cpu())
            print(f"[init] SVD-initialized usvs_proj ({k_svd}x{d_axes}) from {len(tr_ids)} train vectors")
        del tr_vecs
        if device.type == "cuda":
            torch.cuda.empty_cache()
    net = net.to(device)
    if device.type == "cuda" and not args.cpu_table:
        vec_table = vec_table.to(device)
        print(f"[device] vec_table ({tuple(vec_table.shape)}) pinned on {device}")

    usvs_params = [p for n, p in net.named_parameters() if n == "usvs_proj.weight"]
    other_params = [p for n, p in net.named_parameters() if n != "usvs_proj.weight"]
    opt = torch.optim.AdamW(
        [
            {"params": usvs_params, "lr": args.lr * 0.1, "weight_decay": 0.10},
            {"params": other_params, "lr": args.lr, "weight_decay": 5e-3},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    best_score = -1.0
    start_ep = 1
    rng = random.Random(7)
    if resume_ckpt is not None:
        if "best_score" in resume_ckpt:
            best_score = float(resume_ckpt["best_score"])
        else:
            metrics_p = Path(args.out).parent / "valid_best_metrics.json"
            if metrics_p.exists():
                best_score = _metric_score(json.loads(metrics_p.read_text()))
        if args.start_epoch is not None:
            start_ep = max(1, int(args.start_epoch))
        elif "epoch" in resume_ckpt:
            start_ep = int(resume_ckpt["epoch"]) + 1
        if "opt_state" in resume_ckpt and "sched_state" in resume_ckpt:
            opt.load_state_dict(resume_ckpt["opt_state"])
            sched.load_state_dict(resume_ckpt["sched_state"])
        elif start_ep > 1:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(start_ep - 1):
                    sched.step()
        if "rng_state" in resume_ckpt:
            rng.setstate(resume_ckpt["rng_state"])
        else:
            for _ in range(start_ep - 1):
                rng.shuffle(train_ex)
        print(
            f"[init] resume state: start_ep={start_ep}/{args.epochs} best_score={best_score:.4f} "
            f"opt_restored={'opt_state' in resume_ckpt}"
        )

    out_p = Path(args.out)
    last_path = Path(args.last_out) if args.last_out else out_p.with_name(out_p.stem.replace("_best", "") + "_last.pt")
    prog_path = out_p.parent / "train_progress.jsonl"
    bs = max(1, args.batch_size)
    n_batches = max(1, (len(train_ex) + bs - 1) // bs)
    for ep in range(start_ep, args.epochs + 1):
        net.train()
        rng.shuffle(train_ex)
        tot_loss, n_steps = 0.0, 0
        t_ep = time.time()
        ponder_w = 0.001 if ep >= 5 else 0.0
        for b_idx, start in enumerate(range(0, len(train_ex), bs), 1):
            batch = list(train_ex[start:start + bs])
            if not batch:
                continue
            opt.zero_grad()
            # Project only the unique vectors referenced by this mini-batch cleanly
            b_parts = []
            for ex in batch:
                g = ex["graph"]
                b_parts.extend((g.mem_vec_ids, g.q_vec_ids))
                if g.mem_cand_ids is not None and g.mem_cand_ids.size > 0:
                    b_parts.append(g.mem_cand_ids.ravel())
                if g.q_cand_ids is not None and g.q_cand_ids.size > 0:
                    b_parts.append(g.q_cand_ids.ravel())
            all_ids = np.unique(np.concatenate(b_parts))
            raw_sub = vec_table[torch.from_numpy(all_ids).to(vec_table.device)].to(device)
            proj_sub = net.usvs_proj(raw_sub)

            batch_losses: List[torch.Tensor] = []
            for ex in batch:
                g: MindGraph = ex["graph"]
                # Remap view onto mini-batch proj_sub using vectorized searchsorted
                g_m_orig, g_q_orig = g.mem_vec_ids, g.q_vec_ids
                g_mc_orig, g_qc_orig = g.mem_cand_ids, g.q_cand_ids
                g.mem_vec_ids = np.searchsorted(all_ids, g_m_orig).astype(np.int64)
                g.q_vec_ids = np.searchsorted(all_ids, g_q_orig).astype(np.int64)
                if g_mc_orig is not None and g_mc_orig.size > 0:
                    g.mem_cand_ids = np.searchsorted(all_ids, g_mc_orig).astype(np.int64)
                if g_qc_orig is not None and g_qc_orig.size > 0:
                    g.q_cand_ids = np.searchsorted(all_ids, g_qc_orig).astype(np.int64)
                want_svec = ex.get("synth_tgt", 0.0) > 0.5 and int(ex.get("synth_vec_id", -1)) >= 0
                try:
                    tr_idx = ex["root_idx"] if (ex["abstain"] < 0.5 and not ex.get("skip_root", False)) else None
                    out = net(
                        g,
                        teacher_root_idx=tr_idx,
                        steps=args.max_hops,
                        proj_table=proj_sub,
                        raw_table=raw_sub,
                        compute_synth_vec=want_svec,
                    )
                finally:
                    g.mem_vec_ids, g.q_vec_ids = g_m_orig, g_q_orig
                    g.mem_cand_ids, g.q_cand_ids = g_mc_orig, g_qc_orig

                loss = F.binary_cross_entropy_with_logits(
                    out.abstain_logit,
                    torch.tensor(ex["abstain"], dtype=torch.float32, device=device),
                    pos_weight=torch.tensor(1.15, device=device),
                )
                if out.pull_logits:
                    loss = loss + 0.35 * F.binary_cross_entropy_with_logits(
                        out.pull_logits[0],
                        torch.tensor(ex["pull"], dtype=torch.float32, device=device),
                    )
                if ex["abstain"] < 0.5 and ex["root_idx"] >= 0 and not ex.get("skip_root", False):
                    r_tgt = torch.tensor(ex["root_idx"], dtype=torch.long, device=device)
                    ep_tgt = torch.tensor(g.mem_tree_idx[ex["root_idx"]], dtype=torch.long, device=device)

                    # Differentiable adaptive-halting mixture across episode steps (trains halt_head cleanly)
                    if out.halt_logits and out.step_ep_logits and len(out.halt_logits) >= 2:
                        remain = torch.tensor(1.0, device=device)
                        ponder_loss = torch.tensor(0.0, device=device)
                        exp_steps = torch.tensor(0.0, device=device)
                        t_tot = len(out.halt_logits)
                        for ti in range(1, t_tot):
                            if ti < t_tot - 1:
                                h_p = torch.sigmoid(out.halt_logits[ti])
                                p_t = remain * h_p
                                remain = remain * (1.0 - h_p)
                            else:
                                p_t = remain
                            step_ep = F.cross_entropy(out.step_ep_logits[ti].unsqueeze(0), ep_tgt.unsqueeze(0))
                            ponder_loss = ponder_loss + p_t * step_ep
                            exp_steps = exp_steps + p_t * float(ti + 1)
                        loss = loss + 0.5 * ponder_loss + ponder_w * exp_steps

                    loss = loss + F.cross_entropy(out.root_logits.unsqueeze(0), r_tgt.unsqueeze(0), label_smoothing=0.05)
                    if out.ep_logits is not None and len(out.ep_logits) > int(ep_tgt.item()):
                        loss = loss + 0.75 * F.cross_entropy(out.ep_logits.unsqueeze(0), ep_tgt.unsqueeze(0), label_smoothing=0.05)
                    k_tgt = torch.from_numpy(ex["keep_tgt"]).to(device)
                    km = torch.from_numpy(ex["keep_mask"]).to(device)
                    if ex["keep_mask"].any():
                        bce_k = F.binary_cross_entropy_with_logits(out.keep_logits, k_tgt, reduction="none")
                        loss = loss + 0.75 * (bce_k * km).sum() / km.sum().clamp(min=1.0)
                    if out.graft_mem_logits is not None and "graft_mem_mask" in ex and ex["graft_mem_mask"].any():
                        gmt = torch.from_numpy(ex["graft_mem_tgt"]).to(device)
                        gmm = torch.from_numpy(ex["graft_mem_mask"]).to(device)
                        bce_gm = F.binary_cross_entropy_with_logits(out.graft_mem_logits, gmt, reduction="none")
                        loss = loss + 0.50 * (bce_gm * gmm).sum() / gmm.sum().clamp(min=1.0)
                    if out.graft_q_logits is not None and "graft_q_tgt" in ex and len(g.q_is_unk) > 0:
                        gqt = torch.from_numpy(ex["graft_q_tgt"]).to(device)
                        gqm = (1.0 - torch.from_numpy(g.q_is_unk).to(device)).clamp(min=0.0)
                        if gqm.any() and len(gqt) == len(out.graft_q_logits):
                            bce_gq = F.binary_cross_entropy_with_logits(out.graft_q_logits, gqt, reduction="none")
                            loss = loss + 0.50 * (bce_gq * gqm).sum() / gqm.sum().clamp(min=1.0)
                if ex["abstain"] < 0.5 and out.synth_gate is not None:
                    stgt = torch.tensor(ex.get("synth_tgt", 0.0), dtype=torch.float32, device=device)
                    loss = loss + 0.4 * F.binary_cross_entropy_with_logits(
                        out.synth_gate,
                        stgt,
                        pos_weight=torch.tensor(1.5, device=device),
                    )
                    svid = int(ex.get("synth_vec_id", -1))
                    spid = int(ex.get("synth_pos_id", -1))
                    if want_svec and out.synth_vec is not None and svid >= 0:
                        g_v = vec_table[svid].to(device)
                        loss = loss + (1.0 - F.cosine_similarity(out.synth_vec.unsqueeze(0), g_v.unsqueeze(0)).squeeze())
                        if spid >= 0 and out.synth_pos_logits is not None:
                            loss = loss + 0.5 * F.cross_entropy(
                                out.synth_pos_logits.unsqueeze(0),
                                torch.tensor([spid], dtype=torch.long, device=device),
                            )
                batch_losses.append(loss)
                tot_loss += float(loss.item())
                n_steps += 1

            (torch.stack(batch_losses).mean()).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if b_idx % 50 == 0 or b_idx == n_batches:
                print(
                    f"  [ep {ep}/{args.epochs} batch {b_idx}/{n_batches}] "
                    f"loss={tot_loss / max(1, n_steps):.4f} ({time.time() - t_ep:.0f}s)"
                )
        sched.step()
        if ep % max(1, args.eval_every) != 0 and ep != args.epochs:
            print(f"[ep {ep}/{args.epochs}] loss={tot_loss / max(1, n_steps):.4f} ({time.time() - t_ep:.1f}s)")
            continue
        val_metrics = evaluate_examples(net, valid_ex, vec_table)
        tr_str = ""
        if args.trial_small and (ep in (1, 5, 10, 15, 20) or ep == args.epochs):
            tr_eval = evaluate_examples(net, [e for e in train_ex if not e.get("skip_root", False)], vec_table)
            tr_str = f" train={json.dumps(tr_eval)}"
        score = _metric_score(val_metrics)
        print(
            f"[ep {ep}/{args.epochs}] loss={tot_loss / max(1, n_steps):.4f} "
            f"({time.time() - t_ep:.1f}s) valid={json.dumps(val_metrics)}{tr_str}"
        )
        if score > best_score:
            best_score = score
            net.save(args.out)
            (out_p.parent / "valid_best_metrics.json").write_text(json.dumps(val_metrics, indent=2))
            print(f"  -> saved new best checkpoint to {args.out}")
        last_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_last = last_path.with_suffix(".tmp")
        torch.save({
            "config": {
                "d_axes": net.d_axes,
                "pos_vocab": net.pos_vocab,
                "rel_vocab": net.rel_vocab,
                "d_model": net.d_model,
                "score": net.max_hops,
            },
            "model_state": net.state_dict(),
            "opt_state": opt.state_dict(),
            "sched_state": sched.state_dict(),
            "epoch": ep,
            "best_score": best_score,
            "rng_state": rng.getstate(),
        }, str(tmp_last))
        tmp_last.replace(last_path)
        with open(prog_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps({
                "ep": ep,
                "loss": round(tot_loss / max(1, n_steps), 4),
                "secs": round(time.time() - t_ep, 1),
                "score": round(score, 4),
                "best_score": round(best_score, 4),
                "valid": val_metrics,
            }) + "\n")


if __name__ == "__main__":
    main()
