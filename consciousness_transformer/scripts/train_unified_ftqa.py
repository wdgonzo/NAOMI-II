"""Train & evaluate UnifiedThoughtLoop at full FairytaleQA scale (CPU or Colab CUDA GPU).

Uses a compact deduplicated USVS vector table (float16 on CUDA) + packed mini-batch
loss_batch() so all ~8.5k train + ~1k valid FairytaleQA graphs fit comfortably in
Colab T4/L4 RAM/VRAM and train in minutes. Evaluates on valid.json by default; test.json
is never touched unless explicitly requested with --eval-only --eval-split test.
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.decoder import NaomiDecoder  # noqa: E402
from naomi.encoder import NaomiEncoder  # noqa: E402
from naomi.reader import _sense_space, normalize  # noqa: E402
from naomi.thought_loop import (  # noqa: E402
    BRIDGE_RELS,
    Source,
    UnifiedThoughtLoop,
    _attach_cross_source_bridges,
    _node_usvs_vector,
    encode_context,
)
from naomi.tree import walk  # noqa: E402
from naomi.types import KIND_NAME, REL_ROOT, REL_UNATTACHED, Tree  # noqa: E402
from nsm_ct.corpus_text import iter_sentences  # noqa: E402


ENCODER_CKPT = ROOT / "runs" / "naomi_encoder" / "usvs3_scaled_best.pt"
FTQA_DATA_DIR = ROOT / "data" / "fairytaleqa_full"
FTQA_TREE_CACHE = ROOT / "runs" / "naomi_mind" / "fairytaleqa_trees.pkl"


def _rouge_l_and_f1(pred_toks: Sequence[str], gold_toks: Sequence[str]) -> Tuple[float, float]:
    if not pred_toks or not gold_toks:
        return 0.0, 0.0
    m, n = len(pred_toks), len(gold_toks)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            cur = dp[j]
            if pred_toks[i - 1] == gold_toks[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    lcs = dp[n]
    p_l, r_l = lcs / m, lcs / n
    rl = (2.0 * p_l * r_l / (p_l + r_l)) if (p_l + r_l) > 0 else 0.0

    pred_c: Dict[str, int] = {}
    for t in pred_toks:
        pred_c[t] = pred_c.get(t, 0) + 1
    gold_c: Dict[str, int] = {}
    for t in gold_toks:
        gold_c[t] = gold_c.get(t, 0) + 1
    ov = sum(min(pred_c[t], gold_c[t]) for t in pred_c if t in gold_c)
    if ov == 0:
        return rl, 0.0
    p_f, r_f = ov / m, ov / n
    return rl, (2.0 * p_f * r_f / (p_f + r_f))


def _text_metrics(pred_text: str, gold_text: str) -> Tuple[float, float]:
    return _rouge_l_and_f1(
        [t for t in normalize(pred_text).split() if t],
        [t for t in normalize(gold_text).split() if t],
    )


def _decode_ws(ws, decoder: Optional[NaomiDecoder]) -> str:
    ans_tree = ws.answer_tree()
    if ans_tree is None:
        return ""
    if decoder is not None:
        res = decoder.decode_tree(ans_tree)
        if res.text:
            return res.text
    toks = [
        n.token
        for n, _, _ in sorted(
            walk(ans_tree.root),
            key=lambda x: (x[0].token_index if x[0].token_index is not None else 9999),
        )
        if n.token
    ]
    return " ".join(toks)


class CompactVecTable:
    """Deduplicated USVS vector store kept compact on CPU/CUDA (indexable in O(N))."""

    def __init__(self, dim: int):
        self.dim = dim
        self._key_to_id: Dict[Tuple[str, ...], int] = {(): 0}
        self._vecs: List[np.ndarray] = [np.zeros(dim, dtype=np.float32)]
        self._tensor: Optional[torch.Tensor] = None

    def row_id(self, node, usvs) -> int:
        if node.sense:
            key: Tuple[str, ...] = (node.sense,)
        elif node.senses:
            key = tuple(node.senses[:3])
        else:
            return 0
        if key not in self._key_to_id:
            v = _node_usvs_vector(node, usvs)
            if float(np.linalg.norm(v)) < 1e-8:
                self._key_to_id[key] = 0
                return 0
            self._key_to_id[key] = len(self._vecs)
            self._vecs.append(v.astype(np.float32))
            self._tensor = None
        return self._key_to_id[key]

    def pin(self, device: torch.device) -> torch.Tensor:
        want_idx = device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else None)
        if self._tensor is None or self._tensor.device.type != device.type or self._tensor.device.index != want_idx:
            arr = np.stack(self._vecs, axis=0)
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            self._tensor = torch.tensor(arr, dtype=dtype, device=device)
        return self._tensor

    def gather(self, vids: Sequence[int], device: torch.device) -> torch.Tensor:
        if not vids:
            return torch.zeros((0, self.dim), dtype=torch.float32, device=device)
        tbl = self.pin(device)
        idx = torch.tensor(vids, dtype=torch.long, device=device)
        return tbl[idx].float()

    def randomize(self, seed: int = 0) -> None:
        """USVS control: each concept keeps its own fixed point but the point means nothing."""
        g = np.random.default_rng(seed)
        for i in range(1, len(self._vecs)):
            v = np.zeros(self.dim, dtype=np.float32)
            ix = g.choice(self.dim, int((self._vecs[i] != 0).sum()), replace=False)
            v[ix] = g.standard_normal(len(ix))
            self._vecs[i] = v / np.linalg.norm(v)
        self._tensor = None

    def state_dict_compact(self) -> dict:
        return {
            "dim": self.dim,
            "key_to_id": self._key_to_id,
            "vecs_f16": np.stack(self._vecs, axis=0).astype(np.float16),
        }

    @classmethod
    def from_compact(cls, blob: dict) -> "CompactVecTable":
        obj = cls(int(blob["dim"]))
        obj._key_to_id = blob["key_to_id"]
        arr = blob["vecs_f16"]
        obj._vecs = [arr[i].astype(np.float32) for i in range(len(arr))]
        return obj


def _build_sources_and_vids(
    sent_trees: Sequence[Tuple[str, Tree]],
    q_tree: Tree,
    vec_table: CompactVecTable,
    usvs,
) -> Tuple[List[Source], List[int], List[int]]:
    sources: List[Source] = []
    vids: List[int] = []
    q_vids: List[int] = []
    tbl = vec_table._vecs
    vecs_local: List[np.ndarray] = []

    for prov, tree in sent_trees:
        for n, _, _ in walk(tree.root):
            ref = n.lemma if n.kind == KIND_NAME else None
            sources.append(Source(n, str(prov), ref, True))
            vid = vec_table.row_id(n, usvs)
            vids.append(vid)
            vecs_local.append(tbl[vid])

    for n, _, _ in walk(q_tree.root):
        ref = n.lemma if n.kind == KIND_NAME else None
        vid = vec_table.row_id(n, usvs)
        sources.append(Source(n, "question", ref, False))
        vids.append(vid)
        q_vids.append(vid)
        vecs_local.append(tbl[vid])

    indices = {id(s.node): i for i, s in enumerate(sources)}
    for s in sources:
        s.links = [(indices[id(c)], c.rel) for c in s.node.children if id(c) in indices]
    v_mat = np.stack(vecs_local, axis=0) if vecs_local else np.zeros((0, vec_table.dim), dtype=np.float32)
    _attach_cross_source_bridges(sources, v_mat)
    return sources, vids, q_vids


def _find_best_subtree_in_sources(
    sources: Sequence[Source],
    gold_toks: Sequence[str],
) -> Tuple[Optional[int], List[int], float]:
    n_ev = sum(1 for s in sources if s.evidence)
    if n_ev == 0 or not gold_toks:
        return None, [], 0.0
    id_to_idx = {id(sources[i].node): i for i in range(n_ev)}
    children_of: List[List[int]] = [[] for _ in range(n_ev)]
    parent_of = [-1] * n_ev
    depth_of = [0] * n_ev
    for i in range(n_ev):
        for ch in sources[i].node.children:
            ci = id_to_idx.get(id(ch))
            if ci is not None:
                children_of[i].append(ci)
                parent_of[ci] = i
    for i in range(n_ev):
        if parent_of[i] == -1:
            stk = [(i, 0)]
            while stk:
                cur, d = stk.pop()
                depth_of[cur] = d
                for ch in children_of[cur]:
                    stk.append((ch, d + 1))

    sub_nodes: List[List[int]] = [[] for _ in range(n_ev)]
    for i in range(n_ev - 1, -1, -1):
        sub_nodes[i].append(i)
        for ch in children_of[i]:
            sub_nodes[i].extend(sub_nodes[ch])

    gold_set = set(gold_toks)
    best_idx: Optional[int] = None
    best_key: Tuple[float, int, int] = (-1.0, -1, -1)
    best_sc = 0.0
    best_keep: List[int] = []

    for i in range(n_ev):
        nd_i = sources[i].node
        if nd_i.rel == REL_UNATTACHED or nd_i.token_index is None:
            continue
        keep_set = {i}
        for j in sub_nodes[i]:
            nd_j = sources[j].node
            if normalize(nd_j.token or "") in gold_set or normalize(nd_j.lemma or "") in gold_set:
                cur = j
                while cur != -1 and cur != i:
                    keep_set.add(cur)
                    cur = parent_of[cur]
        allowed = {i}
        stk = [i]
        while stk:
            cur = stk.pop()
            for ch in children_of[cur]:
                if ch in keep_set and sources[ch].node.rel != REL_UNATTACHED:
                    allowed.add(ch)
                    stk.append(ch)
        ns = sorted(
            (sources[j].node for j in allowed if sources[j].node.token_index is not None),
            key=lambda x: x.token_index,
        )
        ptoks = [normalize(x.token or "") for x in ns if normalize(x.token or "")]
        rl, f1 = _rouge_l_and_f1(ptoks, gold_toks)
        sc = 0.55 * rl + 0.45 * f1
        key = (round(sc, 4), -len(sub_nodes[i]), depth_of[i])
        if key > best_key:
            best_key = key
            best_sc = sc
            best_idx = i
            best_keep = sorted(j for j in allowed if j != i)

    if best_idx is None or best_sc < 0.08:
        return None, [], best_sc
    return best_idx, best_keep, best_sc


def _build_split_examples(
    split: str,
    tree_cache: Dict[str, Optional[Tree]],
    encoder: Optional[NaomiEncoder],
    vec_table: CompactVecTable,
    usvs,
    *,
    max_rows: Optional[int],
    neg_ratio: float,
    keep_trees: bool,
    seed: int,
) -> Tuple[List[dict], List[dict], dict]:
    rows = [json.loads(line) for line in open(FTQA_DATA_DIR / f"{split}.json", encoding="utf-8")]
    if max_rows is not None:
        rows = rows[:max_rows]
    rng = random.Random(seed)
    stats = {"rows_total": len(rows), "cache_hits": 0, "live_parses": 0, "missing_q": 0, "oracle_below_thr": 0}
    live_cache: Dict[str, Optional[Tree]] = {}
    is_train = (split == "train")

    def _get_tree(sent: str) -> Optional[Tree]:
        tr = tree_cache.get(sent)
        if tr is not None:
            stats["cache_hits"] += 1
            return tr
        if sent in live_cache:
            return live_cache[sent]
        if encoder is None:
            return None
        stats["live_parses"] += 1
        b = encoder.propose_readings(sent, k_trees=2, grammar_filter=True)
        rs = b.packed or b.readings
        tr = rs[0].tree if rs else None
        live_cache[sent] = tr
        return tr

    pos_items: List[dict] = []
    story_sent_pool: List[Tuple[str, List[Tuple[str, Tree]]]] = []
    seen_story_content: Dict[str, int] = {}

    for ri, row in enumerate(rows):
        if (ri + 1) % 1000 == 0:
            print(f"  [build {split}] {ri + 1}/{len(rows)} pos={len(pos_items)} vecs={len(vec_table._vecs)}")
        q_tree = _get_tree(row["question"])
        if q_tree is None:
            stats["missing_q"] += 1
            continue
        sent_trees: List[Tuple[str, Tree]] = []
        for si, s in enumerate(iter_sentences(row["content"])):
            tr = _get_tree(s)
            if tr is not None:
                sent_trees.append((f"s{si}", tr))
        if not sent_trees:
            continue

        story = row.get("story_name", "")
        ckey = row["content"]
        if ckey not in seen_story_content:
            seen_story_content[ckey] = len(story_sent_pool)
            story_sent_pool.append((story, sent_trees))

        sources, vids, q_vids = _build_sources_and_vids(sent_trees, q_tree, vec_table, usvs)
        ans_raw = row["answer"][0] if isinstance(row["answer"], list) else row["answer"]
        gold_toks = [t for t in normalize(ans_raw).split() if t]
        root_idx, child_idxs, oracle_sc = _find_best_subtree_in_sources(sources, gold_toks)
        if root_idx is None or oracle_sc < 0.15:
            stats["oracle_below_thr"] += 1
            if is_train:
                continue

        rec = {
            "story_name": story,
            "question": row["question"],
            "answer": ans_raw,
            "ex_or_im": row.get("ex_or_im", ""),
            "sources": sources,
            "vids": vids,
            "q_vids": q_vids,
            "targets": [root_idx] if root_idx is not None else [len(sources)],
            "children": child_idxs,
            "oracle_sc": round(oracle_sc, 4),
            "is_neg": False,
        }
        if keep_trees:
            rec["sent_trees"] = sent_trees
            rec["q_tree"] = q_tree
        pos_items.append(rec)

    # Wrong-passage negatives (story-mismatched content)
    n_neg = int(round(len(pos_items) * neg_ratio))
    neg_items: List[dict] = []
    if len(pos_items) >= 2 and len(story_sent_pool) >= 2 and n_neg > 0:
        for _ in range(n_neg * 3):
            if len(neg_items) >= n_neg:
                break
            a = rng.choice(pos_items)
            q_tr = a.get("q_tree") or _get_tree(a["question"])
            if q_tr is None:
                continue
            b_story, b_sents = rng.choice(story_sent_pool)
            if a["story_name"] == b_story and len({s for s, _ in story_sent_pool}) > 1:
                continue
            sources, vids, q_vids = _build_sources_and_vids(b_sents, q_tr, vec_table, usvs)
            neg_items.append({
                "story_name": b_story,
                "question": a["question"],
                "answer": "",
                "sources": sources,
                "vids": vids,
                "q_vids": q_vids,
                "targets": [len(sources)],
                "children": [],
                "oracle_sc": 0.0,
                "is_neg": True,
            })

    return pos_items, neg_items, stats


@torch.no_grad()
def evaluate(
    model: UnifiedThoughtLoop,
    pos_items: List[dict],
    neg_items: List[dict],
    vec_table: CompactVecTable,
    decoder: Optional[NaomiDecoder],
    usvs,
    device: torch.device,
    *,
    max_cf: int = 80,
) -> dict:
    model.eval()
    rls_all, f1s_all, rls_ans, rls_ex, rls_im = [], [], [], [], []
    answered = 0
    ep_hits, ep_total = 0, 0
    steps_used: List[float] = []
    samples: List[dict] = []

    for it in pos_items:
        vecs = vec_table.gather(it["vids"], device)
        q_vecs = vec_table.gather(it["q_vids"], device)
        choice, _kids, ws, trace = model.predict(it["sources"], vecs, q_vecs, child_thr=0.55)
        n_src = len(it["sources"])
        hw = trace.get("halt_weights", [])
        st = sum((i + 1) * float(w) for i, w in enumerate(hw)) if hw else 0.0
        steps_used.append(st)
        abstained = (choice == n_src) or (ws.answer_tree() is None)
        decoded = "" if abstained else _decode_ws(ws, decoder)
        rl, f1 = _text_metrics(decoded, it["answer"])
        rls_all.append(rl)
        f1s_all.append(f1)
        if it.get("ex_or_im") == "explicit":
            rls_ex.append(rl)
        elif it.get("ex_or_im") == "implicit":
            rls_im.append(rl)
        if not abstained and decoded:
            answered += 1
            rls_ans.append(rl)
        if it["targets"] and it["targets"][0] < n_src:
            ep_total += 1
            if choice in it["targets"]:
                ep_hits += 1
        if len(samples) < 12:
            samples.append({
                "story": it["story_name"],
                "ex_or_im": it["ex_or_im"],
                "q": it["question"],
                "gold": it["answer"],
                "pred": decoded if not abstained else "<ABSTAIN>",
                "rouge_l": round(rl, 4),
                "steps": round(st, 2),
            })

    neg_abstain = 0
    for it in neg_items:
        vecs = vec_table.gather(it["vids"], device)
        q_vecs = vec_table.gather(it["q_vids"], device)
        choice, _kids, ws, _tr = model.predict(it["sources"], vecs, q_vecs, child_thr=0.55)
        if choice == len(it["sources"]) or ws.answer_tree() is None:
            neg_abstain += 1

    # Empty-memory abstention
    empty_abstain = 0
    empty_n = min(15, len(pos_items))
    for it in pos_items[:empty_n]:
        q_tree = it.get("q_tree")
        if q_tree is None:
            continue
        s_e, v_e, q_e = encode_context([], q_tree, usvs)
        c_e, _k_e, ws_e, _tr_e = model.predict(s_e, v_e.to(device), q_e.to(device), child_thr=0.55)
        if c_e == len(s_e) or ws_e.answer_tree() is None:
            empty_abstain += 1

    # Counterfactual answer-sentence removal
    cf_tested, cf_abstained = 0, 0
    cf_b, cf_a = [], []
    if max_cf > 0:
        for it in pos_items:
            if cf_tested >= max_cf:
                break
            if "sent_trees" not in it or "q_tree" not in it:
                continue
            n_src = len(it["sources"])
            if not it["targets"] or it["targets"][0] >= n_src:
                continue
            prov = it["sources"][it["targets"][0]].provenance
            if len(it["sent_trees"]) <= 1 or not any(p == prov for p, _ in it["sent_trees"]):
                continue
            vecs0 = vec_table.gather(it["vids"], device)
            q_vecs0 = vec_table.gather(it["q_vids"], device)
            c0, _k0, ws0, _ = model.predict(it["sources"], vecs0, q_vecs0, child_thr=0.55)
            d0 = "" if (c0 == n_src or ws0.answer_tree() is None) else _decode_ws(ws0, decoder)
            rl0, _ = _text_metrics(d0, it["answer"])

            kept = [(p, tr) for p, tr in it["sent_trees"] if p != prov]
            s_cf, v_cf, q_cf = encode_context(kept, it["q_tree"], usvs)
            c1, _k1, ws1, _ = model.predict(s_cf, v_cf.to(device), q_cf.to(device), child_thr=0.55)
            d1 = "" if (c1 == len(s_cf) or ws1.answer_tree() is None) else _decode_ws(ws1, decoder)
            rl1, _ = _text_metrics(d1, it["answer"])
            cf_tested += 1
            if c1 == len(s_cf) or ws1.answer_tree() is None:
                cf_abstained += 1
            cf_b.append(rl0)
            cf_a.append(rl1)

    rl_mean = float(np.mean(rls_all)) if rls_all else 0.0
    neg_acc = neg_abstain / max(1, len(neg_items))
    return {
        "n_pos": len(pos_items),
        "coverage": round(answered / max(1, len(pos_items)), 4),
        "ep_acc": round(ep_hits / max(1, ep_total), 4),
        "rouge_l_all": round(rl_mean, 4),
        "rouge_l_answered": round(float(np.mean(rls_ans)) if rls_ans else 0.0, 4),
        "f1_all": round(float(np.mean(f1s_all)) if f1s_all else 0.0, 4),
        "rouge_l_explicit": round(float(np.mean(rls_ex)) if rls_ex else 0.0, 4),
        "rouge_l_implicit": round(float(np.mean(rls_im)) if rls_im else 0.0, 4),
        "neg_abstain_acc": round(neg_acc, 4),
        "n_neg": len(neg_items),
        "empty_mem_abstain_acc": round(empty_abstain / max(1, empty_n), 4),
        "cf_tested": cf_tested,
        "cf_abstain_rate": round(cf_abstained / max(1, cf_tested), 4),
        "cf_rouge_before": round(float(np.mean(cf_b)) if cf_b else 0.0, 4),
        "cf_rouge_after": round(float(np.mean(cf_a)) if cf_a else 0.0, 4),
        "mean_steps": round(float(np.mean(steps_used)) if steps_used else 0.0, 2),
        "select_score": round(rl_mean * (0.5 + 0.5 * neg_acc), 4),
        "samples": samples,
    }


def _collect_rels(items: Sequence[dict]) -> List[str]:
    rels = {REL_ROOT, *BRIDGE_RELS}
    for it in items:
        for s in it["sources"]:
            if s.node.rel:
                rels.add(s.node.rel)
            for _, rel in s.links:
                rels.add(rel)
    return sorted(rels)


def _save_ckpt(
    path: Path,
    model: UnifiedThoughtLoop,
    opt: Optional[torch.optim.Optimizer],
    sched: Optional[Any],
    epoch: int,
    best_score: float,
    valid_metrics: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "config": model.config,
        "model_state": model.state_dict(),
        "opt_state": opt.state_dict() if opt is not None else None,
        "sched_state": sched.state_dict() if sched is not None else None,
        "epoch": epoch,
        "best_score": best_score,
        "valid_metrics": valid_metrics,
    }, tmp)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "runs" / "unified_ftqa")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "unified_ftqa" / "unified_best.pt")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-valid", type=int, default=None)
    ap.add_argument("--neg-ratio", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-split", choices=["valid", "test"], default="valid")
    ap.add_argument("--vectors", choices=["real", "random"], default="real",
                    help="random = USVS control; use a separate --out. Links between sentences still come from real USVS")
    ap.add_argument("--with-decoder", action="store_true", default=True)
    ap.add_argument("--no-decoder", dest="with_decoder", action="store_false")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if device.type == "cpu":
        torch.set_num_threads(2)
    print(f"[device] using {device}")
    try:
        import re as _re
        import nltk.redos as _redos  # type: ignore
        _redos.match = lambda pattern, string, flags=0, timeout=None: _re.match(pattern, string, flags)
        _redos.search = lambda pattern, string, flags=0, timeout=None: _re.search(pattern, string, flags)
    except Exception:
        pass
    print("[init] loading USVS...")
    usvs = _sense_space()
    unk_ax = usvs._axis_index.get("UNKNOWN") if hasattr(usvs, "_axis_index") else None
    decoder = NaomiDecoder.load(usvs=usvs) if args.with_decoder else None

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_tag = f"t{args.max_train or 'all'}_v{args.max_valid or 'all'}"
    graph_cache_p = args.cache_dir / f"unified_ftqa_graphs_{cache_tag}.pkl"

    if graph_cache_p.exists():
        t0 = time.time()
        blob = pickle.loads(graph_cache_p.read_bytes())
        vec_table = CompactVecTable.from_compact(blob["vec_table"])
        train_pos, train_neg = blob["train_pos"], blob["train_neg"]
        valid_pos, valid_neg = blob["valid_pos"], blob["valid_neg"]
        rels = blob["rels"]
        print(
            f"[cache] loaded {graph_cache_p.name} train={len(train_pos)}+{len(train_neg)} "
            f"valid={len(valid_pos)}+{len(valid_neg)} unique_vecs={len(vec_table._vecs)} in {time.time() - t0:.1f}s"
        )
    else:
        t0 = time.time()
        tree_cache = pickle.loads(FTQA_TREE_CACHE.read_bytes()) if FTQA_TREE_CACHE.exists() else {}
        enc = NaomiEncoder.load(str(ENCODER_CKPT), usvs=usvs, grammar_weight=0.25) if ENCODER_CKPT.exists() else None
        vec_table = CompactVecTable(len(usvs.axes))
        train_pos, train_neg, t_stats = _build_split_examples(
            "train", tree_cache, enc, vec_table, usvs,
            max_rows=args.max_train, neg_ratio=args.neg_ratio, keep_trees=False, seed=args.seed,
        )
        valid_pos, valid_neg, v_stats = _build_split_examples(
            "valid", tree_cache, enc, vec_table, usvs,
            max_rows=args.max_valid, neg_ratio=0.35, keep_trees=True, seed=args.seed + 1,
        )
        rels = _collect_rels(train_pos + train_neg + valid_pos)
        tmp = graph_cache_p.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps({
            "vec_table": vec_table.state_dict_compact(),
            "train_pos": train_pos,
            "train_neg": train_neg,
            "valid_pos": valid_pos,
            "valid_neg": valid_neg,
            "rels": rels,
            "train_stats": t_stats,
            "valid_stats": v_stats,
        }, protocol=pickle.HIGHEST_PROTOCOL))
        tmp.replace(graph_cache_p)
        print(
            f"[cache] built {graph_cache_p.name} train={len(train_pos)}+{len(train_neg)} "
            f"valid={len(valid_pos)}+{len(valid_neg)} unique_vecs={len(vec_table._vecs)} in {time.time() - t0:.1f}s "
            f"| t_stats={t_stats} | v_stats={v_stats}"
        )

    if args.vectors == "random":
        if args.eval_only and args.eval_split == "test":
            ap.error("--vectors random supports the valid split only")
        vec_table.randomize(args.seed)
        print("[control] concept vectors replaced by random points")
    vec_table.pin(device)

    if args.eval_only:
        ckpt_p = args.resume or args.out
        blob = torch.load(ckpt_p, map_location=device)
        model = UnifiedThoughtLoop(**blob["config"]).to(device)
        model.load_state_dict(blob["model_state"])
        if args.eval_split == "test":
            tree_cache = pickle.loads(FTQA_TREE_CACHE.read_bytes()) if FTQA_TREE_CACHE.exists() else {}
            enc = NaomiEncoder.load(str(ENCODER_CKPT), usvs=usvs, grammar_weight=0.25) if ENCODER_CKPT.exists() else None
            eval_pos, eval_neg, _ = _build_split_examples(
                "test", tree_cache, enc, vec_table, usvs,
                max_rows=None, neg_ratio=0.25, keep_trees=True, seed=args.seed + 9,
            )
            vec_table.pin(device)
        else:
            eval_pos, eval_neg = valid_pos, valid_neg
        # The counterfactual check re-encodes with real vectors, so it does not apply to the control.
        metrics = evaluate(model, eval_pos, eval_neg, vec_table, decoder, usvs, device, max_cf=0 if args.vectors == "random" else 80)
        out_json = args.out.with_name(f"eval_{args.eval_split}.json")
        out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[eval {args.eval_split}] { {k: v for k, v in metrics.items() if k != 'samples'} }")
        return

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    unk_ax = usvs._axis_index.get("UNKNOWN") if hasattr(usvs, "_axis_index") else None

    start_epoch = 1
    best_score = -1.0
    if args.resume is not None and args.resume.exists():
        blob = torch.load(args.resume, map_location=device)
        model = UnifiedThoughtLoop(**blob["config"]).to(device)
        model.load_state_dict(blob["model_state"])
        start_epoch = int(blob.get("epoch", 0)) + 1
        best_score = float(blob.get("best_score", -1.0))
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.1)
        if blob.get("opt_state") is not None:
            opt.load_state_dict(blob["opt_state"])
        if blob.get("sched_state") is not None:
            sched.load_state_dict(blob["sched_state"])
        print(f"[resume] {args.resume} from epoch={start_epoch}/{args.epochs} best_score={best_score:.4f}")
    else:
        model = UnifiedThoughtLoop(
            d_axes=len(usvs.axes),
            relations=rels,
            width=args.width,
            max_steps=args.steps,
            unk_ax=unk_ax,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.1)

    if start_epoch > args.epochs:
        return

    train_all = train_pos + train_neg
    args.out.parent.mkdir(parents=True, exist_ok=True)
    last_ckpt = args.out.with_name(args.out.stem.replace("_best", "") + "_last.pt")
    progress_p = args.out.with_name("train_progress.jsonl")
    log_p = args.out.with_name("train.log")

    def _log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_p, "a", encoding="utf-8") as lfh:
            lfh.write(msg + "\n")

    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    if use_amp:
        _log(f"[amp] enabled dtype={amp_dtype}")

    for ep in range(start_epoch, args.epochs + 1):
        t_ep = time.time()
        model.train()
        order = list(range(len(train_all)))
        rng.shuffle(order)
        ep_losses: List[float] = []
        bs = max(1, args.batch_size)
        n_batches = (len(order) + bs - 1) // bs

        for bi in range(n_batches):
            idxs = order[bi * bs:(bi + 1) * bs]
            batch = []
            for idx in idxs:
                it = train_all[idx]
                batch.append((
                    it["sources"],
                    vec_table.gather(it["vids"], device),
                    vec_table.gather(it["q_vids"], device),
                    it["targets"],
                    it["children"],
                ))
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                loss = model.loss_batch(batch)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            ep_losses.append(float(loss.item()))
            if bi in (0, 1, 4, 9) or (bi + 1) % 25 == 0 or (bi + 1) == n_batches:
                _log(
                    f"  [ep {ep}/{args.epochs} batch {bi + 1}/{n_batches}] "
                    f"loss={np.mean(ep_losses[-min(len(ep_losses), 25):]):.4f} ({time.time() - t_ep:.1f}s)"
                )

        sched.step()
        val_m = evaluate(model, valid_pos, valid_neg, vec_table, decoder, usvs, device, max_cf=0 if args.vectors == "random" else 40)
        compact = {k: v for k, v in val_m.items() if k != "samples"}
        ep_loss = round(float(np.mean(ep_losses)), 4)
        _log(f"[ep {ep}/{args.epochs}] loss={ep_loss:.4f} ({time.time() - t_ep:.1f}s) valid={compact}")
        with open(progress_p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"epoch": ep, "loss": ep_loss, "elapsed_s": round(time.time() - t_ep, 1), **compact}) + "\n")

        _save_ckpt(last_ckpt, model, opt, sched, ep, max(best_score, val_m["select_score"]), val_m)
        if val_m["select_score"] >= best_score:
            best_score = val_m["select_score"]
            _save_ckpt(args.out, model, opt, sched, ep, best_score, val_m)
            args.out.with_name("valid_best_eval.json").write_text(json.dumps(val_m, indent=2), encoding="utf-8")
            _log(f"  -> saved new best checkpoint {args.out} (select_score={best_score:.4f})")


if __name__ == "__main__":
    main()
