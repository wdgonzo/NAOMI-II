"""Benchmark trained Mind (Memory + MindLoopNet + NaomiDecoder) on FairytaleQA valid/test.

Usage:
  python scripts/eval_naomi_mind.py --split test --with-decoder
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import random
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.decoder import DEFAULT_ORDERER_CKPT, NaomiDecoder  # noqa: E402
from naomi.mind import DEFAULT_FACT_BANK, DEFAULT_MIND_CKPT, Mind, _subtree_tokens_in_order  # noqa: E402
from naomi.reader import Reader, normalize  # noqa: E402
from naomi.score import score_pair, tree_usvs_cosine  # noqa: E402
from naomi.types import Tree  # noqa: E402
from nsm_ct.corpus_text import iter_sentences  # noqa: E402

DATA_DIR = ROOT / "data" / "fairytaleqa_full"
TREE_CACHE_PKL = ROOT / "runs" / "naomi_mind" / "fairytaleqa_trees.pkl"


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


def rouge_l_and_f1(pred: str, gold: str) -> Tuple[float, float]:
    ptoks = [t for t in normalize(pred).split() if t]
    gtoks = [t for t in normalize(gold).split() if t]
    if not ptoks or not gtoks:
        return 0.0, 0.0
    lcs = _lcs_len(ptoks, gtoks)
    r_rl = lcs / len(gtoks)
    p_rl = lcs / len(ptoks)
    rl = (2 * p_rl * r_rl / (p_rl + r_rl)) if (p_rl + r_rl) > 0 else 0.0

    g_cnt: Dict[str, int] = {}
    for t in gtoks:
        g_cnt[t] = g_cnt.get(t, 0) + 1
    common = 0
    for t in ptoks:
        if g_cnt.get(t, 0) > 0:
            common += 1
            g_cnt[t] -= 1
    p_f1 = common / len(ptoks)
    r_f1 = common / len(gtoks)
    f1 = (2 * p_f1 * r_f1 / (p_f1 + r_f1)) if (p_f1 + r_f1) > 0 else 0.0
    return rl, f1


class CachedReader(Reader):
    """Fast Reader backed by ``fairytaleqa_trees.pkl`` with live fallback on cache miss."""

    def __init__(self, tree_cache: Dict[str, Optional[Tree]], **kwargs):
        super().__init__(**kwargs)
        self._pkl_cache = tree_cache

    def read(self, sentence: str, sentence_index=None):
        if sentence in self._pkl_cache:
            from naomi.types import ReadResult, SOURCE_ENCODER, SOURCE_NONE
            t = self._pkl_cache[sentence]
            return ReadResult(sentence=sentence, tree=t, source=SOURCE_ENCODER if t is not None else SOURCE_NONE)
        return super().read(sentence, sentence_index)


def _git_provenance() -> dict:
    repo = ROOT.parent
    def _git(*cmd: str) -> Optional[str]:
        try:
            r = subprocess.run(["git", "-C", str(repo), *cmd], capture_output=True, text=True, timeout=5)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None
    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "--short", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid", choices=("valid", "test"))
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--with-decoder", action="store_true")
    ap.add_argument("--with-usvs-score", action="store_true")
    ap.add_argument("--ckpt", default=str(DEFAULT_MIND_CKPT))
    ap.add_argument("--fact-bank", default=str(DEFAULT_FACT_BANK))
    ap.add_argument("--abstain-thr", type=float, default=0.5)
    ap.add_argument("--live-reader", action="store_true")
    ap.add_argument("--neg-check", type=int, default=100)
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=None, help="Force network steps per forward pass; default adaptive")
    ap.add_argument("--no-bridges", action="store_true", help="Remove REF/CONCEPT/COREF edges; preserve temporal adjacency")
    ap.add_argument("--sample-seed", type=int, default=123)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.steps is not None and args.steps < 1:
        ap.error("--steps must be positive")
    import torch
    torch.set_num_threads(args.threads)

    from nsm_ct.ground.usvs import load_usvs
    usvs = load_usvs(str(ROOT / "data" / "usvs"))
    if args.live_reader or not TREE_CACHE_PKL.exists():
        reader = Reader(use_parser=False, use_encoder=True, cache_path=None)
    else:
        tree_cache = pickle.loads(TREE_CACHE_PKL.read_bytes())
        reader = CachedReader(tree_cache, use_parser=False, use_encoder=True, cache_path=None)

    dec = NaomiDecoder.load(str(DEFAULT_ORDERER_CKPT), usvs=usvs) if args.with_decoder else None
    mind = Mind(
        reader=reader,
        decoder=dec,
        ckpt_path=args.ckpt,
        fact_bank_path=args.fact_bank if (args.fact_bank and args.fact_bank.lower() != "none") else None,
        abstain_threshold=args.abstain_thr,
    )

    # Evaluation-only interventions apply to every forward, including fact retrieval reruns.
    original_forward = mind.net.forward
    calls = []
    def controlled_forward(graph, *a, **kw):
        if args.no_bridges:
            graph = copy.copy(graph)
            keep = ~np.isin(graph.edge_type, [2, 3, 4])
            graph.edge_src = graph.edge_src[keep]
            graph.edge_dst = graph.edge_dst[keep]
            graph.edge_type = graph.edge_type[keep]
        if args.steps is not None:
            kw["steps"] = args.steps
        out = original_forward(graph, *a, **kw)
        calls.append(int(out.steps_run))
        return out
    mind.net.forward = controlled_forward

    rows = [json.loads(l) for l in open(DATA_DIR / f"{args.split}.json", encoding="utf-8")]
    if args.max_rows is not None:
        rows = random.Random(args.sample_seed).sample(rows, min(args.max_rows, len(rows)))

    t0 = time.time()
    # Empty memory abstain sanity check
    mind.forget()
    empty_abs = not mind.ask(rows[0]["question"]).stated

    last_content = None
    cov = 0
    dec_rl_all, sub_rl_all, f1_all = [], [], []
    dec_rl_ans = []
    usvs_meaning_all, usvs_overall_all, usvs_crec_all, usvs_cf1_all, usvs_tcos_all, usvs_rt_all = [], [], [], [], [], []
    reenc_cache: Dict[str, Optional[Tree]] = {}
    by_exim: Dict[str, List[float]] = defaultdict(list)
    by_attr: Dict[str, List[float]] = defaultdict(list)

    def _get_tree(txt: str) -> Optional[Tree]:
        if txt not in reenc_cache:
            reenc_cache[txt] = reader.read(txt, 0).tree
        return reenc_cache[txt]

    for idx, row in enumerate(rows, 1):
        if row["content"] != last_content:
            mind.forget()
            mind.teach(iter_sentences(row["content"]))
            last_content = row["content"]
        ans = mind.ask(row["question"])
        if ans.stated and ans.text:
            cov += 1
            rl_dec, f1_dec = rouge_l_and_f1(ans.text, row["answer"])
            sub_str = _subtree_tokens_in_order(ans.support.root) if ans.support is not None else ans.text
            rl_sub, _ = rouge_l_and_f1(sub_str, row["answer"])
            dec_rl_ans.append(rl_dec)
            if args.with_usvs_score:
                gt = _get_tree(row["answer"])
                pt = _get_tree(ans.text)
                if gt is not None and pt is not None:
                    ps = score_pair(gt, pt, usvs, best_candidate=True)
                    usvs_meaning_all.append(ps.meaning / 100.0)
                    usvs_overall_all.append(ps.overall / 100.0)
                    cw = ps.content_words if ps.content_words is not None else ps.figures
                    usvs_crec_all.append(cw.node_recall / 100.0)
                    usvs_cf1_all.append(cw.node_f1 / 100.0)
                    usvs_tcos_all.append(tree_usvs_cosine(gt, pt, usvs, best_candidate=True))
                    if ans.support is not None:
                        usvs_rt_all.append(tree_usvs_cosine(ans.support, pt, usvs, best_candidate=True))
                else:
                    usvs_meaning_all.append(0.0)
                    usvs_overall_all.append(0.0)
                    usvs_crec_all.append(0.0)
                    usvs_cf1_all.append(0.0)
                    usvs_tcos_all.append(0.0)
        else:
            rl_dec, f1_dec, rl_sub = 0.0, 0.0, 0.0
            if args.with_usvs_score:
                usvs_meaning_all.append(0.0)
                usvs_overall_all.append(0.0)
                usvs_crec_all.append(0.0)
                usvs_cf1_all.append(0.0)
                usvs_tcos_all.append(0.0)
        dec_rl_all.append(rl_dec)
        sub_rl_all.append(rl_sub)
        f1_all.append(f1_dec)
        by_exim[row.get("ex_or_im", "unknown")].append(rl_dec)
        by_attr[row.get("attribute", "unknown")].append(rl_dec)
        if idx % 200 == 0 or idx == len(rows):
            print(f"[{args.split}] {idx}/{len(rows)} cov={cov/idx:.3f} rl={np.mean(dec_rl_all):.4f} ({time.time()-t0:.1f}s)")

    # Wrong-passage negative abstention check
    rng = random.Random(123)
    positive_calls = list(calls)
    contents = sorted({r["content"] for r in rows})
    neg_ok = 0
    neg_n = min(args.neg_check, len(rows)) if len(contents) > 1 else 0
    for r in rng.sample(rows, neg_n):
        wrong_c = rng.choice(contents)
        while wrong_c == r["content"] and len(contents) > 1:
            wrong_c = rng.choice(contents)
        mind.forget()
        mind.teach(iter_sentences(wrong_c))
        if not mind.ask(r["question"]).stated:
            neg_ok += 1

    summary = {
        "provenance": {
            **_git_provenance(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "ckpt_sha256": hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest(),
            "eval_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "steps": args.steps,
            "no_bridges": args.no_bridges,
            "sample_seed": args.sample_seed,
            "threads": args.threads,
            "tree_cache_sha256": hashlib.sha256(TREE_CACHE_PKL.read_bytes()).hexdigest() if not args.live_reader and TREE_CACHE_PKL.exists() else None,
            "ckpt_path": str(Path(args.ckpt).resolve()),
            "orderer_ckpt": str(DEFAULT_ORDERER_CKPT.resolve()) if args.with_decoder else None,
            "fact_bank_path": str(Path(args.fact_bank).resolve()) if (args.fact_bank and args.fact_bank.lower() != "none" and Path(args.fact_bank).exists()) else None,
            "abstain_thr": args.abstain_thr,
            "max_rows": args.max_rows,
            "live_reader": bool(args.live_reader),
            "neg_check": args.neg_check,
        },
        "positive_forward_calls": len(positive_calls),
        "mean_steps_per_forward": float(np.mean(positive_calls)) if positive_calls else 0.0,
        "negative_n": neg_n,
        "split": args.split,
        "n": len(rows),
        "with_decoder": bool(args.with_decoder),
        "with_usvs_score": bool(args.with_usvs_score),
        "coverage": round(cov / max(1, len(rows)), 4),
        "rouge_l_all_usvs_decoded": round(float(np.mean(dec_rl_all)), 4),
        "rouge_l_all_subtree": round(float(np.mean(sub_rl_all)), 4),
        "rouge_l_answered": round(float(np.mean(dec_rl_ans)) if dec_rl_ans else 0.0, 4),
        "token_f1_all": round(float(np.mean(f1_all)), 4),
        "by_ex_or_im": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_exim.items())},
        "by_attribute": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_attr.items())},
        "wrong_passage_abstain_rate": round(neg_ok / max(1, neg_n), 4),
        "empty_memory_abstain": empty_abs,
        "seconds": round(time.time() - t0, 1),
    }
    if args.with_usvs_score and usvs_meaning_all:
        rl_arr = np.array(dec_rl_all, dtype=np.float64)
        um_arr = np.array(usvs_meaning_all, dtype=np.float64)
        uo_arr = np.array(usvs_overall_all, dtype=np.float64)
        tc_arr = np.array(usvs_tcos_all, dtype=np.float64)
        corr_m = float(np.corrcoef(rl_arr, um_arr)[0, 1]) if rl_arr.std() > 1e-9 and um_arr.std() > 1e-9 else 0.0
        corr_o = float(np.corrcoef(rl_arr, uo_arr)[0, 1]) if rl_arr.std() > 1e-9 and uo_arr.std() > 1e-9 else 0.0
        corr_t = float(np.corrcoef(rl_arr, tc_arr)[0, 1]) if rl_arr.std() > 1e-9 and tc_arr.std() > 1e-9 else 0.0
        summary["usvs_score"] = {
            "tree_cosine_all": round(float(np.mean(usvs_tcos_all)), 4),
            "content_f1_all": round(float(np.mean(usvs_cf1_all)), 4),
            "content_recall_all": round(float(np.mean(usvs_crec_all)), 4),
            "meaning_all": round(float(np.mean(usvs_meaning_all)), 4),
            "overall_all": round(float(np.mean(usvs_overall_all)), 4),
            "roundtrip_tree_cosine": round(float(np.mean(usvs_rt_all)) if usvs_rt_all else 0.0, 4),
            "corr_with_rouge_l_tree_cos": round(corr_t, 4),
            "corr_with_rouge_l_meaning": round(corr_m, 4),
            "corr_with_rouge_l_overall": round(corr_o, 4),
        }
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
