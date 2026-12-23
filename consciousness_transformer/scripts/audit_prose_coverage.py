"""Broader natural-prose & question coverage audit on FairytaleQA valid.json (150 passage + 50 question sentences)."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.encoder import NaomiEncoder  # noqa: E402
from nsm_ct.corpus_text import iter_sentences as split_sentences  # noqa: E402
from naomi.reader import KIND_NAME, Reader, _sense_space, normalize  # noqa: E402
from naomi.tree import walk  # noqa: E402


def _has_cross_pos_hybrid(tree) -> List[str]:
    reasons = []
    for node, _d, parent in walk(tree.root):
        if node.token_index is None:
            continue
        if node.pos == "PRON" and node.rel == "DESCRIPTION":
            reasons.append(f"{node.token}:PRON_DESCRIPTION")
        if node.pos == "DET" and node.rel in ("INDIRECT_OBJECT", "OBJECT", "SUBJECT") and "PROMOTABLE_BARE" not in (node.subtypes or ()):
            reasons.append(f"{node.token}:DET_{node.rel}")
        if node.sense and "." in node.sense and not node.sense.startswith("fn."):
            wn_pos = node.sense.split(".")[-2]
            if node.pos == "NOUN" and wn_pos == "v":
                reasons.append(f"{node.token}:NOUN_has_VERB({node.sense})")
            elif node.pos == "VERB" and wn_pos == "n":
                reasons.append(f"{node.token}:VERB_has_NOUN({node.sense})")
    return reasons


def _sample_valid(n_prose: int, n_questions: int, seed: int) -> Dict[str, List[dict]]:
    text_raw = (ROOT / "data/fairytaleqa_full/valid.json").read_text(encoding="utf-8")
    raw = json.loads(text_raw) if text_raw.lstrip().startswith("[") else [json.loads(line) for line in text_raw.splitlines() if line.strip()]
    seen_prose = set()
    prose_pool = []
    seen_q = set()
    q_pool = []
    for row in raw:
        story = row.get("story_name", "")
        for s in split_sentences(row.get("content", "")):
            s_norm = " ".join(s.split())
            if 4 <= len(s_norm.split()) <= 35 and s_norm not in seen_prose:
                seen_prose.add(s_norm)
                prose_pool.append({"story": story, "text": s_norm})
        q = " ".join((row.get("question") or "").split())
        if len(q.split()) >= 3 and q not in seen_q:
            seen_q.add(q)
            q_pool.append({"story": story, "text": q})

    rng = random.Random(seed)
    rng.shuffle(prose_pool)
    rng.shuffle(q_pool)
    return {"prose": prose_pool[:n_prose], "questions": q_pool[:n_questions]}


def audit_subset(enc: NaomiEncoder, parser_reader: Reader, usvs, items: List[dict], label: str) -> dict:
    gv = enc._get_grammar_validator()
    stats = Counter()
    viol_patterns = Counter()
    missing_usvs_words = Counter()
    non_clause_examples = []
    viol_examples = []
    oov_examples = []
    saturated_examples = []
    parser_fail_examples = []

    for idx, item in enumerate(items):
        text = item["text"]
        stats["total"] += 1

        # 1. Deterministic parser check
        rr = parser_reader.read_parser(text)
        parser_ok = rr is not None and rr.tree is not None and not rr.tree.diagnostics
        if parser_ok:
            stats["parser_clean"] += 1
        elif len(parser_fail_examples) < 10:
            diag = rr.tree.diagnostics if (rr and rr.tree) else ["none"]
            parser_fail_examples.append({"text": text, "diag": [str(d) for d in diag[:2]]})

        # 2. Learned multi-reading encoder check
        norm = normalize(text)
        words = enc._reader._get_parser()._tag(norm) if enc._reader else parser_reader._get_parser()._tag(norm)
        _toks, _subs, variants = enc._pos_variants(text, max_pos_variants=24)
        if len(variants) == 24:
            stats["hit_pos_cap_24"] += 1

        bundle = enc.propose_readings(text, k_trees=4, grammar_filter=True)
        trees = [r.tree for r in bundle.readings]
        if len(trees) == 24:
            stats["hit_reading_cap_24"] += 1
            if len(saturated_examples) < 8:
                saturated_examples.append({"text": text, "variants": len(variants), "readings": len(trees)})

        if not trees:
            stats["empty_readings"] += 1
            continue
        stats["encoder_emitted"] += 1

        # Distinct structural signatures
        structs = set()
        zero_viol_trees = 0
        clause_root_trees = 0
        zero_hybrid_trees = 0
        all_tree_viols = []

        # Inspect top/first reading violations via infos matching its POS tags
        for t in trees:
            arcs = tuple(sorted((n.token_index, p.token_index if p else None, n.rel, n.pos)
                                for n, _, p in walk(t.root) if n.token_index is not None))
            structs.add(arcs)
            if t.root.pos in ("VERB", "AUX"):
                clause_root_trees += 1
            if not _has_cross_pos_hybrid(t):
                zero_hybrid_trees += 1
            # Reconstruct violations directly on emitted tree
            by_idx = {n.token_index: n for n, _, _ in walk(t.root) if n.token_index is not None}
            par_of = {n.token_index: p.token_index for n, _, p in walk(t.root)
                      if n.token_index is not None and p is not None and p.token_index is not None}
            viols = []
            for ci, cn in by_idx.items():
                if ci not in par_of:
                    continue
                hi = par_of[ci]
                hn = by_idx[hi]
                side = "before" if ci < hi else "after"
                if not gv.allows(hn.pos, hn.subtypes, cn.pos, cn.subtypes, side, cn.rel,
                                 head_orig=hn.originally, dep_orig=cn.originally):
                    viols.append((hn.pos, cn.pos, side, cn.rel, cn.token))
            if not viols:
                zero_viol_trees += 1
            else:
                all_tree_viols.append(viols)

        if zero_viol_trees > 0:
            stats["grammar_clean_reading_present"] += 1
        else:
            stats["all_readings_have_grammar_viol"] += 1
            if all_tree_viols:
                for hp, dp, side, rel, tok in all_tree_viols[0]:
                    viol_patterns[(hp, dp, side, rel)] += 1
                if len(viol_examples) < 12:
                    viol_examples.append({"text": text, "viols": all_tree_viols[0]})

        if clause_root_trees > 0:
            stats["clause_root_present"] += 1
        else:
            stats["non_clause_root_only"] += 1
            if len(non_clause_examples) < 12:
                non_clause_examples.append({"text": text, "root": (trees[0].root.token, trees[0].root.pos)})

        if zero_hybrid_trees > 0:
            stats["zero_hybrid_present"] += 1

        # Content USVS coverage across ALL nodes of tree[0]
        t0 = trees[0]
        missing_here = []
        for n, _, _ in walk(t0.root):
            if n.token_index is None:
                continue
            if n.kind != KIND_NAME and n.pos in ("NOUN", "VERB", "ADJ", "ADV"):
                sids = [n.sense] if n.sense else list(n.senses)
                has_vec = any(
                    (v := usvs.sense_dense(s)) is not None and bool(v.any())
                    for s in sids
                )
                if not has_vec:
                    missing_here.append((n.token, n.pos, n.lemma, n.senses[:2]))
                    missing_usvs_words[(n.token, n.pos)] += 1
        if not missing_here:
            stats["all_content_usvs_top"] += 1
        else:
            stats["missing_content_usvs_top"] += 1
            if len(oov_examples) < 12:
                oov_examples.append({"text": text, "missing": missing_here})

        stats["total_emitted_trees"] += len(trees)
        stats["total_distinct_structs"] += len(structs)

    n = max(stats["total"], 1)
    return {
        "label": label,
        "counts": dict(stats),
        "rates": {
            "parser_clean": round(stats["parser_clean"] / n, 4),
            "encoder_emitted": round(stats["encoder_emitted"] / n, 4),
            "grammar_clean_reading_present": round(stats["grammar_clean_reading_present"] / n, 4),
            "clause_root_present": round(stats["clause_root_present"] / n, 4),
            "zero_hybrid_present": round(stats["zero_hybrid_present"] / n, 4),
            "all_content_usvs_top": round(stats["all_content_usvs_top"] / n, 4),
            "mean_trees": round(stats["total_emitted_trees"] / n, 2),
            "mean_structs": round(stats["total_distinct_structs"] / n, 2),
        },
        "top_grammar_violations": [
            {"edge": list(k), "count": c} for k, c in viol_patterns.most_common(15)
        ],
        "top_missing_usvs_words": [
            {"word_pos": list(k), "count": c} for k, c in missing_usvs_words.most_common(15)
        ],
        "examples": {
            "grammar_violations": viol_examples,
            "non_clause_root_only": non_clause_examples,
            "missing_content_usvs": oov_examples,
            "saturated_24_cap": saturated_examples,
            "parser_fail_samples": parser_fail_examples,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "runs/naomi_encoder/usvs3_scaled_best.pt"))
    ap.add_argument("--n-prose", type=int, default=150)
    ap.add_argument("--n-questions", type=int, default=50)
    ap.add_argument("--seed", type=int, default=98765)
    ap.add_argument("--out", type=Path, default=ROOT / "dev/reports/prose_coverage_audit_v1.json")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(2)
    usvs = _sense_space()
    enc = NaomiEncoder.load(args.ckpt, usvs=usvs, grammar_weight=0.25)
    pr = Reader(use_parser=True, use_encoder=False, cache_path=None)
    samples = _sample_valid(args.n_prose, args.n_questions, args.seed)

    report = {
        "ckpt": args.ckpt,
        "seed": args.seed,
        "prose": audit_subset(enc, pr, usvs, samples["prose"], "prose"),
        "questions": audit_subset(enc, pr, usvs, samples["questions"], "questions"),
        "seconds": round(time.time() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for k in ("prose", "questions"):
        print(f"=== {k} ===")
        print("counts:", report[k]["counts"])
        print("rates:", report[k]["rates"])
        print("top_grammar_violations:", report[k]["top_grammar_violations"][:8])
        print("top_missing_usvs_words:", report[k]["top_missing_usvs_words"][:8])


if __name__ == "__main__":
    main()
