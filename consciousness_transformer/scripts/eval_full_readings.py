"""Full-tree reading evaluator for NaomiEncoder (unranked USVS readings + FairytaleQA prose sample)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.encoder import NaomiEncoder  # noqa: E402
from naomi.reader import Reader, _sense_space, normalize  # noqa: E402
from naomi.tree import walk  # noqa: E402


def _sense_vec_tuple(usvs, sense_id: str):
    v = usvs.sense_dense(sense_id)
    if v is None:
        return None
    nz = np.flatnonzero(v)
    if len(nz) == 0:
        return None
    return tuple((int(i), round(float(v[i]), 6)) for i in nz)


def _node_vec_tuples(usvs, node):
    """All candidate USVS sparse vectors carried by ``node`` (single committed sense if set)."""
    sids = [node.sense] if node.sense else list(node.senses)
    out = []
    for sid in sids:
        vt = _sense_vec_tuple(usvs, sid)
        if vt is not None:
            out.append((sid, vt))
    return out


def _tree_arcs(tree):
    """Return {token_index: (parent_token_index_or_None, rel, node)}."""
    arcs = {}
    for node, _d, parent in walk(tree.root):
        if node.token_index is not None:
            p_idx = parent.token_index if parent is not None else None
            arcs[node.token_index] = (p_idx, node.rel, node)
    return arcs


def _check_reading_spec(usvs, reading_tree, spec):
    """Check if ``reading_tree`` satisfies a gold reading spec (structure, POS/referent, USVS sense)."""
    arcs = _tree_arcs(reading_tree)
    expected_arcs = spec["arcs"]
    if len(arcs) != len(expected_arcs):
        return False, "token_count_mismatch"
    for idx_str, exp in expected_arcs.items():
        idx = int(idx_str)
        if idx not in arcs:
            return False, f"missing_token_{idx}"
        p_idx, rel, node = arcs[idx]
        if p_idx != exp["parent"] or rel != exp["rel"] or node.pos != exp["pos"]:
            return False, f"arc_or_pos_mismatch_{idx}:got=({p_idx},{rel},{node.pos})!=exp=({exp['parent']},{exp['rel']},{exp['pos']})"
    for idx_str, sspec in spec.get("senses", {}).items():
        idx = int(idx_str)
        node = arcs[idx][2]
        if "allowed_pos" in sspec and node.pos != sspec["allowed_pos"]:
            return False, f"sense_pos_mismatch_{idx}:{node.pos}"
        if node.pos in sspec.get("forbidden_pos", []):
            return False, f"forbidden_pos_{idx}:{node.pos}"
        vecs = _node_vec_tuples(usvs, node)
        present_senses = {sid for sid, _vt in vecs}
        present_vecs = {vt for _sid, vt in vecs}
        for forbid in sspec.get("forbidden_senses", []):
            fv = _sense_vec_tuple(usvs, forbid)
            if forbid in present_senses or (fv is not None and fv in present_vecs):
                return False, f"forbidden_sense_leak_{idx}:{forbid}"
        req_vecs = [_sense_vec_tuple(usvs, req) for req in sspec.get("required_senses", [])]
        req_vecs = [rv for rv in req_vecs if rv is not None]
        if req_vecs and not any(rv in present_vecs for rv in req_vecs):
            return False, f"missing_required_usvs_{idx}:{sspec.get('required_senses')}"
    return True, "ok"


def _has_cross_pos_hybrid(usvs, tree):
    """Detect blatant structural/USVS hybrids (e.g. PRON DESCRIPTION, or VERB node holding only NOUN senses)."""
    arcs = _tree_arcs(tree)
    reasons = []
    for idx, (p_idx, rel, node) in arcs.items():
        if node.pos == "PRON" and rel == "DESCRIPTION":
            reasons.append(f"tok{idx}:PRON_as_DESCRIPTION")
        if node.pos == "DET" and rel in ("INDIRECT_OBJECT", "OBJECT", "SUBJECT") and "PROMOTABLE_BARE" not in (node.subtypes or ()):
            reasons.append(f"tok{idx}:DET_as_{rel}")
        # Check committed sense POS vs node POS for open-class NOUN/VERB
        if node.sense and "." in node.sense and not node.sense.startswith("fn."):
            wn_pos = node.sense.split(".")[-2]
            if node.pos == "NOUN" and wn_pos == "v":
                reasons.append(f"tok{idx}:NOUN_node_has_VERB_sense({node.sense})")
            elif node.pos == "VERB" and wn_pos == "n":
                reasons.append(f"tok{idx}:VERB_node_has_NOUN_sense({node.sense})")
        # When node is uncommitted (baseline propose()), flag if top sense mismatches node POS
        elif not node.sense and node.senses and not node.senses[0].startswith("fn.") and "." in node.senses[0]:
            wn_pos = node.senses[0].split(".")[-2]
            if node.pos == "NOUN" and wn_pos == "v":
                reasons.append(f"tok{idx}:NOUN_node_top_sense_is_VERB({node.senses[0]})")
            elif node.pos == "VERB" and wn_pos == "n":
                reasons.append(f"tok{idx}:VERB_node_top_sense_is_NOUN({node.senses[0]})")
    return reasons


def _eval_benchmark(enc: NaomiEncoder, usvs, cases, mode: str, grammar_check: bool):
    rows = []
    exact_sets = 0
    total_missing = 0
    total_extra = 0
    total_hybrids = 0
    total_gold = 0
    matched_gold = 0

    for case in cases:
        text = case["text"]
        if mode == "baseline":
            props = enc.propose(text, k=8)
            trees = [p.tree for p in props]
            leaks = {"token_leak": False, "score_leak": False}
        else:
            bundle = enc.propose_readings(text, k_trees=4, grammar_filter=grammar_check)
            trees = [r.tree for r in bundle.readings]
            # Verify loop-facing USVS readings carry zero token strings and zero confidence scores
            usvs_views = [r.to_usvs_graph(usvs) for r in bundle.readings]
            leaks = {
                "token_leak": any(hasattr(n, "token") or hasattr(n, "lemma") for g in usvs_views for n in g.nodes),
                "score_leak": any(hasattr(g, "score") or hasattr(g, "prob") for g in usvs_views),
            }

        gold_specs = case["readings"]
        total_gold += len(gold_specs)
        gold_hits = []
        matched_tree_indices = set()
        for gspec in gold_specs:
            hit_idx = None
            reasons = []
            for ti, tree in enumerate(trees):
                ok, reason = _check_reading_spec(usvs, tree, gspec)
                if ok:
                    hit_idx = ti
                    break
                reasons.append(reason)
            if hit_idx is not None:
                matched_tree_indices.add(hit_idx)
                gold_hits.append(gspec["name"])
            else:
                gold_hits.append(None)

        hybrids = []
        for ti, tree in enumerate(trees):
            hyb = _has_cross_pos_hybrid(usvs, tree)
            if hyb:
                hybrids.append({"tree_idx": ti, "reasons": hyb})

        missing = [gspec["name"] for gspec, hit in zip(gold_specs, gold_hits) if hit is None]
        # Extra structural readings (trees that did not match any gold spec)
        extra_count = len(trees) - len(matched_tree_indices)
        # For exact-set accuracy: all gold readings found, zero invalid hybrids,
        # and no extra structural trees (beyond multi-sense variants of a matched structural reading)
        # Re-check unmatched trees to see if they only differ by non-forbidden WordNet synset alternatives
        unmatched_structural = 0
        for ti, tree in enumerate(trees):
            if ti in matched_tree_indices:
                continue
            # Check if structure+POS matches at least one gold spec (i.e. valid alternative WordNet sense)
            struct_ok = False
            for gspec in gold_specs:
                ok_s = True
                arcs = _tree_arcs(tree)
                if len(arcs) != len(gspec["arcs"]):
                    ok_s = False
                else:
                    for idx_str, exp in gspec["arcs"].items():
                        idx = int(idx_str)
                        if idx not in arcs or arcs[idx][:2] != (exp["parent"], exp["rel"]) or arcs[idx][2].pos != exp["pos"]:
                            ok_s = False
                            break
                if ok_s and not _has_cross_pos_hybrid(usvs, tree):
                    struct_ok = True
                    break
            if not struct_ok:
                unmatched_structural += 1

        is_exact = (len(missing) == 0 and unmatched_structural == 0 and len(hybrids) == 0
                    and not leaks["token_leak"] and not leaks["score_leak"])
        exact_sets += int(is_exact)
        matched_gold += len(gold_specs) - len(missing)
        total_missing += len(missing)
        total_extra += unmatched_structural
        total_hybrids += len(hybrids)

        rows.append({
            "id": case["id"],
            "category": case["category"],
            "text": text,
            "emitted_trees": len(trees),
            "gold_readings": len(gold_specs),
            "missing": missing,
            "extra_unmatched_trees": unmatched_structural,
            "invalid_hybrids": hybrids,
            "leaks": leaks,
            "exact": is_exact,
        })

    return {
        "n": len(cases),
        "exact_set_accuracy": round(exact_sets / max(len(cases), 1), 4),
        "exact_sets": exact_sets,
        "gold_readings": total_gold,
        "matched_gold": matched_gold,
        "missing": total_missing,
        "extra_unmatched_trees": total_extra,
        "invalid_hybrids": total_hybrids,
        "rows": rows,
    }


def _eval_prose_sample(enc: NaomiEncoder, parser_reader: Reader, usvs, sample_rows, mode: str, grammar_check: bool):
    results = []
    n_connected = 0
    n_parser_connected = 0
    n_valid_reading = 0
    n_zero_hybrid_top = 0
    n_all_content_usvs = 0
    for row in sample_rows:
        text = row["text"]
        rr = parser_reader.read_parser(text)
        parser_ok = rr is not None and rr.tree is not None and not rr.tree.diagnostics
        if parser_ok:
            n_parser_connected += 1

        if mode == "baseline":
            trees = [p.tree for p in enc.propose(text, k=4)]
        else:
            bundle = enc.propose_readings(text, k_trees=4, grammar_filter=grammar_check)
            trees = [r.tree for r in bundle.readings]

        connected = bool(trees) and all(t.root.token_index is not None for t in trees)
        if connected:
            n_connected += 1
        top = trees[0] if trees else None
        top_hybrids = _has_cross_pos_hybrid(usvs, top) if top is not None else ["no_tree"]
        if not top_hybrids:
            n_zero_hybrid_top += 1

        # Check USVS coverage on content tokens of the top tree
        content_ok = False
        missing_usvs = []
        if top is not None:
            content_nodes = [n for n, _, _ in walk(top.root)
                             if n.token_index is not None and n.pos in ("NOUN", "VERB", "ADJ", "ADV")]
            for cn in content_nodes:
                if not _node_vec_tuples(usvs, cn):
                    missing_usvs.append((cn.token, cn.pos, cn.sense, cn.senses[:2]))
            content_ok = len(missing_usvs) == 0
            if content_ok:
                n_all_content_usvs += 1

        valid_any = any(not _has_cross_pos_hybrid(usvs, t) for t in trees)
        if valid_any:
            n_valid_reading += 1

        results.append({
            "id": row["id"],
            "story": row["story"],
            "text": text,
            "parser_clean": parser_ok,
            "emitted_trees": len(trees),
            "valid_reading_present": valid_any,
            "top_hybrids": top_hybrids,
            "missing_content_usvs": missing_usvs,
            "all_content_usvs": content_ok,
        })

    n = max(len(sample_rows), 1)
    return {
        "n": len(sample_rows),
        "parser_clean_count": n_parser_connected,
        "encoder_connected_count": n_connected,
        "valid_reading_present_count": n_valid_reading,
        "top_zero_hybrid_count": n_zero_hybrid_top,
        "all_content_usvs_count": n_all_content_usvs,
        "valid_reading_rate": round(n_valid_reading / n, 4),
        "all_content_usvs_rate": round(n_all_content_usvs / n, 4),
        "rows": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "runs/naomi_encoder/usvs3_best.pt"))
    ap.add_argument("--mode", choices=["baseline", "readings"], required=True)
    ap.add_argument("--split", choices=["development", "evaluation", "both"], default="development")
    ap.add_argument("--prose-sample", action="store_true")
    ap.add_argument("--no-grammar-filter", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(2)
    usvs = _sense_space()
    enc = NaomiEncoder.load(args.ckpt, usvs=usvs, grammar_weight=0.25)
    bench = json.loads((ROOT / "data/thought_loop/full_reading_benchmark.json").read_text(encoding="utf-8"))

    report = {
        "ckpt": args.ckpt,
        "mode": args.mode,
        "split": args.split,
        "grammar_filter": not args.no_grammar_filter,
        "splits": {},
    }
    splits = ["development", "evaluation"] if args.split == "both" else [args.split]
    for sp in splits:
        report["splits"][sp] = _eval_benchmark(enc, usvs, bench[sp], args.mode, not args.no_grammar_filter)

    if args.prose_sample:
        sample = json.loads((ROOT / "data/thought_loop/fairytale_prose_sample.json").read_text(encoding="utf-8"))
        pr = Reader(use_parser=True, use_encoder=False, cache_path=None)
        report["prose_sample"] = _eval_prose_sample(enc, pr, usvs, sample["sentences"], args.mode, not args.no_grammar_filter)

    report["seconds"] = round(time.time() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = {k: {m: v[m] for m in ("n", "exact_sets", "exact_set_accuracy", "matched_gold", "gold_readings", "missing", "extra_unmatched_trees", "invalid_hybrids")}
               for k, v in report["splits"].items()}
    if "prose_sample" in report:
        ps = report["prose_sample"]
        summary["prose_sample"] = {k: ps[k] for k in ("n", "parser_clean_count", "encoder_connected_count", "valid_reading_present_count", "top_zero_hybrid_count", "all_content_usvs_count", "valid_reading_rate", "all_content_usvs_rate")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
