"""Step 1 Local Natural-Prose Pilot: live NaomiEncoder -> ReadingLoop -> UnifiedThoughtLoop -> NaomiDecoder.

No ProseBridge, no gold hints, no test.json. Evaluates:
  --part prose : Zero-shot transfer from prose_curriculum entities/templates (plus defeasible prose)
                 to unseen nouns + unseen inverted/stranded syntax in prose_scale_panel.json,
                 plus ReadingLoop.reason_with ambiguity preservation and steps=1 baseline.
  --part ftqa  : Small FairytaleQA natural-prose pilot on train.json -> valid.json (cache + live
                 NaomiEncoder fallback), scoring decoded ROUGE-L/F1, wrong-passage abstention,
                 empty-memory abstention, counterfactual answer-sentence removal, and steps=1 vs 6.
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
from naomi.encoder import NaomiEncoder, ReadingBundle  # noqa: E402
from naomi.reader import _sense_space, normalize  # noqa: E402
from naomi.reading_loop import ReadingLoop  # noqa: E402
from naomi.thought_loop import (  # noqa: E402
    BRIDGE_RELS,
    Source,
    UnifiedThoughtLoop,
    encode_context,
    encode_readings,
)
from naomi.tree import walk  # noqa: E402
from naomi.types import REL_ROOT, REL_UNATTACHED, Tree  # noqa: E402
from nsm_ct.corpus_text import iter_sentences  # noqa: E402


ENCODER_CKPT = ROOT / "runs" / "naomi_encoder" / "usvs3_scaled_best.pt"
PROSE_CURRICULUM_JSON = ROOT / "data" / "thought_loop" / "prose_curriculum.json"
PROSE_SCALE_PANEL_JSON = ROOT / "data" / "thought_loop" / "prose_scale_panel.json"
FTQA_DATA_DIR = ROOT / "data" / "fairytaleqa_full"
FTQA_TREE_CACHE = ROOT / "runs" / "naomi_mind" / "fairytaleqa_trees.pkl"
OUT_DIR = ROOT / "dev" / "reports"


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
            else:
                if dp[j - 1] > dp[j]:
                    dp[j] = dp[j - 1]
            prev = cur
    lcs = dp[n]
    p_l = lcs / m
    r_l = lcs / n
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
    p_f = ov / m
    r_f = ov / n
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


def _collect_rels(examples: Sequence[dict]) -> List[str]:
    rels = {REL_ROOT, *BRIDGE_RELS}
    for ex in examples:
        for s in ex["sources"]:
            if s.node.rel:
                rels.add(s.node.rel)
            for _, rel in s.links:
                rels.add(rel)
        for s in ex["q_sources"]:
            if s.node.rel:
                rels.add(s.node.rel)
            for _, rel in s.links:
                rels.add(rel)
    return sorted(rels)


class BundleCache:
    """Parse raw English once via live NaomiEncoder and cache ReadingBundle objects."""

    def __init__(self, encoder: NaomiEncoder, k_trees: int = 4):
        self.encoder = encoder
        self.k_trees = k_trees
        self._cache: Dict[str, ReadingBundle] = {}

    def get(self, sent: str) -> ReadingBundle:
        key = sent.strip()
        if key not in self._cache:
            self._cache[key] = self.encoder.propose_readings(key, k_trees=self.k_trees, grammar_filter=True)
        return self._cache[key]

    def __len__(self) -> int:
        return len(self._cache)


# ---------------------------------------------------------------------------
# Part A: Raw English containment & defeasible reasoning -> prose_scale_panel
# ---------------------------------------------------------------------------

def _compile_prose_example(
    sents: Sequence[str],
    question: str,
    gold_lemma: Optional[str],
    bcache: BundleCache,
    usvs,
    target_prov: Optional[str] = None,
) -> Optional[dict]:
    loop = ReadingLoop(usvs=usvs)
    for s in sents:
        b = bcache.get(s)
        if not (b.packed or b.readings):
            return None
        loop.observe(b)
    if len(loop.slots) > 1:
        loop.deliberate()
    qb = bcache.get(question)
    q_src = qb.packed or qb.readings
    if not q_src:
        return None
    assigned = encode_readings(loop.slots, q_src[0], usvs, max_assignments=2)
    if not assigned:
        return None
    _combo, sources, vectors, q_vectors = assigned[0]
    q_sources = [s for s in sources if not s.evidence]

    targets: List[int] = []
    if gold_lemma is not None:
        gl = normalize(gold_lemma)
        for i, s in enumerate(sources):
            if not s.evidence:
                continue
            if target_prov is not None and s.provenance != target_prov:
                continue
            if normalize(s.node.lemma or "") == gl or normalize(s.node.token or "") == gl:
                targets.append(i)
        if not targets and target_prov is not None:
            for i, s in enumerate(sources):
                if s.evidence and (normalize(s.node.lemma or "") == gl or normalize(s.node.token or "") == gl):
                    targets.append(i)
        if not targets:
            return None
    else:
        targets = [len(sources)]

    # Include content children inside the answer node if any (e.g. "the hall" -> det child)
    children: List[int] = []
    if targets and targets[0] < len(sources):
        r0 = targets[0]
        children = [dst for dst, _ in sources[r0].links if 0 <= dst < len(sources) and sources[dst].provenance == sources[r0].provenance]

    return {
        "sents": list(sents),
        "question": question,
        "gold_lemma": gold_lemma,
        "sources": sources,
        "q_sources": q_sources,
        "vectors": vectors,
        "q_vectors": q_vectors,
        "targets": targets,
        "children": children,
    }


def _build_prose_curriculum(bcache: BundleCache, usvs, seed: int = 42) -> Tuple[List[dict], List[dict]]:
    curr = json.loads(PROSE_CURRICULUM_JSON.read_text(encoding="utf-8"))
    ents = curr["entities"]
    objs = [k for k, v in ents.items() if v == "object"]
    ctrs = [k for k, v in ents.items() if v == "container"]
    rooms = [k for k, v in ents.items() if v == "room"]
    fact_tmpls = list(curr["fact_templates"])
    touch_tmpls = list(curr["touch_templates"])
    q_tmpls = list(curr["query_templates"])

    rng = random.Random(seed)
    examples: List[dict] = []

    def _fact(src: str, tgt: str) -> str:
        return rng.choice(fact_tmpls).format(source=src, target=tgt)

    def _touch(src: str, tgt: str) -> str:
        return rng.choice(touch_tmpls).format(source=src, target=tgt)

    # 1. Depth-2 & depth-3 containment chains (with distractors and touch distractors)
    for _ in range(96):
        o1, o2 = rng.sample(objs, 2)
        c1, c2 = rng.sample(ctrs, 2)
        r1, r2 = rng.sample(rooms, 2)
        depth3 = rng.random() < 0.35
        if depth3 and len(ctrs) >= 3:
            c1, c2, c3 = rng.sample(ctrs, 3)
            chain_sents = [_fact(o1, c1), _fact(c1, c2), _fact(c2, r1)]
            dist_sents = [_fact(o2, c3), _fact(c3, r2), _touch(o1, o2)]
        else:
            chain_sents = [_fact(o1, c1), _fact(c1, r1)]
            dist_sents = [_fact(o2, c2), _fact(c2, r2), _touch(o1, o2)]
        all_sents = chain_sents + rng.sample(dist_sents, rng.randint(1, len(dist_sents)))
        rng.shuffle(all_sents)
        ask_room = rng.random() < 0.8
        kind = "room" if ask_room else "container"
        gold = r1 if ask_room else c1
        q = rng.choice(q_tmpls).format(kind=kind, source=o1)
        ex = _compile_prose_example(all_sents, q, gold, bcache, usvs)
        if ex is not None:
            ex["family"] = "containment_train"
            examples.append(ex)

    # 2. Negative / broken-bridge abstentions on containment
    for _ in range(28):
        o1, o2 = rng.sample(objs, 2)
        c1, c2 = rng.sample(ctrs, 2)
        r1, r2 = rng.sample(rooms, 2)
        mode = rng.choice(["broken_bridge", "missing_object", "touch_only"])
        if mode == "broken_bridge":
            sents = [_fact(o1, c1), _fact(c2, r1), _fact(o2, r2)]
        elif mode == "missing_object":
            sents = [_fact(c1, r1), _fact(o2, c2)]
        else:
            sents = [_touch(o1, c1), _fact(c2, r1)]
        rng.shuffle(sents)
        q = rng.choice(q_tmpls).format(kind="room", source=o1)
        ex = _compile_prose_example(sents, q, None, bcache, usvs)
        if ex is not None:
            ex["family"] = f"neg_{mode}"
            examples.append(ex)

    # 3. Defeasible multi-sentence reasoning in natural prose (names outside scale panel)
    names = ["Leo", "Milo", "Nora", "Mia"]
    pets = ["dog", "cat", "rabbit"]
    for _ in range(32):
        n1, n2 = rng.sample(names, 2)
        p1 = rng.choice(pets)
        defeated = rng.random() < 0.5
        missing = rng.random() < 0.2
        if missing:
            sents = [
                f"{n1} played outside.",
                f"If someone loses a pet, they feel sad.",
            ]
            gold = None
        elif defeated:
            sents = [
                f"If someone loses a pet, they feel sad.",
                f"{n1} lost his {p1}." if n1 in ("Leo", "Milo") else f"{n1} lost her {p1}.",
                f"{n1} laughed and felt happy.",
                f"{n2} walked slowly.",
            ]
            gold = "happy"
        else:
            sents = [
                f"If someone loses a pet, they feel sad.",
                f"{n1} lost his {p1}." if n1 in ("Leo", "Milo") else f"{n1} lost her {p1}.",
                f"{n2} laughed and felt happy.",
            ]
            gold = "sad"
        q = f"How does {n1} feel?"
        ex = _compile_prose_example(sents, q, gold, bcache, usvs)
        if ex is not None:
            ex["family"] = "defeasible_train"
            examples.append(ex)

    # 4. Held-out prose eval panel from prose_scale_panel.json (100% unseen nouns & syntax)
    panel = json.loads(PROSE_SCALE_PANEL_JSON.read_text(encoding="utf-8"))
    stmt = panel["statement"]  # "Inside the {target} is the {source}."
    q_tpl = panel["question"]  # "Which room is the {source} in?"
    other_room = panel["other_room"]
    d_src, _, d_room = panel["distractor"]

    eval_cases: List[dict] = []
    for obj, ctr, room in panel["entities"]:
        s_obj_ctr = stmt.format(source=obj, target=ctr)
        s_ctr_room = stmt.format(source=ctr, target=room)
        s_ctr_alt = stmt.format(source=ctr, target=other_room)
        s_dist = stmt.format(source=d_src, target=d_room)
        q_main = q_tpl.format(source=obj)
        q_swap = q_tpl.format(source=d_src)

        specs = [
            ("supported", [s_obj_ctr, s_ctr_room], q_main, room),
            ("extra_distractor", [s_obj_ctr, s_ctr_room, s_dist], q_main, room),
            ("replaced_location", [s_obj_ctr, s_ctr_alt, s_dist], q_main, other_room),
            ("removed_bridge", [s_obj_ctr, s_dist], q_main, None),
            ("question_swapped_entity", [s_obj_ctr, s_ctr_room, s_dist], q_swap, d_room),
        ]
        for mode, sents, q_str, gold in specs:
            ex = _compile_prose_example(sents, q_str, gold, bcache, usvs)
            if ex is None:
                raise RuntimeError(f"Failed to compile unseen panel case {obj}/{ctr}/{room} {mode}")
            ex["mode"] = mode
            ex["triple"] = [obj, ctr, room]
            eval_cases.append(ex)

    return examples, eval_cases


def _train_model(
    train_pool: List[dict],
    rels: List[str],
    d_axes: int,
    unk_ax: Optional[int],
    width: int,
    steps: int,
    n_updates: int,
    seed: int,
    lr: float = 1.5e-3,
    batch_accum: int = 4,
    batch_size: int = 1,
    valid_eval_fn=None,
    eval_every: int = 0,
    select_best: bool = True,
) -> Tuple[UnifiedThoughtLoop, dict]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = UnifiedThoughtLoop(
        d_axes=d_axes,
        relations=rels,
        width=width,
        max_steps=steps,
        unk_ax=unk_ax,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.time()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_valid: Optional[dict] = None
    best_score = -1.0
    history: List[dict] = []

    opt.zero_grad()
    losses: List[float] = []
    for step_i in range(1, n_updates + 1):
        if batch_size > 1:
            batch = []
            for _ in range(batch_size):
                ex = rng.choice(train_pool)
                batch.append((
                    ex["sources"],
                    ex["vectors"],
                    ex["q_vectors"],
                    ex["targets"],
                    ex.get("children", ()),
                ))
            loss = model.loss_batch(batch)
        else:
            ex = rng.choice(train_pool)
            loss = model.loss(
                ex["sources"],
                ex["vectors"],
                ex["q_vectors"],
                ex["targets"],
                target_children=ex.get("children", ()),
            )
        (loss / float(batch_accum)).backward()
        losses.append(float(loss.item()))
        if step_i % batch_accum == 0 or step_i == n_updates:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()

        if eval_every and (step_i % eval_every == 0 or step_i == n_updates) and valid_eval_fn is not None:
            model.eval()
            metrics = valid_eval_fn(model)
            model.train()
            mean_loss = float(np.mean(losses[-min(len(losses), eval_every):]))
            rec = {"step": step_i, "loss": round(mean_loss, 4), "elapsed_s": round(time.time() - t0, 1), **metrics}
            history.append(rec)
            score = float(metrics.get("select_score", metrics.get("overall", 0.0)))
            print(f"  [steps={steps} upd={step_i}/{n_updates}] loss={mean_loss:.4f} {metrics}")
            if score >= best_score:
                best_score = score
                best_valid = metrics
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if select_best and best_valid is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {
        "steps": steps,
        "width": width,
        "n_updates": n_updates,
        "elapsed_s": round(time.time() - t0, 2),
        "final_loss": round(float(np.mean(losses[-min(len(losses), 40):])), 4),
        "history": history,
    }


def _expected_steps(trace) -> float:
    if isinstance(trace, dict) and trace.get("halt_weights"):
        return sum((i + 1) * float(w) for i, w in enumerate(trace["halt_weights"]))
    return 0.0


@torch.no_grad()
def _eval_prose_panel(model: UnifiedThoughtLoop, eval_cases: List[dict], decoder: NaomiDecoder) -> dict:
    by_mode: Dict[str, List[int]] = {}
    step_counts: List[float] = []
    sample_failures: List[dict] = []
    sample_successes: List[dict] = []

    for ex in eval_cases:
        choice, _kids, ws, trace = model.predict(ex["sources"], ex["vectors"], ex["q_vectors"], child_thr=0.55)
        n_src = len(ex["sources"])
        st_used = _expected_steps(trace)
        step_counts.append(st_used)
        gold = ex["gold_lemma"]
        mode = ex["mode"]
        decoded = _decode_ws(ws, decoder)
        if gold is None:
            ok = int(choice == n_src or not decoded)
            pred_tok = "<ABSTAIN>" if choice == n_src else (ex["sources"][choice].node.lemma if choice < n_src else "?")
        else:
            pred_norm_toks = [t for t in normalize(decoded).split() if t]
            ok = int((choice in ex["targets"]) and (normalize(gold) in pred_norm_toks))
            pred_tok = ex["sources"][choice].node.lemma if choice < n_src else "<ABSTAIN>"
        by_mode.setdefault(mode, []).append(ok)
        rec = {
            "mode": mode,
            "triple": ex["triple"],
            "question": ex["question"],
            "gold": gold,
            "pred": pred_tok,
            "decoded": decoded,
            "steps_used": round(st_used, 2),
            "ok": bool(ok),
        }
        if not ok and len(sample_failures) < 8:
            sample_failures.append(rec)
        elif ok and len(sample_successes) < 5:
            sample_successes.append(rec)

    mode_acc = {m: round(sum(v) / len(v), 4) for m, v in sorted(by_mode.items())}
    total_ok = sum(sum(v) for v in by_mode.values())
    total_n = sum(len(v) for v in by_mode.values())
    return {
        "overall": round(total_ok / max(1, total_n), 4),
        "correct": total_ok,
        "total": total_n,
        "by_mode": mode_acc,
        "mean_steps": round(float(np.mean(step_counts)), 2) if step_counts else 0.0,
        "sample_successes": sample_successes,
        "sample_failures": sample_failures,
    }


def _eval_ambiguity(model: UnifiedThoughtLoop, bcache: BundleCache, decoder: NaomiDecoder, usvs) -> dict:
    b_amb = bcache.get("They saw her duck.")
    b_bird = bcache.get("The duck swam away.")
    b_verb = bcache.get("She bent down quickly.")
    q_who = bcache.get("Who saw something?")
    q_what = bcache.get("What did they see?")

    results = {}
    for label, ctx_bundles, q_bundle, expect_abstain, expect_lemma in [
        ("ambig_unresolved_what", [b_amb], q_what, True, None),
        ("bird_resolved_what", [b_amb, b_bird], q_what, False, "duck"),
        ("verb_resolved_what", [b_amb, b_verb], q_what, False, None),
        ("shared_who", [b_amb], q_who, False, "they"),
    ]:
        loop = ReadingLoop(usvs=usvs)
        for b in ctx_bundles:
            loop.observe(b)
        if len(loop.slots) > 1:
            loop.deliberate()
        ans = loop.reason_with(model, q_bundle, decoder=decoder)
        results[label] = {
            "abstained": not ans.stated,
            "expect_abstain": expect_abstain,
            "text": ans.text,
            "expect_lemma": expect_lemma,
            "slot_active_counts": [len(s.active) for s in loop.slots],
        }
    return results


def run_part_prose(args) -> dict:
    print("[prose] loading USVS, NaomiEncoder, NaomiDecoder...")
    usvs = _sense_space()
    unk_ax = usvs._axis_index.get("UNKNOWN") if hasattr(usvs, "_axis_index") else None
    enc = NaomiEncoder.load(str(ENCODER_CKPT), usvs=usvs, grammar_weight=0.25)
    decoder = NaomiDecoder.load(usvs=usvs)
    bcache = BundleCache(enc, k_trees=4)

    t_build = time.time()
    train_pool, eval_cases = _build_prose_curriculum(bcache, usvs, seed=args.seed)
    rels = _collect_rels(train_pool + eval_cases)
    print(
        f"[prose] built train={len(train_pool)} unseen_eval={len(eval_cases)} "
        f"unique_sentences={len(bcache)} rels={len(rels)} in {time.time() - t_build:.1f}s"
    )

    print(f"[prose] training UnifiedThoughtLoop width={args.width} steps={args.steps}...")
    m_multi, hist_multi = _train_model(
        train_pool,
        rels,
        len(usvs.axes),
        unk_ax,
        width=args.width,
        steps=args.steps,
        n_updates=args.prose_updates,
        seed=args.seed,
        batch_accum=1,
        batch_size=8,
        valid_eval_fn=lambda m: {"overall": _eval_prose_panel(m, eval_cases, decoder)["overall"]},
        eval_every=max(80, args.prose_updates // 3),
        select_best=False,
    )
    eval_multi = _eval_prose_panel(m_multi, eval_cases, decoder)
    train_check_multi = _eval_prose_panel(
        m_multi,
        [{**ex, "mode": ex.get("family", "train"), "triple": []} for ex in train_pool[:48]],
        decoder,
    )
    amb_multi = _eval_ambiguity(m_multi, bcache, decoder, usvs)

    print(f"[prose] training 1-step baseline width={args.width} steps=1...")
    m_one, hist_one = _train_model(
        train_pool,
        rels,
        len(usvs.axes),
        unk_ax,
        width=args.width,
        steps=1,
        n_updates=args.prose_updates,
        seed=args.seed,
        batch_accum=1,
        batch_size=8,
        valid_eval_fn=lambda m: {"overall": _eval_prose_panel(m, eval_cases, decoder)["overall"]},
        eval_every=max(80, args.prose_updates // 3),
        select_best=False,
    )
    eval_one = _eval_prose_panel(m_one, eval_cases, decoder)

    report = {
        "pilot": "part_a_raw_prose_zero_shot",
        "encoder_ckpt": str(ENCODER_CKPT),
        "train_examples": len(train_pool),
        "eval_examples": len(eval_cases),
        "unique_sentences_parsed": len(bcache),
        "width": args.width,
        "multi_step": {
            "steps": args.steps,
            "train_check_48": {"overall": train_check_multi["overall"], "by_mode": train_check_multi["by_mode"]},
            "eval": eval_multi,
            "ambiguity": amb_multi,
            "train": hist_multi,
        },
        "one_step_baseline": {"steps": 1, "eval": eval_one, "train": hist_one},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "unified_prose_pilot_part_a.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[prose] DONE steps={args.steps}: {eval_multi['overall']} ({eval_multi['by_mode']}) vs steps=1: {eval_one['overall']} ({eval_one['by_mode']})")
    print(f"[prose] wrote {out_path}")
    return report


# ---------------------------------------------------------------------------
# Part B: Small FairytaleQA Natural-Prose Pilot (train.json -> valid.json)
# ---------------------------------------------------------------------------

def _load_diverse_rows(split: str, limit: int, max_per_story: int = 8) -> List[dict]:
    rows = [json.loads(line) for line in open(FTQA_DATA_DIR / f"{split}.json", encoding="utf-8")]
    picked: List[dict] = []
    counts: Dict[str, int] = {}
    for r in rows:
        st = r.get("story_name", "")
        c = counts.get(st, 0)
        if c >= max_per_story:
            continue
        counts[st] = c + 1
        picked.append(r)
        if len(picked) >= limit:
            break
    if len(picked) < limit:
        seen = {id(r) for r in picked}
        for r in rows:
            if id(r) not in seen:
                picked.append(r)
                if len(picked) >= limit:
                    break
    return picked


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
        nd = sources[i].node
        for ch in nd.children:
            ci = id_to_idx.get(id(ch))
            if ci is not None:
                children_of[i].append(ci)
                parent_of[ci] = i
    # Compute depths BFS from roots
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


def _build_ftqa_pool(
    rows: List[dict],
    tree_cache: Dict[str, Optional[Tree]],
    encoder: NaomiEncoder,
    usvs,
    *,
    is_train: bool,
    n_wrong_neg: int,
    seed: int,
) -> Tuple[List[dict], List[dict], dict]:
    rng = random.Random(seed)
    stats = {"cache_hits": 0, "live_parses": 0, "missing_q": 0, "oracle_below_thr": 0}
    live_cache: Dict[str, Optional[Tree]] = {}

    def _get_tree(sent: str) -> Optional[Tree]:
        if sent in tree_cache and tree_cache[sent] is not None:
            stats["cache_hits"] += 1
            return tree_cache[sent]
        if sent in live_cache:
            return live_cache[sent]
        stats["live_parses"] += 1
        b = encoder.propose_readings(sent, k_trees=2, grammar_filter=True)
        rs = b.packed or b.readings
        tr = rs[0].tree if rs else None
        live_cache[sent] = tr
        return tr

    pos_items: List[dict] = []
    for ri, row in enumerate(rows):
        q_tree = _get_tree(row["question"])
        if q_tree is None:
            stats["missing_q"] += 1
            continue
        sents = []
        sent_trees: List[Tuple[str, Tree]] = []
        for si, s in enumerate(iter_sentences(row["content"])):
            tr = _get_tree(s)
            if tr is not None:
                sents.append(s)
                sent_trees.append((f"s{si}", tr))
        if not sent_trees:
            continue

        sources, vectors, q_vectors = encode_context(sent_trees, q_tree, usvs)
        q_sources = [s for s in sources if not s.evidence]
        ans_raw = row["answer"][0] if isinstance(row["answer"], list) else row["answer"]
        gold_toks = [t for t in normalize(ans_raw).split() if t]
        root_idx, child_idxs, oracle_sc = _find_best_subtree_in_sources(sources, gold_toks)
        if root_idx is None or oracle_sc < 0.15:
            stats["oracle_below_thr"] += 1
            if is_train:
                continue

        item = {
            "row_idx": ri,
            "story_name": row.get("story_name", ""),
            "question": row["question"],
            "answer": ans_raw,
            "ex_or_im": row.get("ex_or_im", ""),
            "sents": sents,
            "sent_trees": sent_trees,
            "q_tree": q_tree,
            "sources": sources,
            "q_sources": q_sources,
            "vectors": vectors,
            "q_vectors": q_vectors,
            "targets": [root_idx] if root_idx is not None else [len(sources)],
            "children": child_idxs,
            "oracle_sc": round(oracle_sc, 4),
            "is_neg": False,
        }
        pos_items.append(item)

    # Wrong-passage negatives (story-mismatched content)
    neg_items: List[dict] = []
    if len(pos_items) >= 2 and n_wrong_neg > 0:
        for _ in range(n_wrong_neg * 2):
            if len(neg_items) >= n_wrong_neg:
                break
            a = rng.choice(pos_items)
            b = rng.choice(pos_items)
            if a["story_name"] == b["story_name"] and len({p["story_name"] for p in pos_items}) > 1:
                continue
            sources, vectors, q_vectors = encode_context(b["sent_trees"], a["q_tree"], usvs)
            neg_items.append({
                "story_name": b["story_name"],
                "question": a["question"],
                "answer": "",
                "sources": sources,
                "q_sources": [s for s in sources if not s.evidence],
                "vectors": vectors,
                "q_vectors": q_vectors,
                "targets": [len(sources)],
                "children": [],
                "oracle_sc": 0.0,
                "is_neg": True,
            })

    return pos_items, neg_items, stats


@torch.no_grad()
def _eval_ftqa(
    model: UnifiedThoughtLoop,
    pos_items: List[dict],
    neg_items: List[dict],
    decoder: NaomiDecoder,
    usvs,
    max_cf: int = 30,
) -> dict:
    rls_all: List[float] = []
    f1s_all: List[float] = []
    rls_ans: List[float] = []
    rls_ex: List[float] = []
    rls_im: List[float] = []
    answered = 0
    ep_hits = 0
    ep_total = 0
    steps_used: List[float] = []
    samples: List[dict] = []

    for it in pos_items:
        choice, _kids, ws, trace = model.predict(it["sources"], it["vectors"], it["q_vectors"], child_thr=0.55)
        n_src = len(it["sources"])
        st_used = _expected_steps(trace)
        steps_used.append(st_used)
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
        if len(samples) < 8:
            samples.append({
                "story": it["story_name"],
                "ex_or_im": it["ex_or_im"],
                "q": it["question"],
                "gold": it["answer"],
                "pred": decoded if not abstained else "<ABSTAIN>",
                "rouge_l": round(rl, 4),
                "oracle_sc": it["oracle_sc"],
                "steps": round(st_used, 2),
            })

    neg_abstain = 0
    for it in neg_items:
        choice, _kids, ws, _trace = model.predict(it["sources"], it["vectors"], it["q_vectors"], child_thr=0.55)
        if choice == len(it["sources"]) or ws.answer_tree() is None:
            neg_abstain += 1

    # Empty-memory abstention check
    empty_abstain = 0
    empty_n = min(10, len(pos_items))
    for it in pos_items[:empty_n]:
        q_src, q_vec, q_qv = encode_context([], it["q_tree"], usvs)
        choice, _kids, ws, _trace = model.predict(q_src, q_vec, q_qv, child_thr=0.55)
        if choice == len(q_src) or ws.answer_tree() is None:
            empty_abstain += 1

    # Counterfactual answer-sentence removal check
    cf_tested = 0
    cf_abstained = 0
    cf_rouge_before: List[float] = []
    cf_rouge_after: List[float] = []
    for it in pos_items:
        if cf_tested >= max_cf:
            break
        n_src = len(it["sources"])
        if not it["targets"] or it["targets"][0] >= n_src:
            continue
        tgt_idx = it["targets"][0]
        prov = it["sources"][tgt_idx].provenance  # e.g. "s0"
        if len(it["sent_trees"]) <= 1 or not any(p == prov for p, _ in it["sent_trees"]):
            continue
        # Baseline on original
        c0, _k0, ws0, _ = model.predict(it["sources"], it["vectors"], it["q_vectors"], child_thr=0.55)
        d0 = "" if (c0 == n_src or ws0.answer_tree() is None) else _decode_ws(ws0, decoder)
        rl0, _ = _text_metrics(d0, it["answer"])

        kept_trees = [(p, tr) for p, tr in it["sent_trees"] if p != prov]
        s_cf, v_cf, q_cf = encode_context(kept_trees, it["q_tree"], usvs)
        c1, _k1, ws1, _ = model.predict(s_cf, v_cf, q_cf, child_thr=0.55)
        d1 = "" if (c1 == len(s_cf) or ws1.answer_tree() is None) else _decode_ws(ws1, decoder)
        rl1, _ = _text_metrics(d1, it["answer"])
        cf_tested += 1
        if c1 == len(s_cf) or ws1.answer_tree() is None:
            cf_abstained += 1
        cf_rouge_before.append(rl0)
        cf_rouge_after.append(rl1)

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
        "cf_rouge_before": round(float(np.mean(cf_rouge_before)) if cf_rouge_before else 0.0, 4),
        "cf_rouge_after": round(float(np.mean(cf_rouge_after)) if cf_rouge_after else 0.0, 4),
        "mean_steps": round(float(np.mean(steps_used)) if steps_used else 0.0, 2),
        "select_score": round(0.75 * rl_mean + 0.25 * neg_acc, 4),
        "samples": samples,
    }


def run_part_ftqa(args) -> dict:
    print("[ftqa] loading USVS, tree cache, NaomiEncoder, NaomiDecoder...")
    usvs = _sense_space()
    unk_ax = usvs._axis_index.get("UNKNOWN") if hasattr(usvs, "_axis_index") else None
    enc = NaomiEncoder.load(str(ENCODER_CKPT), usvs=usvs, grammar_weight=0.25)
    decoder = NaomiDecoder.load(usvs=usvs)
    tree_cache = pickle.loads(FTQA_TREE_CACHE.read_bytes()) if FTQA_TREE_CACHE.exists() else {}

    train_rows = _load_diverse_rows("train", args.ftqa_train, max_per_story=8)
    valid_rows = _load_diverse_rows("valid", args.ftqa_valid, max_per_story=6)

    t0 = time.time()
    train_pos, train_neg, train_stats = _build_ftqa_pool(
        train_rows, tree_cache, enc, usvs, is_train=True, n_wrong_neg=max(16, args.ftqa_train // 4), seed=args.seed
    )
    valid_pos, valid_neg, valid_stats = _build_ftqa_pool(
        valid_rows, tree_cache, enc, usvs, is_train=False, n_wrong_neg=max(12, args.ftqa_valid // 2), seed=args.seed + 1
    )
    train_all = train_pos + train_neg
    rels = _collect_rels(train_all + valid_pos)
    print(
        f"[ftqa] built train_pos={len(train_pos)} train_neg={len(train_neg)} "
        f"valid_pos={len(valid_pos)} valid_neg={len(valid_neg)} rels={len(rels)} in {time.time() - t0:.1f}s "
        f"(train_stats={train_stats}, valid_stats={valid_stats})"
    )

    n_updates = len(train_all) * args.ftqa_epochs
    eval_every = max(len(train_all) * 2, 1)

    def _compact_valid(m: UnifiedThoughtLoop) -> dict:
        res = _eval_ftqa(m, valid_pos, valid_neg, decoder, usvs, max_cf=20)
        return {k: res[k] for k in ("rouge_l_all", "f1_all", "ep_acc", "neg_abstain_acc", "coverage", "select_score")}

    print(f"[ftqa] training UnifiedThoughtLoop width={args.width} steps={args.steps} updates={n_updates}...")
    m_multi, hist_multi = _train_model(
        train_all,
        rels,
        len(usvs.axes),
        unk_ax,
        width=args.width,
        steps=args.steps,
        n_updates=n_updates,
        seed=args.seed,
        lr=1.5e-3,
        batch_accum=1,
        valid_eval_fn=_compact_valid,
        eval_every=eval_every,
    )
    eval_multi = _eval_ftqa(m_multi, valid_pos, valid_neg, decoder, usvs, max_cf=30)

    print(f"[ftqa] training 1-step baseline width={args.width} steps=1 updates={n_updates}...")
    m_one, hist_one = _train_model(
        train_all,
        rels,
        len(usvs.axes),
        unk_ax,
        width=args.width,
        steps=1,
        n_updates=n_updates,
        seed=args.seed,
        lr=1.5e-3,
        batch_accum=1,
        valid_eval_fn=_compact_valid,
        eval_every=eval_every,
    )
    eval_one = _eval_ftqa(m_one, valid_pos, valid_neg, decoder, usvs, max_cf=30)

    report = {
        "pilot": "part_b_fairytaleqa_valid",
        "split_note": "Trained on train.json subset; evaluated on valid.json subset; test.json untouched.",
        "train_pos": len(train_pos),
        "train_neg": len(train_neg),
        "valid_pos": len(valid_pos),
        "valid_neg": len(valid_neg),
        "train_stats": train_stats,
        "valid_stats": valid_stats,
        "width": args.width,
        "epochs": args.ftqa_epochs,
        "multi_step": {"steps": args.steps, "eval": eval_multi, "train": hist_multi},
        "one_step_baseline": {"steps": 1, "eval": eval_one, "train": hist_one},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "unified_prose_pilot_ftqa.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[ftqa] DONE steps={args.steps}: valid rouge_l={eval_multi['rouge_l_all']} neg_abstain={eval_multi['neg_abstain_acc']} "
        f"| steps=1: valid rouge_l={eval_one['rouge_l_all']} neg_abstain={eval_one['neg_abstain_acc']}"
    )
    print(f"[ftqa] wrote {out_path}")
    return report


def main() -> None:
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["prose", "ftqa", "all"], default="all")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prose-updates", type=int, default=720)
    ap.add_argument("--ftqa-train", type=int, default=160)
    ap.add_argument("--ftqa-valid", type=int, default=60)
    ap.add_argument("--ftqa-epochs", type=int, default=10)
    args = ap.parse_args()

    if args.part in ("prose", "all"):
        run_part_prose(args)
    if args.part in ("ftqa", "all"):
        run_part_ftqa(args)


if __name__ == "__main__":
    main()
