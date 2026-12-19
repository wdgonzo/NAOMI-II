"""Step-4 live ReadingLoop evaluation: ambiguity resolution via continuations, invariance, and abstention."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.encoder import NaomiEncoder  # noqa: E402
from naomi.reader import _sense_space  # noqa: E402
from naomi.reading_loop import ReadingLoop  # noqa: E402


def run_suite(enc: NaomiEncoder, usvs) -> dict:
    scenarios = [
        {
            "id": "saw_her_duck",
            "passage": "They saw her duck.",
            "shared_question": ("Who saw?", "they"),
            "dep_a": ("What animal did they see?", "duck"),
            "dep_b": ("Who ducked?", "her"),
            "cont_a": "The duck swam across the pond.",
            "cont_b": "She crouched down quickly.",
        },
        {
            "id": "watched_her_trip",
            "passage": "I watched her trip.",
            "shared_question": ("Who watched?", "i"),
            "dep_a": ("What trip did i watch?", "trip"),
            "dep_b": ("Who tripped?", "her"),
            "cont_a": "Her long journey took three weeks.",
            "cont_b": "She stumbled near the doorway.",
        },
        {
            "id": "man_with_telescope",
            "passage": "I saw the man with the telescope.",
            "shared_question": ("Who saw?", "i"),
            "dep_a": ("What did the man hold with?", None),
            "dep_b": ("What did I see with?", "telescope"),
            "cont_a": "The man carried a heavy pack.",
            "cont_b": "I looked closely through the lens.",
        },
    ]

    rows = []
    passed = 0
    for sc in scenarios:
        # 1. No continuation
        loop = ReadingLoop(usvs)
        b_pass = enc.propose_readings(sc["passage"], k_trees=4, grammar_filter=True)
        loop.observe(b_pass)
        loop.deliberate()

        q_shared_b = enc.propose_readings(sc["shared_question"][0], k_trees=2, expand_senses=True, max_readings=12)
        q_dep_a_b = enc.propose_readings(sc["dep_a"][0], k_trees=2, expand_senses=True, max_readings=12)
        q_dep_b_b = enc.propose_readings(sc["dep_b"][0], k_trees=2, expand_senses=True, max_readings=12)

        dig0 = loop.evidence_digest()
        ans_shared_nocont = loop.answer(q_shared_b)
        dig1 = loop.evidence_digest()
        ans_dep_a_nocont = loop.answer(q_dep_a_b)
        dig2 = loop.evidence_digest()
        ans_dep_b_nocont = loop.answer(q_dep_b_b)
        dig3 = loop.evidence_digest()
        question_invariant = (dig0 == dig1 == dig2 == dig3)

        # 2. Continuation A
        loop_a = ReadingLoop(usvs)
        loop_a.observe(b_pass)
        loop_a.observe(enc.propose_readings(sc["cont_a"], k_trees=2, expand_senses=True))
        active_a = loop_a.deliberate()
        ans_a_shared = loop_a.answer(q_shared_b)
        ans_a_dep_a = loop_a.answer(q_dep_a_b)
        ans_a_dep_b = loop_a.answer(q_dep_b_b)

        # 3. Continuation B
        loop_b = ReadingLoop(usvs)
        loop_b.observe(b_pass)
        loop_b.observe(enc.propose_readings(sc["cont_b"], k_trees=2, expand_senses=True))
        active_b = loop_b.deliberate()
        ans_b_shared = loop_b.answer(q_shared_b)
        ans_b_dep_a = loop_b.answer(q_dep_a_b)
        ans_b_dep_b = loop_b.answer(q_dep_b_b)

        checks = {
            "question_invariant": question_invariant,
            "shared_answered_no_cont": ans_shared_nocont.stated and ans_shared_nocont.text == sc["shared_question"][1],
            "dep_abstained_no_cont": (not ans_dep_a_nocont.stated) and (not ans_dep_b_nocont.stated),
            "cont_a_favored": (ans_a_dep_a.text == sc["dep_a"][1]) if sc["dep_a"][1] else True,
            "cont_b_favored": (ans_b_dep_b.text == sc["dep_b"][1]) if sc["dep_b"][1] else True,
            "continuations_differ": active_a[0] != active_b[0],
        }
        ok = all(checks.values())
        passed += int(ok)
        rows.append({
            "id": sc["id"],
            "passed": ok,
            "checks": checks,
            "no_cont": {
                "active_count": len(loop.slots[0].active),
                "shared": ans_shared_nocont.text,
                "dep_a": ans_dep_a_nocont.text,
                "dep_b": ans_dep_b_nocont.text,
            },
            "cont_a": {
                "active": active_a[0],
                "shared": ans_a_shared.text,
                "dep_a": ans_a_dep_a.text,
                "dep_b": ans_a_dep_b.text,
            },
            "cont_b": {
                "active": active_b[0],
                "shared": ans_b_shared.text,
                "dep_a": ans_b_dep_a.text,
                "dep_b": ans_b_dep_b.text,
            },
        })
    return {"passed": passed, "n": len(scenarios), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "runs/naomi_encoder/usvs3_best.pt"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    usvs = _sense_space()
    enc = NaomiEncoder.load(args.ckpt, usvs=usvs, grammar_weight=0.25)
    report = run_suite(enc, usvs)
    report["ckpt"] = args.ckpt
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    for r in report["rows"]:
        print(r["id"], r["passed"], r["checks"])


if __name__ == "__main__":
    main()
