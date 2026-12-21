"""UnifiedThoughtLoop scientific gate:
1) Matched-distractor variable-depth argument-bound defeasible reasoning:
   cares_about(P, pet) & knows(P, died(pet)) [via depth 1-3 witness chain] => sad(P),
   unless defeated by not_sad(P). Distractor person has IDENTICAL depth/node counts
   (and in 'distractor_defeated', distractor carries not_sad while target is valid).
2) Matched-capacity 1-step baseline (independently trained with steps=1, same budget).
3) Intermediate recurrent state intervention check + mean expected halt step.
4) Multi-reading ReadingLoop + UnifiedThoughtLoop USVS agreement & abstention check.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.encoder import ReadingBundle, USVSReading  # noqa: E402
from naomi.reader import _sense_space  # noqa: E402
from naomi.reading_loop import ReadingLoop  # noqa: E402
from naomi.thought_loop import UnifiedThoughtLoop, encode_context  # noqa: E402
from naomi.types import KIND_NAME, Node, REL_ROOT, Tree  # noqa: E402


def _usvs_vec(usvs, sid: str) -> torch.Tensor:
    v = usvs.sense_dense(sid)
    if v is None:
        return torch.zeros(len(usvs.axes), dtype=torch.float32)
    t = torch.tensor(v, dtype=torch.float32)
    n = float(torch.linalg.norm(t))
    return (t / n) if n > 1e-8 else t


def _build_matched_defeasible_case(
    usvs,
    seed: int,
    *,
    force_mode: Optional[str] = None,
    chain_depth: Optional[int] = None,
):
    """Symmetric 2-person / 2-pet / multi-hop witness graph with matched node/edge counts."""
    rng = random.Random(seed)
    depth = chain_depth or rng.randint(1, 3)
    mode = force_mode or rng.choice([
        "supported",
        "distractor_defeated",
        "defeated",
        "swapped_pet",
        "broken_awareness",
        "missing_cares",
    ])

    people = ["alice", "bob", "clara", "david"]
    wits = ["w1", "w2", "w3", "w4", "w5", "w6"]
    pets = ["dog", "cat"]
    rng.shuffle(people)
    rng.shuffle(pets)
    p_a, p_b = people[0], people[1]
    pet_a, pet_b = pets[0], pets[1]

    s_cares = "care.v.02"
    s_knows = "know.v.01"
    s_told = "tell.v.01"
    s_saw = "see.v.01"
    s_died = "die.v.01"
    s_sad = "sad.a.01"
    s_not = "fn.en.not.1"
    s_person = "person.n.01"
    s_animal = "animal.n.01"
    s_who = "fn.en.who.1"

    def mf(prov: str, rtok: str, rsid: str, subs: List[Tuple[str, str, Optional[str], str]], neg: bool = False):
        r = Node(REL_ROOT, rtok, 0, rtok, "VERB", senses=[rsid])
        ti = 1
        for rel, tok, sid, kind in subs:
            ch = Node(rel, tok, ti, tok, "PROPN" if kind == KIND_NAME else "NOUN",
                      kind=kind, senses=[] if kind == KIND_NAME else [sid])
            r.children.append(ch)
            ti += 1
        if neg:
            r.children.append(Node("MODIFICATION", "not", ti, "not", "PART", senses=[s_not]))
        return prov, Tree("", r)

    facts = []

    # Both persons have matching cares/witness chains of identical depth
    # Chain for P about X: death(X) -> witness_0 saw death(X) -> witness_k told P about death(X) [depth hops]
    def add_person_chain(tag: str, p_care: Optional[str], pet_care: str, p_know: str, pet_died: str, break_link: bool = False):
        if p_care is not None:
            facts.append(mf(f"{tag}_care", "cares", s_cares, [
                ("SUBJECT", p_care, None, KIND_NAME),
                ("OBJECT", pet_care, f"{pet_care}.n.01", KIND_NAME),
            ]))
        else:
            # Dummy unrelated care so node count matches
            facts.append(mf(f"{tag}_care", "cares", s_cares, [
                ("SUBJECT", people[2], None, KIND_NAME),
                ("OBJECT", pet_care, f"{pet_care}.n.01", KIND_NAME),
            ]))

        # Witness chain of `depth` hops carrying knowledge of pet_died -> p_know
        death_node = f"ev_{tag}"
        facts.append(mf(f"{tag}_died", "died", s_died, [
            ("SUBJECT", pet_died, f"{pet_died}.n.01", KIND_NAME),
            ("OBJECT", death_node, None, KIND_NAME),
        ]))
        cur_holder = f"w_{tag}_0"
        facts.append(mf(f"{tag}_saw", "saw", s_saw, [
            ("SUBJECT", cur_holder, None, KIND_NAME),
            ("OBJECT", death_node, None, KIND_NAME),
        ]))
        for hop in range(1, depth):
            nxt = f"w_{tag}_{hop}"
            facts.append(mf(f"{tag}_tel_{hop}", "told", s_told, [
                ("SUBJECT", cur_holder, None, KIND_NAME),
                ("INDIRECT_OBJECT", nxt, None, KIND_NAME),
                ("OBJECT", death_node, None, KIND_NAME),
            ]))
            cur_holder = nxt
        final_recip = people[3] if break_link else p_know
        facts.append(mf(f"{tag}_kno", "knows", s_knows, [
            ("SUBJECT", final_recip, None, KIND_NAME),
            ("INDIRECT_OBJECT", cur_holder, None, KIND_NAME),
            ("OBJECT", death_node, None, KIND_NAME),
        ]))

    if mode == "supported":
        add_person_chain("a", p_a, pet_a, p_a, pet_a, break_link=False)
        add_person_chain("b", p_b, pet_b, p_b, pet_b, break_link=True)   # distractor incomplete
    elif mode == "distractor_defeated":
        add_person_chain("a", p_a, pet_a, p_a, pet_a, break_link=False)
        add_person_chain("b", p_b, pet_b, p_b, pet_b, break_link=False)
        # Defeat ONLY distractor p_b so 'not' is present in graph while p_a remains valid!
        facts.append(mf("defeat_b", "sad", s_sad, [("SUBJECT", p_b, None, KIND_NAME)], neg=True))
    elif mode == "defeated":
        add_person_chain("a", p_a, pet_a, p_a, pet_a, break_link=False)
        add_person_chain("b", p_b, pet_b, p_b, pet_b, break_link=True)
        facts.append(mf("defeat_a", "sad", s_sad, [("SUBJECT", p_a, None, KIND_NAME)], neg=True))
    elif mode == "swapped_pet":
        # p_a cares about pet_a, knows pet_b died (wrong pet!); p_b broken
        add_person_chain("a", p_a, pet_a, p_a, pet_b, break_link=False)
        add_person_chain("b", p_b, pet_b, p_b, pet_a, break_link=True)
    elif mode == "broken_awareness":
        add_person_chain("a", p_a, pet_a, p_a, pet_a, break_link=True)
        add_person_chain("b", p_b, pet_b, p_b, pet_b, break_link=True)
    elif mode == "missing_cares":
        add_person_chain("a", None, pet_a, p_a, pet_a, break_link=False)
        add_person_chain("b", p_b, pet_b, p_b, pet_b, break_link=True)

    rng.shuffle(facts)

    # Question: "Who is sad?"
    q_root = Node(REL_ROOT, "sad", 0, "sad", "ADJ", senses=[s_sad])
    q_who = Node("SUBJECT", "who", 1, "who", "PRON", senses=[s_who])
    q_root.children = [q_who]
    q_tree = Tree("", q_root)

    srcs, vecs, qv = encode_context(facts, q_tree, usvs)
    p_vec = _usvs_vec(usvs, s_person)
    a_vec = _usvs_vec(usvs, s_animal)
    ev_vec = _usvs_vec(usvs, "event.n.01")
    for idx_s, s in enumerate(srcs):
        if s.evidence and torch.linalg.norm(vecs[idx_s]) < 1e-6:
            ref = str(s.referent or "")
            if ref in pets:
                vecs[idx_s] = _usvs_vec(usvs, f"{ref}.n.01")
            elif ref.startswith("ev_"):
                vecs[idx_s] = ev_vec
            else:
                vecs[idx_s] = p_vec

    supported = mode in ("supported", "distractor_defeated")
    targets = [idx_s for idx_s, s in enumerate(srcs) if s.evidence and s.referent == p_a] if supported else [len(srcs)]
    return srcs, vecs, qv, p_vec, targets, mode


def train_and_eval(usvs, *, steps: int, updates: int, seed: int = 29, width: int = 48, train_pool=None, eval_pools=None):
    torch.manual_seed(seed)
    unk_ax = usvs._axis_index.get("UNKNOWN") if hasattr(usvs, "_axis_index") else None
    rels = ["SUBJECT", "OBJECT", "INDIRECT_OBJECT", "MODIFICATION", "DESCRIPTION"]
    model = UnifiedThoughtLoop(len(usvs.axes), rels, width=width, max_steps=steps, unk_ax=unk_ax)
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    pos_modes = ("supported", "distractor_defeated")
    neg_modes = ("swapped_pet", "defeated", "swapped_pet", "broken_awareness", "missing_cares")
    if train_pool is None:
        pool_size = min(updates * 4, 240)
        train_pool = [
            _build_matched_defeasible_case(
                usvs, 10000 + idx,
                force_mode=(pos_modes[idx % 2] if (idx % 2 == 0) else neg_modes[idx % len(neg_modes)]),
            )
            for idx in range(pool_size)
        ]
    pool_size = len(train_pool)

    for step in range(updates):
        opt.zero_grad()
        losses = []
        for k in range(4):
            srcs, vecs, qv, gvec, tgts, _m = train_pool[(step * 4 + k) % pool_size]
            losses.append(model.loss(srcs, vecs, qv, target_root=tgts, goal_vec=gvec))
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 100 == 0 or step == updates - 1:
            print(f"[steps={steps}] upd {step + 1}/{updates} loss={loss.item():.4f}", flush=True)

    model.eval()
    modes = [
        "supported",
        "distractor_defeated",
        "defeated",
        "swapped_pet",
        "broken_awareness",
        "missing_cares",
    ]
    if eval_pools is None:
        eval_pools = {
            None: {md: [_build_matched_defeasible_case(usvs, 80000 + k, force_mode=md) for k in range(24)] for md in modes},
            4: {md: [_build_matched_defeasible_case(usvs, 80000 + k, force_mode=md, chain_depth=4) for k in range(24)] for md in modes},
        }

    def evaluate(eval_steps: Optional[int] = None, intervention=None, depth_override: Optional[int] = None):
        pool_map = eval_pools[depth_override]
        per_mode = {}
        halt_steps = []
        for md in modes:
            hits = 0
            rows_md = pool_map[md]
            for srcs, vecs, qv, gvec, tgts, _ in rows_md:
                choice, _kids, ws, tr = model.predict(
                    srcs, vecs, qv, goal_vec=gvec, steps=eval_steps, state_intervention=intervention
                )
                hw = tr["halt_weights"]
                halt_steps.append(sum((i + 1) * w for i, w in enumerate(hw)))
                pred_abstain = ws.abstained or ws.answer_tree() is None
                if tgts == [len(srcs)]:
                    ok = pred_abstain
                else:
                    ok = (not pred_abstain) and (choice in tgts or srcs[choice].referent == srcs[tgts[0]].referent)
                hits += int(ok)
            per_mode[md] = round(hits / len(rows_md), 4)
        return {
            "per_mode": per_mode,
            "mean": round(sum(per_mode.values()) / len(per_mode), 4),
            "mean_expected_halt_step": round(sum(halt_steps) / max(1, len(halt_steps)), 3),
        }

    return model, evaluate, train_pool, eval_pools


def verify_reading_loop_integration(usvs) -> dict:
    """Verify ReadingLoop.reason_with abstains on ambiguous USVS disagreement and answers once resolved."""
    duck_n = Tree("", Node(REL_ROOT, "duck", 0, "duck", "NOUN", senses=["duck.n.01"]))
    duck_v = Tree("", Node(REL_ROOT, "duck", 0, "duck", "VERB", senses=["duck.v.01"]))
    p_bundle = ReadingBundle(
        sentence="duck",
        readings=[
            USVSReading(tree=duck_n, canonical_key=(0,)),
            USVSReading(tree=duck_v, canonical_key=(1,)),
        ],
    )
    q_bundle = ReadingBundle(
        sentence="who",
        readings=[USVSReading(tree=Tree("", Node(REL_ROOT, "what", 0, "what", "PRON", senses=["fn.en.what.1"])), canonical_key=(0,))],
    )
    unk_ax = usvs._axis_index.get("UNKNOWN") if hasattr(usvs, "_axis_index") else None

    class _PassThroughLoop(UnifiedThoughtLoop):
        @torch.no_grad()
        def predict(self, sources, vectors, q_vectors, **kw):
            ws = self.materialize(sources, 0)
            return 0, [], ws, {}

    reasoner = _PassThroughLoop(len(usvs.axes), ["OBJECT"], width=16, max_steps=2, unk_ax=unk_ax)
    loop = ReadingLoop(usvs=usvs)
    loop.observe(p_bundle)
    amb_ans = loop.reason_with(reasoner, q_bundle)
    loop.slots[0].active = [0]
    res_ans = loop.reason_with(reasoner, q_bundle)
    return {
        "ambiguous_abstained": (not amb_ans.stated),
        "resolved_answered": bool(res_ans.stated and res_ans.text == "duck" and res_ans.support.source == "thought_loop"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=450)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--out", type=Path, default=ROOT / "dev/reports/unified_thought_loop_gate.json")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(2)
    usvs = _sense_space()

    m_multi, eval_multi, t_pool, e_pools = train_and_eval(usvs, steps=args.steps, updates=args.updates, seed=29, width=args.width)
    _m_one, eval_one, _, _ = train_and_eval(usvs, steps=1, updates=args.updates, seed=29, width=args.width, train_pool=t_pool, eval_pools=e_pools)

    multi_res = eval_multi()
    depth4_res = eval_multi(depth_override=4)
    one_trained_res = eval_one()
    intervened_res = eval_multi(
        intervention=lambda step_i, st, _s: st * 0.0 - 2.0 if step_i in (1, 2) else st
    )
    rl_res = verify_reading_loop_integration(usvs)

    report = {
        "scope": "Matched-distractor multi-hop argument-bound defeasible gate (UnifiedThoughtLoop + ReadingLoop)",
        "updates": args.updates,
        "steps": args.steps,
        "multi_step_trained": multi_res,
        "unseen_depth4": depth4_res,
        "one_step_trained_baseline": one_trained_res,
        "intermediate_state_zeroed_steps12": intervened_res,
        "reading_loop_integration": rl_res,
        "seconds": round(time.time() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
