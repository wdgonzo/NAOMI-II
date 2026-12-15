> Interpretation correction: see [task audit](THOUGHT_LOOP_TASK_AUDIT.md). These are toy graph-navigation results; the query did not specify the semantic endpoint, and path length is not required reasoning or edit count.

# Thought Loop: controlled USVS fact-chain gate — December 14, 2026

## Result
The editor learns a narrow fact-dependent graph task on CPU. This is not FairytaleQA comprehension, emotion/defeasible inference, or automatic full-FactBank retrieval. All reported denominators are 64.

| Matched-edge seed-23 condition | Correct | Accuracy |
|---|---:|---:|
| facts_on | 57/64 | 89.06% |
| facts_missing | 64/64 | 100.00% |
| fact_target_swapped | 54/64 | 84.38% |
| unrelated_fact_changed | 47/64 | 73.44% |
| source_graph_off | 4/64 | 6.25% |
| workspace_feedback_off | 35/64 | 54.69% |
| heldout_concepts | 56/64 | 87.50% |

Missing-fact correctness means abstention. Unrelated-fact answer invariance is only 43/64 (67.19%); correctness after that edit is 47/64. Correctness and invariance are distinct: an unchanged wrong answer counts as invariant. Fact-target swaps changed 57/64 outputs, but only 54/64 were correct for the new target. Random selection among six candidates is 1/6; it is a minimal baseline, not a trained one-pass competitor.

## What was learned and given
The question supplies a starting concept, not the answer. Inputs have six shuffled nodes, a relevant STORY -> FACT path, and a distractor path. Gold traces teach IMPORT(intermediate), IMPORT(target), SELECT_ANSWER(target), HALT; missing required fact teaches ABSTAIN. Edits are chosen by the neural controller. Dataset construction computes gold; deployed model code has no path-solving rule. USVS coordinates are real: 96 seeded senses, 64 for training combinations and 32 held-out concepts. Coordinates that are zero across all 96 are omitted without mixing axes. Full axis/sense manifests accompany the raw results.

Source conditioning uses two bidirectional graph-message rounds, then the recurrent editor consumes its current workspace on each edit. Therefore results establish useful source structure and workspace feedback, not a proof that every logical hop occurs as a separate edit. Mean positive rollout is four edits. Capacity-matched single-pass training and longer dependency-depth transfer remain open.

## Controls and limitations
The first seed-17 run had fewer source edges in missing-fact examples; that was an avoidable shortcut. The follow-up moves that fact edge to an irrelevant argument so total node/edge counts match. Training and evaluation combinations are generated with separate seed ranges. The held-out-concept panel is separate from the training sense pool. Negative examples are from one graph family; passing does not prove general missing-premise detection. Swapped and unrelated edges alter graph topology and remain a harder distribution shift. The unrelated change is irrelevant under the directed two-edge task definition, although bidirectional model messages can still transmit it. This explains what the intervention tests, not an excuse for its failure.

Both CPU runs used 110-second training budgets (3490 updates for seed 17, 2803 for seed 23), width 48, AdamW 0.001, and two CPU threads. They are different-seed/different-negative-design experiments, not controlled seed replications. No confidence interval or broad benchmark claim is made. No test.json access or Colab run.

## Reproduce the matched protocol
```powershell
.venv/Scripts/python.exe consciousness_transformer/scripts/train_thought_loop_chains.py --seconds 110 --seed 23 --out consciousness_transformer/runs/thought_loop/chains_matched
```
Wall-time budgets yield different update counts across machines. Raw results: [matched_results.json](thought_loop_chains/matched_results.json); earlier confounded run: [initial_results.json](thought_loop_chains/initial_results.json). Checkpoints are saved locally under the corresponding runs directories. Their reduced-axis inputs require the recorded axis map; they are controlled-task checkpoints, not drop-in full-USVS prose models.

## Integration and next work
`answer_from_memory` now exposes existing FactBank top-k retrieval once per question, then supplies episodic and factual trees to the editor with provenance. The controlled test supplies required facts directly; useful automatic retrieval remains unmeasured. Seven structural/gradient/equivariance tests pass. Next: reduce sensitivity to irrelevant facts, test explicit intermediate-state interventions and longer chains, and evaluate a capacity-matched baseline before attributing gains to iterative reasoning. Broader argument-bound defeasible tasks and prose final-answer training remain pending.
