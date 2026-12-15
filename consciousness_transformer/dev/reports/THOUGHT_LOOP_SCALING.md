> Interpretation correction: see [task audit](THOUGHT_LOOP_TASK_AUDIT.md). These are toy graph-navigation results; the query did not specify the semantic endpoint, and path length is not required reasoning or edit count.

# Thought Loop: concept transfer and scaling checks — December 14, 2026

## Change
Optional `anchor_alignment` adds raw USVS query-to-source cosine similarity through a learned scalar-to-hidden projection before source graph propagation. It preserves language-neutral matching for newly supplied concepts without implementing a rule for which relation to follow. Ordered query encoding, two source graph rounds, and the edit controller remain. The option defaults OFF so prior checkpoints load unchanged; both trainers expose it.

Trained from scratch with seed 31 for 110 seconds (2050 updates), mixed perturbations, training seeds starting 200000. Evaluation uses fresh seeds 8500–8563. This is not a matched-seed architecture ablation; comparisons establish checkpoint behavior, not a statistically isolated causal training improvement.

## Same-panel comparison (correct / 64)
| Condition | Earlier matched | Earlier robust | Alignment enabled |
|---|---:|---:|---:|
| facts_on | 60 | 59 | 64 |
| facts_missing | 64 | 64 | 64 |
| fact_target_swapped | 56 | 64 | 64 |
| unrelated_fact_changed | 46 | 64 | 64 |
| heldout_concepts | 56 | 56 | 64 |
| heldout_missing | 64 | 64 | 64 |
| heldout_swapped | 58 | 64 | 64 |
| workspace_feedback_off | 44 | 51 | 64 |

The alignment model gets 64/64 across ordinary two-relation tasks, unfamiliar concepts, swapped facts, and missing facts. Missing-fact correctness means abstention. However, workspace feedback OFF also achieves 64/64; corrupting the first import leaves 63/64 correct. The two-round source encoder can solve this task without relying on intermediate edit feedback. The perfect result therefore does NOT establish iterative reasoning.

## Context and depth stress (no further training)
| Condition | Six nodes, depth 2 | Eighteen nodes, depth 2 | Eight nodes, depth 3 |
|---|---:|---:|---:|
| facts_on | 64/64 | 64/64 | 27/64 |
| facts_missing | 64/64 | 64/64 | 0/64 |
| fact_target_swapped | 64/64 | 62/64 | 59/64 |
| unrelated_fact_changed | 64/64 | 64/64 | 44/64 |
| heldout_concepts | 64/64 | 64/64 | 26/64 |
| heldout_missing | 64/64 | 64/64 | 0/64 |
| workspace_feedback_off | 64/64 | 64/64 | 28/64 |

Larger contexts add four disconnected distractor chains. Depth three adds one relation to each relevant/distractor path. Node selection and layouts necessarily differ between stress panels, so this is not a paired single-variable score difference. The model has a sufficient edit budget (8) but still emits four ordinary policy edits at depth three; trace targets for that depth require five. It answers all missing-fact cases at depth three incorrectly. Strong performance on redirected depth-three facts (59/64) does not overcome the ordinary and missing-premise failures; it may reflect local structural cues.

## Interpretation and next gate
Infrastructure and bounded-context behavior are improving. General depth-dependent computation is not proven. Next train variable-length derivations with missing premises at different depths, then evaluate longer unseen paths and a capacity-matched single-pass baseline. Do not merely increase the inference edit cap or add graph rounds and call that learned looping. FactBank expansion can supply more knowledge but cannot repair a controller that stops after a fixed pattern or answers without complete support.

These tests supply typed fact edges directly. They are not automatic FactBank retrieval or natural-language comprehension. Held-out concept vectors and zero-axis selection are defined using the recorded 96-sense bank; the raw-similarity feature gives an exact starting-concept match in this suite. Paraphrased/noisy query grounding remains untested. No test.json evaluation or Colab run.

## Verification and artifacts
Eight structural/gradient/equivariance/checkpoint tests pass; syntax and diff checks pass. Original checkpoints are retained. Raw manifests/results are in thought_loop_chains/{chains_anchor,matched_fresh,robust_fresh,anchor_context18,anchor_depth3}.json. The original depth-three raw `task` string says two-edge; its `chain_depth: 3` and this report are authoritative. The script label is corrected for future runs.

Reproduce training using train_thought_loop_chains.py --seconds 110 --seed 31 --anchor-alignment --mixed-training --train-start 200000 --eval-start 8500. For stress evaluation, use --seconds 0 --resume <chains_anchor/model.pt> --eval-start 8500 plus --extra-chains 4 or --chain-depth 3. Use separate output directories. Reduced-axis checkpoints are controlled-task artifacts, not drop-in full-USVS prose models.
