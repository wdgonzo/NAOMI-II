> Interpretation correction: see [task audit](THOUGHT_LOOP_TASK_AUDIT.md). These are toy graph-navigation results; the query did not specify the semantic endpoint, and path length is not required reasoning or edit count.

# Thought Loop robustness follow-up — December 14, 2026

Continued the matched-edge checkpoint for 110 seconds (3590 updates) on new generated combinations mixing ordinary, missing-fact, swapped-fact, and unrelated-change examples. No architecture change between the compared checkpoints. Optimizer restarted; this is continued training, not an independent seed replication. Evaluation uses the same fresh 64-case panel (seeds 7000–7063) for both checkpoints, separate from new training seeds starting at 100000 and earlier training seeds.

| Condition | Before | After |
|---|---:|---:|
| facts_on | 61/64 | 59/64 |
| facts_missing | 64/64 | 64/64 |
| fact_target_swapped | 52/64 | 64/64 |
| unrelated_fact_changed | 46/64 | 64/64 |
| heldout_concepts | 54/64 | 47/64 |
| source_graph_off | 1/64 | 7/64 |
| workspace_feedback_off | 39/64 | 47/64 |
| first_import_corrupted | 30/64 | 37/64 |

Answer invariance under irrelevant changes rose from 44/64 to 59/64. This is not 64/64 invariance: the after-model is correct on all changed examples but wrong on five originals. Preserving a wrong answer would not be success.

## What this establishes
The learned editor can use supplied fact relations and improves on the newly trained perturbation families. Removing workspace feedback and replacing its first imported intermediate both reduce correct final answers. The corruption intervention rotates the selected source index to another source after the first import; it changes both the committed node and its source pointer, leaving source memory and query fixed. The injected audit event is included in raw `mean_edits` for this arm; do not interpret that field as pure policy edit count. This is causal sensitivity to state, not proof of faithful logical steps or recovery from corruption.

## Tradeoff and decision
Held-out-concept accuracy regressed by seven examples (54/64 to 47/64), and ordinary accuracy by two. Retain both checkpoints. Do not call the robust checkpoint a universal replacement. The next local question is preserving concept transfer while learning perturbation robustness, followed by longer dependency chains and a capacity-matched single-pass baseline. Two source-graph propagation rounds still precede the edit loop.

These are small controlled graph tasks over real USVS vectors. Supplied fact edges are not automatic full-FactBank retrieval, natural-language reading, or defeasible emotion inference. No test.json evaluation, no Colab run, no prose ROUGE-L claim.

## Files and verification
Raw paired summaries: [before](thought_loop_chains/robust_before.json), [after](thought_loop_chains/robust_after.json), [training](thought_loop_chains/robust_training.json). Checkpoints remain under runs/thought_loop/chains_matched and chains_robust. Seven existing structural/gradient/equivariance tests passed after adding the intervention hook; both checkpoints loaded and completed all eight evaluation arms. The hook is optional and absent during ordinary inference.

Reproduce paired evaluation with train_thought_loop_chains.py --seconds 0 --eval-start 7000 --resume <checkpoint> --out <new directory>. Training used --seconds 110 --seed 29 --mixed-training --train-start 100000 --eval-start 7000 --resume runs/thought_loop/chains_matched/model.pt. Commands run from the repository root with .venv/Scripts/python.exe and the full script path consciousness_transformer/scripts/train_thought_loop_chains.py.
