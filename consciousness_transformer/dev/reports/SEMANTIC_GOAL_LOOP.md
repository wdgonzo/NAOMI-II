# Explicit semantic-query loop — December 14, 2026

## Implemented scope
`src/naomi/semantic_goal_loop.py` adds a recurrent, goal-conditioned evidence-state component. Inputs are typed entity vectors, directed relation vectors, a starting referent index, requested answer-kind vector, and requested relation vector. It is trained only on the final source pointer or abstention label. No intermediate import targets or required edit count appear in its loss. A generic materializer can return the selected grounded referent through the existing Workspace and optional decoder.

This component is NOT the completed arbitrary Thought-Tree editor. It answers single-referent controlled queries; it does not train LINK/BIND/REVISE, parse prose into the query, infer unknown relation semantics, or perform automatic FactBank retrieval. The existing editor remains available and unchanged. Type properties are supplied annotations grounded to actual USVS vectors. Entity identity is an index; names are not memorized by token embeddings.

## Method
A shared GRU updates node states from incoming learned edge messages and the query. A source-pointer/null readout is produced after each update. Learned stop weights mix those answer distributions; final-answer cross entropy plus a small expected-step cost trains them. Inference currently computes all six updates: expected halt step is a mixture statistic, NOT measured early-exit computation. Neither graph closure nor the fixture oracle is called by model inference.

The offline validator constructs final labels under the declared static containment-transitivity task and unique-answer policy. That rule is a fixed training-task assumption, not a runtime rule interpreter or proof that new rules can be learned from FactBank. The requested relation is containment throughout these experiments; non-containment edges are distractors. Requested answer kind varies between room and container. Parsing natural questions and generalizing to other relations remain untested.

## Experiments so far
Initial fixed-eight-node training (1335 updates) passed generated panels but only 5/9 minimal fixtures, unnecessarily abstaining on supported small contexts. Continued training on varied context sizes (1444 updates) corrected this to 9/9. The fixtures were inspected and are development checks, not untouched holdout evidence.

On a fresh same-panel comparison, six updates scored 64/64 mixed, 64/64 complete four-link, 64/64 broken four-link, and 64/64 changed-answer-kind queries. Independently trained one-update model (2800 updates; same parameters/output capacity, less per-example computation) scored 62/64 mixed, 64/64 complete four-link, 34/64 broken four-link, and 64/64 changed-kind. Training seeds and curriculum histories differ; this is not a tightly controlled equal-compute comparison.

The one-update positive result exposed a local-shape shortcut: irrelevant chains were shallower than relevant ones. A fresh stress panel makes irrelevant chains identical in depth and node types. Both models failed complete four-link positives (0/64). Six-update model abstained on all of those positives; mixed accuracy 49/64, versus 48/64 for one-update. Matched-distractor training completed; see the final follow-up below. Do not cite earlier perfect panels alone as evidence of robust reasoning.

## Files and checks
`train_semantic_goal_loop.py` supports final-answer training, resume, varied/matched context, fixed update budgets, and paired evaluation. `semantic_goal_grounding.json` records the kind/relation sense mappings and relation orientation. Three targeted tests pass for probability normalization, final-loss gradients, directional/query sensitivity, empty edges, and checkpoint reload. Eight previously passing editor tests cover the separate editor implementation. Syntax and whitespace checks pass.

Raw experiment records are preserved in semantic_goal_results/ outside ignored runs/. No test.json, external publication, or Colab execution occurred. Reduced-axis checkpoint manifests are saved with results; these are controlled-query artifacts, not drop-in prose models.


## Final matched-distractor follow-up
Continued the varied-context six-update checkpoint for another 110 seconds, seed 53, training seeds starting 12000000; fresh evaluation starts at 13000000. Training paths remain length 1–3. Irrelevant chains now have the same length and node types as the queried chain. This supplies harder examples, not an inference rule or prescribed trajectory.

| Fresh panel | Correct | Supported answers | Unsupported/ambiguous abstentions |
|---|---:|---:|---:|
| Mixed semantic queries | 64/64 | 25/25 | 39/39 |
| Complete four-link paths | 64/64 | 64/64 | — |
| Broken four-link paths | 64/64 | — | 64/64 |
| Changed requested answer kind, same evidence | 64/64 | 24/24 | 40/40 |
| Hand-written development fixtures | 9/9 | 7/7 | 2/2 |
| Same mixed panel, forced one update | 48/64 | 12/25 | 36/39 |

The missing/restored fixture pair now abstains before adding its single missing fact and answers afterward, without weight updates between cases. The fixtures have been inspected during development and are not independent evidence. The generated panels use separate seeds but share a small task grammar; perfect scores are not a broad reasoning claim.

This is useful local evidence that a final-answer-trained recurrent model can answer explicit semantic queries and benefit from repeated updates. It is NOT a claim that any particular number of updates equals a number of thoughts. The learned output mixture concentrates near step six on four-link panels, but all six updates are still computed. Fixed-schema transitivity, annotated types, exact referent indices, and a very small USVS sense vocabulary are supplied constraints. Learned arbitrary answer-tree composition, natural-language query extraction, other relation/rule families, and broad FactBank retrieval remain open.

The independently trained one-update baseline had 2800 updates, versus 2779 total updates for the pre-matched six-update model. It has the same parameterization and output capacity but fewer operations per example, different seeds, and a different curriculum history. The final matched model has additional training; compare it to its own forced-one-update arm, and do not claim a matched-budget advantage over the separately trained baseline.

### Current checkpoint and execution
Preferred controlled-query checkpoint: `runs/thought_loop/semantic_goal_matched_train/model.pt`; preserve its adjacent results.json because it records the reduced USVS axis map. The model is loaded with `SemanticGoalLoop.load(path)`. `answer_semantic_goal` bridges already-encoded queries and supplied sources to a grounded single-node Answer and handles empty memory by abstaining. It does not guess a semantic query from raw text.

The trainer now accepts --device cuda for a future Colab run; CPU was the only device exercised here. Four focused semantic-core tests pass, including empty-memory abstention, in addition to the separate editor suite. No external browser, Colab job, or test.json evaluation was used.

Reproduce final continuation from repository root:
```powershell
.venv/Scripts/python.exe consciousness_transformer/scripts/train_semantic_goal_loop.py --seconds 110 --seed 53 --varied-context --matched-distractors --train-start 12000000 --eval-start 13000000 --resume consciousness_transformer/runs/thought_loop/semantic_goal_varied/model.pt --out consciousness_transformer/runs/thought_loop/semantic_goal_matched_train
```
Raw final record: [semantic_goal_matched_train.json](semantic_goal_results/semantic_goal_matched_train.json). Next broaden semantic task families and validate Reader-to-query extraction; do not report these controlled results as prose comprehension or a completed Thought-Tree generator.

Final checkpoint SHA256: `9e62cff01d6bfbe952618956a53a61ab5273b7c5d573581741097f549ad69f81`. Final continuation optimizer updates: 1289.
