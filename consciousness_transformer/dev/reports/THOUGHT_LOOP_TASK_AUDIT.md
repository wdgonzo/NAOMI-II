# Audit: what the chain tests actually establish — December 14, 2026

## Correction to earlier interpretation
The generated task is graph navigation over randomly selected USVS labels. STORY and FACT label edge categories; they do not express a real-world causal, ownership, or containment relation. The query contains only the start concept. It contains no requested predicate, answer type, endpoint, or completion condition. The configured chain depth and generated target establish the intended endpoint externally.

Consequently, deleting a final edge does not by itself justify abstention from the visible input. Under a terminal-node task the shorter visible path still has an answer. Under an externally intended extra-hop task it does not. The current query does not distinguish those interpretations. Graph size/distractor topology may provide distributional cues, but that is not a semantic specification of what is being asked. This is a task-specification defect; it does not establish an exact collision between generated train/test records.

Earlier statements about 'required reasoning depth' were too strong. Depth-three failure establishes distribution-shift failure on this generator, not inability to carry out three necessary human-like reasoning steps. Missing-fact abstention scores on this generator must not be presented as a general calibrated missing-knowledge capability. The raw measurements remain valid for their exact task.

## Teacher traces versus necessary computation
The teacher imports intermediate nodes and the target, then selects the target and halts. There are no LINK/BIND/REVISE targets in these chain examples. The final answer is an existing single node, not a newly composed proposition. A direct IMPORT(target), SELECT_ANSWER(0), HALT produces the identical valid output, regardless of graph path length. The audit script verifies this against the actual Workspace engine (3 edits versus the 4-edit depth-two teacher trace). Intermediate imports are an imitation choice, not a demonstrated logical necessity.

Two rounds of source-graph propagation happen before the editor starts, and the controller can globally attend all encoded sources. Multiple graph dependencies can therefore be resolved in parallel before any workspace edit. Conversely, an edit count is not a count of inferential dependencies. The alignment model's success without workspace feedback is evidence that these tasks do not require the intended intermediate workspace mechanism. Do not force more steps merely to make the loop look necessary.

## Preserve what was learned
Source pointers, trainable edits, semantic-vector matching, source permutation equivariance, immutable memory, checkpointing, and targeted interventions work at prototype scale. Additional distractors did not destroy the best two-edge checkpoint. These are useful mechanics results, not proof of factual reasoning, full FactBank benefit, or scalability to prose.

## Replacement specification: semantic goal before depth
Added data/thought_loop/semantic_goal_fixtures.json with an explicit query: which ROOM contains the object? A stated containment relation and an explicit static transitivity assumption define supported answers. Room/object/container distinctions and relation direction are present in the input specification. Moving/time-varying containment and defaults are out of scope, not silently handled by rules.

The same question appears with direct, nested, deeper, missing, restored, shortcut, distractor, changed-target, and wrong-direction evidence. Shorter valid evidence is accepted. Adding a direct fact legitimately removes the need to combine the longer support path. The restored case adds ONLY the missing fact to the same input, without retraining or deleting an unrelated fact. No case prescribes a model edit sequence or minimum iteration count.

The offline validator follows the explicitly declared fixture relation to check gold labels. It is a test-data oracle only; it is not imported by the learned answerer. All nine fixtures validate. This is NOT model accuracy. No model training was run in this audit turn. No architecture or new language-specific answering rules were added.

## Next implementation criterion
Encode the complete semantic query, not just a start vector. Score supported final answers and appropriate abstention; accept any valid derivation and any step count. Keep supporting-evidence checks independent of the learned answerer. Vary direct versus composed support while keeping the task semantics fixed. Measure whether intermediate-state intervention matters, but do not equate dependence on an imposed trace with reasoning. Only after this interface works should a larger curriculum or prose training be used.

Artifacts: scripts/audit_thought_loop_task.py; scripts/validate_thought_loop_fixtures.py; thought_loop_chains/task_audit.json; thought_loop_chains/semantic_fixture_validation.json. These are a small reviewable specification, not a new benchmark score.
