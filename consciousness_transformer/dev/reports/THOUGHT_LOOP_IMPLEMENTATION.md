> Follow-up: source-graph conditioning and fact-chain testing are now implemented. See [THOUGHT_LOOP_CHAIN_GATE.md](THOUGHT_LOOP_CHAIN_GATE.md); older limitations below are historical where superseded.

# Phase-1 Thought Loop implementation â€” December 14, 2026

## Implemented
`src/naomi/thought_loop.py` contains a learned recurrent edit controller and bounded workspace. It supports IMPORT, LINK, BIND, REVISE, RETRACT, SELECT_ANSWER, HALT and ABSTAIN. Exact source pointers survive output assembly; edits have audit snapshots; source trees are immutable. The final answer subtree is separate from workspace evidence. Delta is zero. `encode_context` accepts existing Reader/Memory/FactBank trees; `answer_from_trees` invokes the existing decoder. No inference rules are encoded in the controller.

`train_thought_loop.py` trains verified JSONL edit traces on CPU or GPU and selects checkpoints by validation trace loss. It does not silently invent intermediate labels from FairytaleQA answers. `train_thought_loop_smoke.py` is a deliberately isolated synthetic-vector mechanics experiment, not semantic or reading-comprehension training.

## Local verification
Four unit tests pass: cross-source assembly/cycle rejection, source immutability, binding invalidation on retraction, question-only grounding rejection, and gradient flow (some assertions share tests). Python compilation and CLI help pass.

110-second CPU training: 2057 optimizer updates; exact ordered two-node tree assembly 32/32 on a training panel, 14/32 (43.75%) on fresh random-vector examples, versus 1/30 random ordered-pair chance. Query explicitly specifies both requested concepts. This tests learned pointer/edit mechanics, NOT reasoning, USVS semantics, FactBank usefulness, or ROUGE-L. The train/generalization gap is substantial. Checkpoint: runs/thought_loop/mechanics.pt (32 input dimensions; deliberately incompatible with full USVS).

## Important unfinished capability work
This is a first implementation, not a trained replacement for v7. The initial controller pools source vectors without encoding all source-tree edges or argument roles; name referents are preserved by pointers but not yet provided with rich relational identity matching. Full source-graph conditioning must be added before claiming causal/binding comprehension. The adapter accepts supplied facts; automatic learned FactBank retrieval is not integrated. Verified defeasible-chain training data, alternate valid trace handling, on-policy recovery, final-answer-only FairytaleQA training, a capacity-matched one-pass baseline, and targeted counterfactual gates are not yet implemented. No FairytaleQA Thought Loop score exists. No test.json evaluation or Colab run occurred.

Do not interpret 43.75% synthetic exact assembly as 0.4375 FairytaleQA ROUGE-L. A 0.50 reading-comprehension target is an aspirational experiment outcome, not a prerequisite for moving a sound experiment to GPU.


## Source-graph follow-up (December 14)
Added bidirectional relation-aware source propagation and ordered question encoding, plus a workspace-feedback intervention. Source permutation equivariance and graph-gradient tests bring the unit suite to seven passing tests. `answer_from_memory` accepts the existing FactBank retriever and supplies top-k factual trees once per question; learned per-edit retrieval is still pending.

The new `train_thought_loop_chains.py` uses actual USVS vectors (96 sampled senses, zero-only axes omitted and recorded). Training uses 64 senses; a held-out-concept panel uses the other 32. Query specifies only the starting concept; shuffled sources contain a relevant two-edge path and a distractor path. The second edge supplies the answer-bearing fact. These are controlled typed graphs, not parsed prose or full FactBank retrieval. Gold edit traces import an intermediate and answer node, select the answer, and halt. The input encoder itself performs two graph propagation rounds, so success does not prove dependency depth is implemented entirely through edit iterations.

Initial seed-17 run: 59/64 correct, 53/64 after changing the fact target, 56/64 held-out concepts; source graph OFF 11/64; workspace feedback OFF 35/64. Missing fact: 64/64 abstentions, but those examples had fewer edges, a detected shortcut. Do not use that result as clean evidence of missing-premise understanding. Follow-up uses identical edge counts for present/absent facts and tests irrelevant changes. Results are single-run panels of 64 and not independent benchmark claims.
