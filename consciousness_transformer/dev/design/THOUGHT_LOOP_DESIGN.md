# THOUGHT LOOP DESIGN — Evolving USVS Meaning Objects Over Memory

**Status:** Method contract updated December 14, 2026; initial learned editor implemented; controlled mechanics smoke tested; semantic reasoning and prose training pending.

## Motivation
The earlier vector-output loops scored 0.000–0.180 ROUGE-L and showed weak memory dependence. The tree-first v6 restored a useful baseline (0.2618 decoded ROUGE-L, 84% wrong-passage abstention), but selecting one stored subtree limits composition across evidence sources. These observations motivate an editable grounded workspace; they do not prove that single-shot prediction or Hungarian matching alone caused failure. Fewer output heads are not themselves an improvement.

Keep Reader, layered Memory, FactBank, and NaomiDecoder/NaomiOrderer. Replace the single-episode answer constraint with learned composition of existing concepts and referents. This is a hypothesis to test against the retained v7 reference, not a demonstrated reasoning capability.

## Implementation contract (2026-12-14)

### Scope and learning signal
The controller learns evidence selection, argument binding, edits, and stopping. It is given the USVS vocabulary, memory structures, and language-neutral edit validity constraints. Controlled tasks supply valid transition supervision; natural-text training supplies final-answer supervision and verified counterfactual pairs. No hand-coded English inference rules enter the model. Earlier failures motivate this experiment but do not isolate Hungarian matching as their sole cause. Head count is not a success metric.

### Workspace, evidence, and answer
Use a bounded editable workspace with stable node/referent IDs; parallel attention may compute proposals, but each iteration commits one edit. Keep an append-only evidence/dependency graph separate from the final answer subtree. Source pointers identify provenance, not entailment. Shared referents and multiple premises use graph links. The decoder receives only the selected answer subtree, never the full evidence workspace. Hypotheses carry tentative/derived/retracted status; source memory is immutable.

### Exact atomic operations
Each operation has explicit typed arguments and counts as one committed edit:
- IMPORT(source_node_id): introduce one grounded node with its immutable source pointer; no implicit subtree import.
- LINK(parent_id, relation_id, child_id): add one typed workspace edge; reject invalid IDs and cycles in the answer-tree view.
- BIND(slot_id, referent_id): assign one existing entity identity to a slot; never regress identity.
- REVISE(target_id, replacement_id): replace one tentative binding or concept selection; retain the old version in the audit log and invalidate dependent conclusions.
- RETRACT(target_id): mark one node/edge inactive and transitively invalidate dependent conclusions; this cascade is bookkeeping, not extra inferred content.
- SELECT_ANSWER(root_id): select an existing valid subtree, excluding evidence-only links.
- HALT / ABSTAIN: terminate with a supported answer view or no answer.

New propositions are composed by these edits; a complete rule application is not silently counted as one node addition. The learned policy chooses edits. Controlled-task validators check argument-bound transitions, without becoming a deployed rule-based answerer. The initial six-step budget is an experiment setting, not a reasoning-depth claim; size it against the actual number of required edits and report both edit count and dependency depth.

### Phase 1: grounded composition, Delta = 0
Select existing concept vectors from question, retrieved story, or FactBank; bind entities by exact referent ID. Use discrete concept selections for committed nodes rather than unconstrained convex averages. Novelty is structural composition. Question content alone is not evidence that its presupposition is true. Do not implement free residual synthesis in Phase 1.

### Phase 2: constrained residual synthesis
Enable only after a demonstrated Phase-1 representational limitation. For anchor b and residual r, constrain ||r|| <= epsilon * sum_j a_j ||v_j|| using a fixed documented epsilon and nonnegative normalized attention weights. Reject near-zero anchors before normalization. Log pre-normalization anchor/residual norms, selected evidence, and protected polarity/scope dimensions. Compare with Delta=0 and memory removal/substitution. A norm cap and source IDs do not prove causal grounding; learned projection provenance also needs inspection.

### Argument-bound defeasible gate
Use explicit premises cares_about(person, animal), knows(person, death(animal)), and an explicitly supplied defeasible rule connecting those arguments to likely_sad(person). Ownership plus death alone does not entail sadness. Missing necessary premises must produce abstention in the controlled gate. Explicit not_sad(person) defeats the default. Preserve the distinction between a stated fact and a defeasible prediction. Include distractor people/animals, swapped roles, unknown awareness, and exceptions. Controlled schemas and gold derivations live in task data, not language-specific model code.

### Training and mechanism validation
Supervise valid intermediate transitions on controlled tasks, allowing multiple valid edit orders. Hold out combinations, referents, and dependency depths; include recovery from imperfect prefixes. FairytaleQA uses final-answer supervision plus independently verified counterfactual pairs. Defer mined silver intermediates until their validity can be checked.

Compare K-step editing to a one-pass baseline that can emit the SAME maximum answer nodes/edges and has the same input/retrieval access. Report parameters, compute, output capacity, and budget; an edit-constrained one-step ablation alone cannot prove reasoning. Also intervene on committed intermediate bindings to test downstream causal dependence.

All development uses controlled suites and valid.json. Historical test inspection cannot be undone; reserve a fresh independent holdout for future capability claims. Wrong-passage swaps test rejection, not targeted counterfactual answer correctness. Keep text, structural/polarity, and USVS metrics separate. Run v7 diagnostics now; v8 is optional only if already runnable, not a prerequisite for the prototype.


### Task-semantics correction (2026-12-14)
The chain diagnostic is only a mechanics probe: it supplied a starting concept without a semantic goal and imposed intermediate import traces. Do not interpret its edge counts as required reasoning steps or its missing-edge labels as general missing-knowledge calibration. Subsequent tasks must supply the requested relation and answer condition in the query, and allow direct or composed supporting evidence. No minimum number of edits is a correctness condition. See dev/reports/THOUGHT_LOOP_TASK_AUDIT.md and the nine semantic-goal fixtures. These fixtures have verified gold labels but no trained-model results yet.


### Semantic-query component implemented (2026-12-14)
`semantic_goal_loop.py` is a separate final-answer-trained recurrent evidence-state prototype for explicit typed queries. It does not impose teacher edit traces and does not replace the arbitrary tree-edit policy. `answer_semantic_goal` materializes grounded single-referent answers. See dev/reports/SEMANTIC_GOAL_LOOP.md for measured performance, failed controls, and remaining text-query/FactBank integration work.
