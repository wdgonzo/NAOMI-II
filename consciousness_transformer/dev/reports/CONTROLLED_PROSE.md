# Controlled prose integration

The existing encoder supplies grammatical trees. A learned adapter trained on 174 labeled sentences predicts fact arguments, entity types, and query goals. Explicit teach calls store trees in long-term Memory. Active fact records feed the semantic goal model, which selects a referent for the existing decoder. Corrections identify the replaced record explicitly and preserve its history.

All nine containment fixtures passed in each of three statement forms (27/27), including the held-out inside form with zero training sentence overlap. Both tested question forms appeared in training. The last-fact baseline scores 6/9 per form. Exact semantic fact extraction scored 22/22 per form. Decoded answers matched the expected single referent or abstention in every case.

The first checkpoint passed 4/5 memory checks. The correction failed even with manually specified facts because two paths shared a room. Training on generated shared destinations fixed that case. The updated checkpoint passes all five lifecycle checks without weight changes between interactions. The sequence is abstain, abstain, study, study, kitchen. Memory retains four records, of which three are active. The correction sequence is a development diagnostic.

The scope is controlled containment prose with a small vocabulary, explicit memory writes and replacements, and single-referent answers. Automatic retention decisions, correction language, and compositional answer realization remain untested.

Run `scripts/train_prose_bridge.py` to train the adapter and `scripts/eval_controlled_prose.py --goal-dir consciousness_transformer/runs/thought_loop/semantic_goal_shared` from the repository root with the workspace Python environment. See CONTROLLED_PROSE_RESULTS.json and CONTROLLED_PROSE_BEFORE_SHARED.json for the measured runs.
