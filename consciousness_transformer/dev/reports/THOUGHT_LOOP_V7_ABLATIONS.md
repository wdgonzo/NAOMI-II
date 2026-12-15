# v7 validation mechanism ablations â€” December 14, 2026

Status: all four arms completed successfully.

## Protocol
Evaluation only: no training, no test.json evaluation. Seed 123 samples 100 validation questions without replacement; the same sample and 30 deterministic wrong-passage substitutions are used in every arm. This is a small diagnostic, not a significance-tested full-validation result. Wrong passages are not verified unanswerable and are not targeted fact-edit counterfactuals.

Checkpoint usvs3_best.pt is byte-identical to usvs3_best_v7_ep10.pt (SHA256 3dfca9ae6616c98126d597a1112d1601bc10e3ae25e32a1e953d9ee5e77daa37). Cached reader, deterministic decoder/orderer, CPU, four Torch threads, abstain threshold 0.5. Local environment: Python 3.13, Torch 2.15.0+cpu. WordNet availability verified. Existing user edits were preserved.

One-step intervention overrides every network forward, including any retrieval rerun; Mind.ask(max_hops) currently discards its parameter, so passing that argument would not constitute an ablation. Bridges OFF removes REF/CONCEPT/COREF edges and recomputes degree normalization, preserving NEXT/PREV temporal edges. Thus it includes the normalization effect of graph removal. Facts ON means ordinary learned retrieval access, not forced fact injection. These are inference-time interventions on a frozen checkpoint, not retrained capacity-matched models.

Command template (repository root):

```powershell
.venv/Scripts/python.exe consciousness_transformer/scripts/eval_naomi_mind.py --split valid --max-rows 100 --sample-seed 123 --neg-check 30 --with-decoder --out consciousness_transformer/runs/naomi_mind/ablation_valid_baseline.json
```

Other arms append --steps 1, --no-bridges, or --fact-bank none and use distinct output names. Seeded sampling replaces the evaluator's old first-N behavior. Negative passages are sorted before seeded selection for cross-process reproducibility. USVS scoring is not enabled in this lightweight mechanism run.

## Results
| Arm | ROUGE-L | Token F1 | Coverage | Wrong-passage abstention | Mean steps/forward | Positive forwards |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.2601 | 0.2869 | 95.00% | 90.00% | 5.0 | 100 |
| one_step | 0.2308 | 0.2534 | 96.00% | 90.00% | 1.0 | 100 |
| no_bridges | 0.2210 | 0.2469 | 97.00% | 86.67% | 5.0 | 109 |
| no_facts | 0.2601 | 0.2869 | 95.00% | 90.00% | 5.0 | 100 |

All four arms passed the empty-memory abstention check. Raw summaries with provenance are preserved in [thought_loop_v7_ablation_results](thought_loop_v7_ablation_results/), outside ignored runs/.

## Interpretation
- One step loses 0.0293 ROUGE-L relative to baseline. Repeated updates help this frozen checkpoint on the sample; this does not prove logical multi-hop reasoning or compare retrained capacity-matched architectures.
- Bridge removal loses 0.0391 ROUGE-L and one of 30 negative abstentions. Nine extra positive forward calls indicate changed retrieval behavior, so this measures the total intervention effect, including retrieval and normalization.
- FactBank OFF matches the baseline aggregate metrics. Baseline made exactly 100 positive forwards for 100 questions, with no second-pass retrieval forwards. This sample does not demonstrate a useful contribution from factual retrieval; it does not show that facts are intrinsically useless. Per-item answer identity was not recorded, so aggregate equality is not asserted as exact output identity.
- Every arm other than forced-one-step averaged five steps per positive forward. This sample provides no evidence of adaptive variation in stopping.
- The 90% baseline wrong-passage abstention does not reproduce the old 0% anomaly on this validation sample. Historical thresholds/settings remain unresolved; this run does not retroactively explain that artifact.

## Decision
Proceed with the bounded Phase-1 Thought Loop experiment. Preserve v7 as a reproducible reference; retain repeated updates and cross-source connectivity as mechanisms worth comparing. Treat useful factual retrieval as an open problem. Do not claim targeted fact-edit counterfactual correctness from wrong-passage substitutions.

## Checks and limits
Evaluator compiles; git diff --check passes; all four real evaluation runs completed. No Thought Loop model code or training was added. Existing unrelated working changes were preserved. Small sampled validation results have no confidence intervals; no fresh test evaluation was performed. Full USVS scoring, targeted fact edits, fresh holdout evaluation, and capacity-matched prototype training remain future work.
