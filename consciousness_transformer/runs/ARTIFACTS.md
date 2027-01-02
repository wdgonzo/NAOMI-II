# runs/ — artifact index

Written during the 2026-11 integration cleanup. Lists every artifact force-added
to `integration-2026-11` that a future agent would otherwise have to go hunting
for on a side branch. For the branches these came from and their verdicts, see
`BRANCHES.md` at repo root. For the encoder's full result history, see
`RESEARCH_NOTES.md`'s dated entries (search for "gold v6", "seed 0"/"seed 1").

## The mind (2026-12-26)

- **`runs/thinker_2026-12-26/best.pt`** (18 MB, half-size numbers): the mind that writes its own trees, trial 8. Talk to it:
  `PYTHONPATH=src:scripts python scripts/train_thinker.py --talk runs/thinker_2026-12-26/best.pt "Tom has a red ball." "Who has the ball?"`.
  Fixed test 42 of 100 pairs. `score.json`, `train.log` beside it. It speaks through `runs/decoder_2026-12-25/best.pt`.

## THE reference encoder checkpoints

- **`runs/arms/v6_all_hard_seed0.pt`** (6.4MB) — **THE reference encoder.**
  Trained by `scripts/train_encoder.py` on `encoder_gold_v6.jsonl.gz` +
  `hard_gold_train.jsonl` (1:9 mix), seed 0, 12K-step cap, keep-best (step
  11,000). Rank-1 edge-F1 **0.708** (P 0.739 / R 0.680) on the 94-sentence
  v6 holdout vs POS-cheat baseline 0.288 and random 0.000; clause-count
  recall 0.901. Weak families: `speaker_prime`, `quantity`.
  Load: `torch.load("runs/arms/v6_all_hard_seed0.pt", map_location="cpu",
  weights_only=False)` → dict with `model_state`, `pos_vocab`, `role_vocab`,
  `d_axes`, `hash_buckets`, `d_model`, `config`, `loss_curve`, `metrics`,
  `random_baseline_test`. Build the model from `config` + vocabs, then
  `model.load_state_dict(ckpt["model_state"])`. Full writeup:
  `dev/reports/ENCODER_V6_SEED0.md`.
- **`runs/arms/v6_all_hard_seed0.pt.curve.tsv`** — per-step dev-loss curve
  for the run above (used to confirm step 11,000 was the keep-best point).
- **`runs/arms/v6_all_hard_seed0.log`** — full stdout of the training run.
- **`runs/arms/v6_all_hard_seed1.pt`** (6.4MB) — second-seed checkpoint,
  same recipe, seed 1, keep-best step 11,500. Rank-1 edge-F1 **0.677** on
  its own v6 holdout (cheat floor 0.288). Use for cross-seed variance, not
  as the reference. Same load procedure. Writeup:
  `dev/reports/ENCODER_V6_SEED1.md`.
- **`runs/arms/v6_all_hard_seed1.pt.curve.tsv`**, **`.log`** — curve/log for seed 1.

  `.pt.last.pt` duplicates (identical weights, last-step instead of
  keep-best) were dropped for both seeds — use the `.pt` file.

## Gold (teacher-built candidate-lattice training/eval data)

- **`runs/encoder_gold_v6.jsonl.gz`** (17MB) — the v6 teacher gold: 22,990
  records (76.0% yield of 30,232 attempted), built by
  `scripts/build_encoder_gold_v2.py` on the clause-extraction-fix'd
  `clause.py` (B1+C1+B2) over the full Gutenberg population (16,217 sent.)
  plus a seeded 125-whole-story K-12 FairytaleQA subset (13,999 sent.),
  holdout sentences excluded at the corpus level (`--exclude-file`). Mean
  VERB coverage 67.8% (vs v4b-16k's 53.5%). Load: `gzip.open(...)` then
  one JSON object per line (candidate-lattice shape — see
  `dev/design/ENCODER_IO_CONTRACT_V2.md`). Full stats:
  `dev/reports/ENCODER_GOLD_V6_STATS.md`.
- **`runs/holdout_gold_v6.jsonl`** (94 records) — gold built from
  `holdout_sentences.txt` (the frozen v2/v4b test-split holdout, 98
  sentences, 4 cap-hit) on the fixed `clause.py`. This is the **test**
  split the 0.708/0.677 numbers above are scored against.
- **`runs/holdout_dev_gold_v6.jsonl`** (98 records) — same, but for
  `holdout_dev_sentences.txt` (the dev split). Used for keep-best selection
  during v6 training, not for the reported test numbers.
- **`runs/eval_gold_v6_combined.jsonl`** — `holdout_gold_v6` +
  `holdout_dev_gold_v6` concatenated; `train_encoder.py --eval-gold` needs
  one file, and v6 gold is passage-granular so pointing `--eval-gold` at
  the training file (the old `v4b_all_hard` pattern) silently matches 0/98.
  Use this file as `--eval-gold` when re-running/extending v6 training.
- **`runs/hard_gold_train.jsonl`** (1,083 records) — the hand/template
  hard-gold mix (8 families: pure/content interjection, imperative,
  additive, elision, quantity, synth_subject, speaker_prime) built by
  `scripts/gen_hard_gold.py`, widened to v4 (all families). Mixed into
  every encoder training run at ~1:9 (hard:main) since `encoder-arms4-a`.
- **`runs/holdout_sentences.txt`** / **`runs/holdout_dev_sentences.txt`**
  (98 lines each) — the frozen plain-text sentence lists that
  `holdout_gold_v6.jsonl`/`holdout_dev_gold_v6.jsonl` (and all prior
  holdout golds) were built from. Keep these frozen across encoder
  versions so results stay comparable; only the *gold* gets rebuilt when
  `clause.py` changes.
- **`runs/encoder_gold_v5_k12.jsonl.gz`** (4.6MB, gzipped during this
  cleanup — was committed uncompressed at 37MB) — the superseded v5 K-12
  gold (6,160 records, 73.2% yield), built before the clause-extraction
  fix. Superseded by v6 above; kept for the yield-rate comparison in
  `dev/reports/ENCODER_GOLD_V5_K12_STATS.md`, not for training.

## K-12 / FairytaleQA corpus + episodes

- **`data/corpus/k12_fairytaleqa_{train,val,test}.txt`** — the sentence
  corpus (30,690 sentences, 4,082 sections) extracted from the FairytaleQA
  story files, FairytaleQA's own train/val/test story split, built by
  `scripts/build_k12_fairytaleqa_corpus.py`.
- **`runs/k12_fairytaleqa_manifest.jsonl`** (30,690 lines) — sidecar
  manifest giving each sentence's story id / section / split, for
  traceability back to the source story. Built by the same script.
- **`data/k12_samples/fairytaleqa/`**, **`fairytaleqa_full_sample/`** — the
  committed FairytaleQA story+question CSVs (small, curated subsets; see
  each dir's `SOURCE.md`/`MANIFEST.json`/`story_meta.csv`) that
  `scripts/convert_fairytaleqa.py` and the test suite
  (`tests/test_fairytaleqa.py`, offline, no network) run against.
- **`runs/fairytaleqa_episodes.jsonl`** / **`fairytaleqa_episodes_samepassage.jsonl`**
  (3,000 lines each) — entity-MC Episodes converted from FairytaleQA by
  `scripts/convert_fairytaleqa.py`, cross-story vs same-passage distractor
  policy (same-passage is the fixed default — see
  `dev/reports/K12_BENCHMARK_FIX.md`; cross-story is kept for the cheat
  comparison in that report).
  Load with `nsm_ct`'s `Episode` dataclass (`src/nsm_ct/episode.py`, slimmed 2026-11-14; original loader code in `archive/src/nsm_ct/episode.py`) — one
  JSON Episode per line.
- **`runs/mctest_mc160_episodes.jsonl`** (400 lines) — MCTest mc160
  train+dev converted the same way, native in-story distractors.

## E2E QA spike (archived, superseded — see GOALS.md "Answer from memory" goal)

- **`runs/e2e_qa_spike_ftqa.pt`** / **`e2e_qa_spike_mctest.pt`** (~700KB
  each) — small QA-head checkpoints from `archive/scripts/e2e_qa_spike.py`'s (archived 2026-11-14)
  passage-capped (n=25 / n≈12) run over teacher-built (not encoder-built)
  episodes. Model and memory-severed control were identical (0.400/0.400)
  — data-starved, not evidence either way. Not reference checkpoints; kept
  only so the spike is reproducible without re-running the parse build.
  Superseded 2026-11-14: the spike's QA adapter and memory-severed control
  were flawed (see GOALS.md), so these files are not evidence either way.
- **`runs/e2e_qa_spike_ftqa.json`** / **`e2e_qa_spike_mctest.json`** — the
  spike's result/metrics dump (accuracy vs random/cheat/memory-severed
  controls, parse coverage, answerable-from-memory ceiling). Full report:
  `dev/reports/E2E_QA_SPIKE.md`.

## Encoder vs. parser head-to-head (the complement-coverage proof)

- **`runs/encoder_vs_parser_judged.jsonl`** (375KB) — per-sentence output
  of `scripts/encoder_vs_parser_probe.py`'s 2,000-sentence unseen-prose run
  (1,500 FairytaleQA val/test + 500 Gutenberg not in gold v6/hard-gold) plus
  `archive/scripts/_apply_judgments.py`'s (archived) hand-judgments (no LLM) merged in: 80
  complement + 80 matched + 40 calibration sentences judged
  USABLE/PARTIAL/WRONG. Encoder any-correct on the complement 63.8% vs.
  POS-cheat 37.5%; hybrid coverage 84.9% (+26.6pp over teacher-only). Full
  writeup: `dev/reports/ENCODER_VS_PARSER.md`.

## NAOMI minimal loop — first end-to-end benchmark (2026-11-14)

Produced by `scripts/naomi_run.py bench` over the episode files above
(MCTest mc160: 400 items; FairytaleQA same-passage: 222 items, max 3 per
story). No training; reader is parser + encoder v6 fallback. Ledger entry:
"Answer from memory: minimal read->remember->recall loop..." in
`RESEARCH_NOTES.md`.

- **`runs/naomi_bench_mctest.jsonl`**, **`runs/naomi_bench_ftqa.jsonl`** —
  one JSON record per item, including the wrong-passage runs. Score with
  `python scripts/naomi_run.py report --in runs/naomi_bench_mctest.jsonl`.
- **`runs/naomi_failures_mctest.jsonl`**, **`runs/naomi_failures_ftqa.jsonl`**
  — the failed items, kept for the failure-cause analysis.
- **`runs/naomi_bench_{mctest,ftqa}_v2.jsonl`**, **`naomi_failures_*_v2.jsonl`**,
  **`naomi_bench_*_v2_shuffled.jsonl`** — the second pass (question-side
  fixes) and its question-shuffled control (`bench --shuffle-questions`).
- **`runs/naomi_read_cache.jsonl.gz`** (3.5MB; `gunzip -k` it to
  `runs/naomi_read_cache.jsonl` before running, the plain file is 46MB and
  not tracked) — on-disk read cache for the
  reader (sentence -> read result); `bench` uses it by default
  (`--cache runs/naomi_read_cache.jsonl`), which makes re-runs fast. Delete
  it to force a fresh read.
- Reproduce: `python scripts/naomi_run.py bench --dataset mctest --wrong-passage`
  (resumable, stops starting new items after `--time-limit` s, default 110;
  re-run to continue), then `report`.

## Not included here

`runs/arms/*.pt.last.pt` (last-step duplicates of the two v6 checkpoints
above — dropped), and every other `runs/arms/*.log`/`*.pt.curve.tsv` from
earlier (v2/v3/v4b/arms1-4) scaling and ablation runs, which were already
on `integration-2026-11` via earlier merges and are historical record, not
artifacts a new agent needs to load. See `RESEARCH_NOTES.md` for what each
of those runs found.

## Gold v7 (new tree format)

The grammar parser's trees (`naomi.types.Tree`: every non-punctuation token one node, nested clauses, function words as
grounded nodes, unattached tokens recorded as UNATTACHED) over the gold-v6 population, for encoder/decoder design and
training. Built by `scripts/build_gold_v7.py` (recipe and statistics: `dev/reports/GOLD_V7_STATS.md`).

- **`runs/gold_v7.jsonl.gz`** (18.3MB, 29,421 records), **`runs/gold_v7_failures.jsonl.gz`** (616 failures with kind, no tree),
  **`runs/holdout_gold_v7.jsonl`** (94) + `.failures` (4), **`runs/holdout_dev_gold_v7.jsonl`** (98) + `.failures` (empty),
  **`runs/build_gold_v7.log`**.
- Load: `for l in gzip.open(p,"rt"): r = json.loads(l); t = naomi.tree.tree_from_dict(r["tree"])`.
  Record: id, text, source, tokens (token, pos incl. punctuation), tree, coverage (score_coverage), diagnostics (counts), n_tokens, n_attached, parse_seconds.
- In them: candidate sense ids per node (`sense` is None everywhere), parser edge types as relations, UNATTACHED pieces (only ~30% of tokens
  hang from the main root). Not in them: committed senses, encoder output, any answer/QA signal; holdout sentences are excluded from the main file.
- **v6 gold (`encoder_gold_v6.jsonl.gz`) remains the gold the v6 encoder checkpoint was trained on**; v7 does not replace it.

## NAOMI encoder, stage A (text -> head + relation per token)

Learned encoder over gold v7 (rebuilt 2026-11-16, 29,458 records), "unknown, not wrong": only tokens the parser attached are supervised.
Report: `dev/reports/NAOMI_ENCODER_STAGE_A.md`. Code: `src/naomi/encoder.py`, `scripts/train_naomi_encoder.py`, `scripts/eval_naomi_encoder.py`.

- **`runs/naomi_encoder/main_best.pt`** (10.6 MB; 2.64M params; BiLSTM 3x192, features: POS, tagger subtypes, mean-of-top-3 USVS sense vector, name flag; no word identity). Best on dev (epoch 32, supervised LAS 0.912).
- **`runs/naomi_encoder/hash_best.pt`** (11.1 MB): same + hashed word identity (4096 buckets), labelled ablation only; dev LAS 0.922.
- `runs/naomi_encoder/splits.json` (source -> train/dev/test), `main_curve.tsv`, `hash_curve.tsv`, `eval_main.json`, `eval_hash.json`,
  `handcheck_dump.json` + `handcheck_judgments.json` (40-sentence hand-check), logs `runs/naomi_encoder_main.log`, `runs/naomi_encoder_hash.log`, `runs/naomi_encoder_eval_main.log`.
- Not artifacts: `*_last.pt`, `prep_cache.pkl` (66 MB, regenerated by the train script).
- Load: `enc = naomi.encoder.NaomiEncoder.load("runs/naomi_encoder/main_best.pt")`; `enc.encode(sentence)` -> `Tree` (source "encoder");
  `enc.propose(sentence, k)` -> up to k distinct single-root `Proposal(tree, score, heads, rels)`.
- Headline (held-out sources, parser fully connected, 413 sentences): head acc 0.936, labelled 0.926, exact tree 0.79; nearest-verb baseline 0.343 / 0.292 / 0.11.
  Links the encoder ADDED on fragmented sentences (hand-check, 173 links): 32% right, 34% debatable, 34% wrong.

## NAOMI decoder v1 (word order) + referee, stage A

Learned ordering decoder over gold v7 TRAIN sources (same split as the encoder), the referee's attested-configuration table, and the first
round-trip numbers. Report: `dev/reports/NAOMI_DECODER_REFEREE_STAGE_A.md`. Code: `src/naomi/orderer.py`, `src/naomi/referee.py`,
`scripts/train_naomi_orderer.py`, `scripts/eval_naomi_roundtrip.py`.

- **`runs/naomi_orderer/large_best.pt`** (2.3 MB; 0.58M params; d=192, 3 passing rounds; dev heads-right 0.932) -- THE decoder checkpoint.
  `runs/naomi_orderer/main_best.pt` (1.2 MB, d=128, 2 rounds) is the smaller comparison run. Not artifacts: `*_last.pt`.
- **`runs/naomi_orderer/attested_configs.json`** (183 KB): 2,596 configurations (head tag + classes, relation, dep tag + classes, side) with TRAIN-gold counts; `min_count` 40 (chosen on dev).
- `main_curve.tsv`, `large_curve.tsv`, `eval_orderer_main.json`, `eval_orderer_large.json`, `referee_attested_selection.json` (N sweep, (a)/(b) agreement),
  `part3_referee_signals.json` (referee signals per hand-judged link), `eval_roundtrip.json`, `roundtrip_per_sentence.jsonl`; logs `runs/naomi_orderer_main.log`, `runs/naomi_orderer_large.log`, `runs/naomi_orderer_part3.log`, `runs/naomi_orderer_roundtrip.log`.
- Load: `orr = naomi.orderer.Orderer.load("runs/naomi_orderer/large_best.pt")`; `orr.order_tree(tree)` -> the tree's real `Node`s in predicted word order.
  Referee: `naomi.referee.referee(tree, sentence, parser_tree)` (loads the attested table, decoder and encoder from the paths above).
- Headline (test-source sentences the parser fully connects, 393): exact word order 0.72 (cheat lookup baseline 0.43), per-head order 0.92; round trip tree -> text -> tree
  scores 78.5 (parser tree) / 81.8 (encoder tree) overall with final punctuation restored (true-order control 80.5 / 85.5); fragmented sentences 51.4 (control 63.4).
  No referee signal separates good from bad added links to <= 15% wrong at >= 25% acceptance (best: encoder confidence >= q75, 18.9% wrong at 22%).

## NAOMI encoder stage A2 (treebank links for the unknown tops)

Report: `dev/reports/NAOMI_ENCODER_STAGE_A2.md`. Code: `src/naomi/treebank.py`, `scripts/build_treebank_gold.py`, `data/treebank/conversion_table.json` (the table, project data), train/eval extensions in `scripts/train_naomi_encoder.py`, `scripts/eval_naomi_encoder.py`.

- **`runs/naomi_encoder_a2/a2_best.pt`** (10.6 MB; same architecture as stage A main; trained on stage-A gold v7 train + 5,959 EWT train sentences with treebank links for unknown tops; epoch 25) and **`runs/naomi_encoder_a2/a2ctrl_best.pt`** (control: same sentences, parser links only; epoch 38). Load as stage A: `naomi.encoder.NaomiEncoder.load(path)`.
- `a2_curve.tsv`, `a2ctrl_curve.tsv` (extra columns: treebank-dev UAS/LAS, keep-best score), `ctrl_v1_meanscore/` (discarded first control, curve + log), `eval_{A,A2,A2ctrl}.json`, blind hand-check `handcheck_blind{,_key,_judgments,_result}.json`, `splits.json`, `runs/treebank/stats_{train,dev,test}.json` (counts by source and table rule), logs `runs/naomi_encoder_a2_*.log`, `runs/treebank_build.log`.
- NOT committed (licensed): `data/ud/` (UD v2.18 files, git-ignored) and `runs/treebank/ewt_*.jsonl.gz`, `runs/treebank/work_*` (converted/parsed text + annotation-derived links). Not artifacts: `*_last.pt`, `prep_cache.pkl`.
- Licence note: A2 is trained partly on links derived from UD English-EWT annotations (CC BY-SA 4.0; the underlying web texts carry their own copyright). The converted data is not redistributed; `naomi.treebank.fetch` + `scripts/build_treebank_gold.py --split {dev,test,train}` reproduce it. Share-alike attribution: Universal Dependencies English Web Treebank (Silveira et al.; UD v2.18).
- Headline: on EWT-test pieces the model's head for unknown tops agrees with the converted treebank link 49% (stage A 32%, control 33%); parser-connected gold v7 test UAS/LAS .929/.919 (stage A .936/.926); blind hand-check of added links on the project's own sentences: 35% wrong (stage A 35%), target <=15% not reached.

## Mind v1 (one-step learned answering policy)

Report: `dev/reports/MIND_V1.md`. Code: `src/naomi/mind_v1.py`, `src/naomi/mind.py` (`Mind.ask`), `scripts/build_mind_data.py`, `scripts/train_mind_v1.py`, `scripts/eval_mind_v1.py`, `tests/test_mind_v1.py`.

- **`runs/mind_v1/policy_all_best.pt`** (108 KB; trained on all sentence lengths; = `policy_all_cfgA_best.pt`, epoch 32) -- THE policy; `Mind.ask` loads it. **`runs/mind_v1/policy_short_best.pt`** (answer sentence <= 10 words only; the short-to-long comparison model). Load: `naomi.mind_v1.load_policy(path)` -> `(policy, rel_vocab)`.
- `rel_vocab.json` (relation labels the policy's one-hots use), curves `policy_{all,short}_cfgA.curve.tsv`, `policy_all_cfg{B,C}.curve.tsv` (the other two configurations tried; their `_best.pt` are not artifacts), logs `build_read.log`, `build_items.log`, `final1.log`, `sweep3.log`, `eval.log`.
- Evaluation: `eval_summary.json` (all tables), `eval_rows.json` (per item), `eval_traces_all.jsonl` (every test answer with its trace), `eval_traces_30.json` + `eval_traces_30_judgments.json` (the hand-read).
- NOT committed (regenerable): `runs/mind_v1/read_cache/` (26 MB reading cache, ~13 min), `items_{train,val,test}.pkl` (208 MB features/labels, ~13 min), `*_last.pt`.
- Headline (held-out test, abstain counted wrong): MCTest 0.208, FairytaleQA 0.317 vs word-overlap cheat 0.410 / 0.564; answer-in-candidates ceiling 0.583 / 0.756; memory-severed answers 0%; wrong-passage abstain 89% / 95%. Does not beat the cheat.

## Mind v2 (full chain, text answers) — 2026-11-17

Report: `dev/reports/MIND_V2.md`. Code: `src/naomi/mind_v2.py`, `scripts/{build_mind_v2_data,train_mind_v2,eval_mind_v2}.py`, `tests/test_mind_v2.py`.
- **`runs/mind_v2/thinker_s2b_all_best.pt`** -- THE thinker (stage 2, all lengths; test ROUGE-L 0.326). Also `thinker_s1_all_best.pt` (stage 1), `thinker_s2_all_best.pt`, `thinker_s1_short_best.pt` (short-to-long comparison). `vocab.json`; curves, logs, `eval_{val,test}.json`, `eval_rows_*.jsonl`, hand-read files.
- NOT committed (regenerable): `stories.pkl` (72 MB), `pairs_*.pkl`, `read_cache/`.

## Mind v2b (full FairytaleQA, new round-trip check) — 2026-11-18

Report: `dev/reports/MIND_V2B.md`. Code: `src/naomi/roundtrip.py`, `scripts/{fetch_fairytaleqa_full,build_fairytaleqa_full_items,roundtrip_controls}.py`, `--dir mind_v2b` / `--full` options of the v2 build/train/eval scripts, `tests/test_roundtrip.py`.
- **`runs/mind_v2b/thinker_s2b_all_best.pt`** -- THE thinker for the full data (test ROUGE-L 0.348 on the official 23-story test split; v2 checkpoint 0.301 on the same items). Also `thinker_s1_all_best.pt`, `thinker_s1_short_best.pt`; `vocab.json`, curves, logs, `eval_{val,test}.json`, `eval_handread_20*.json`, `roundtrip_test.json`.
- `runs/mind_v2/roundtrip_{val,test}.json`: round-trip check thresholds (declared on val) and pass rates for the v2 model.
- NOT committed: `read_cache/` (158 MB), `stories.pkl`, `pairs_*.pkl`, raw `data/fairytaleqa_full/*.json` (licence: research use only; regenerate with `scripts/fetch_fairytaleqa_full.py`).

- **`runs/naomi_orderer_frag/`**: orderer fine-tuned on gappy fragments (`frag_best.pt`, sizes 2-15; `frag30_best.pt`, sizes 2-30), curves, logs, `eval_fragments*.json`. Not the default; see `dev/reports/ORDERER_FRAGMENTS.md`. Chain evals: `runs/mind_v2b/eval_test_orderer_{old,frag,frag30}.json`.

## Mind v3 (sentence-then-anchor thinker) — 2026-11-19

Report: `dev/reports/MIND_V3.md`. Code: `src/naomi/mind_v3.py`, `scripts/{train,eval,tables}_mind_v3.py`, `tests/test_mind_v3.py`.
- `runs/mind_v3/thinker_v3_s2_best.pt` (main, declared on val; test 0.345, = v2b), plus `s1`, ablations `noctx`, `noinv`, short-only `short`, `short_inv2`, `short_noinv`. Curves, logs, `eval_{val,test}.json`, `tables_{val,test}.md`, hand-read.
- NOT committed: `eval_rows_{val,test}.jsonl` (24-28 MB, regenerable with `scripts/eval_mind_v3.py`), caches, pickles.

### Thinker v4 (step-down walk), 2026-11-19
Report: `dev/reports/MIND_V4.md`. Code: `src/naomi/mind_v4.py`, `scripts/{train,eval,probe,tables}_mind_v4.py`, `tests/test_mind_v4.py`.
- `runs/mind_v4/thinker_v4_all_best.pt` (main; test 0.297, below v3), `thinker_v4_short_best.pt` (short-only), killed designs `v4a_freenav`, `v4b_hillclimb`, `v4c_localmlp`. Curves, logs, eval/steps/probe json+md, tables, hand-read of 20 val 21+ failures with judgments.
- NOT committed: `eval_rows_{val,test}.jsonl` (18 MB each), symlinked pickles/caches.

### Thinker v5 (question completion, copy from all memory), 2026-11-27
Report: `dev/reports/MIND_V5.md`. Code: `src/naomi/mind_v5.py`, `scripts/{train,eval}_mind_v5.py`, `tests/test_mind_v5.py`.
- `runs/mind_v5/thinker_v5_all_s2_best.pt` (main; test 0.298), `thinker_v5_all_s1.pt`, `thinker_v5_short_{s1,s2_best}.pt`. Curves, logs, eval json/log (incl. val_rootfix), tables, hand-reads, prep stats.
- NOT committed: `data_{train,val,test}.pkl` (13-77 MB, regenerable), `eval_rows_*.jsonl`, symlinks.

### Looped thinker (trees + state + pre-stored memory, learned halt), 2026-11-27
Report: `dev/reports/MIND_LOOP.md`. Code: `src/naomi/mind_loop.py`, `scripts/{train,eval}_mind_loop.py`, `tests/test_mind_loop.py`. Needs scipy (Hungarian matching).
- `runs/mind_loop/loop_all_best.pt` (main; test 0.177), `loop_short_best.pt`. Curves (incl. overfit20), logs, eval json, tables, hand-reads, val_choice.json, dims.json.
- NOT committed: `items_*.pkl`, `stories_f.pkl`, `sense_matrix.npy` (rebuilt by `train_mind_loop.py prep`), eval_rows, `*_last.pt`, smoke, overfit20 checkpoints, read_cache.

### Looped thinker v2 (halt warm-up, counterfactual memory), 2026-11-27
Report: `dev/reports/MIND_LOOP_V2.md`. Code: `src/naomi/mind_loop_v2.py`, `scripts/{train,eval}_mind_loop_v2.py`, `tests/test_mind_loop_v2.py`. Reads prep from `runs/mind_loop/` (rebuild with `train_mind_loop.py prep`).
- `runs/mind_loop_v2/v2_s1_best.pt` (chosen; test 0.180), `v2_s0_best.pt`. Curves, logs, eval/extras json, tables, hand-reads, val_choice.
- NOT committed: eval_rows, `*_last.pt`, read_cache.

### Looped thinker v3 (asymmetric contrastive grade), 2026-11-28
Report: `dev/reports/MIND_LOOP_V3.md`. Code: `src/naomi/mind_loop_v3.py`, `scripts/{train,eval,diag}_mind_loop_v3.py`, `tests/test_mind_loop_v3.py`.
- `runs/mind_loop_v3/v3b_s0_best.pt` (evaluated; silent, test 0.000), `v3_s0_best.pt` (pure, collapsed). Logs, curves, eval/extras/diag json, tables, threshold-grid files.
- NOT committed: `*_last.pt`, smoke, eval_rows, read_cache, working val_choice.json.

## Tree encoder (2026-12-22, branch Claude_Redemption)

- **`runs/trees_2026-12-23/best.pt`** - the encoder `naomi.reader.Reader` uses, for all languages; adds what is
  implied (subjects, WANT, FEEL, whether) and reads without the parser. Trained 44 + 26 min, the second part with the grammar as teacher (`--teach`)
  on FairytaleQA training questions (not committed). Earlier ones are in the history (`f3dacd8`, `87d01fd`) and do not load any more. Trained with `scripts/train_trees.py`
  on UD English EWT + GUM and Spanish AnCora (12,500 sentences per file at most), 45 min limit, seed 0. The treebanks are not in the repository.
  Replaces `runs/naomi_encoder/usvs3_best.pt`, which no longer loads.
- `quantum_parser/lexicons/{en,es}_endings.json.gz` - what word endings usually mean, `quantum_parser/scripts/build_endings.py`, same sources as:
- `quantum_parser/lexicons/{en,es}_forms.json.gz` - word class counts from UD EWT (CC BY-SA 4.0) and AnCora (CC BY 4.0), `quantum_parser/scripts/build_forms.py`.

## Loop (2026-12-23, branch Claude_Redemption)

- **`runs/loop_2026-12-23/best.pt`** (3.7 MB) - the reasoning. `Naomi("runs/loop_2026-12-23/best.pt")` in `naomi.ask`, or `Loop.load(path, usvs)`.
  `colab/loop_runs.sh` round 6 (42 min) on top of round 5 (25 min), T4, seed 0. `score.json`, `one_step_score.json` (control), `check.txt`, `swaps.txt`, `train.log`.
- The old loops' checkpoints are in the history up to `79a7f77`.

## Soft words and real stories (2026-12-23 evening, branch Claude_Redemption)

- **`runs/trees_2026-12-24b/best.pt`** - the encoder before `trees_2026-12-25`: as the one below, trained on with every part of speech a word may have. `gate.txt`: sentences with nothing missing.
- **`runs/trees_2026-12-24/best.pt`** - the encoder before it: a net that knows words (English, Spanish) and one that sees the form only (40 languages, counted grammar tables), joined. `colab/encoder_runs.sh`, T4, 25 + 20 min. Trained on UD treebanks, some of them for non-commercial use only.
- **`runs/trees_2026-12-23b/best.pt`** - the encoder before it. From `trees_2026-12-23`, 55 + 45 min CPU, `scripts/train_trees.py --short 3500`.
- **`runs/loop_2026-12-23b/best.pt`** - the loop to use. `colab/loop_runs.sh` round 7, T4, 90 min, from `loop_2026-12-23`. `score.json`, `one_step_score.json` (control), `stories.txt`, `check.txt`, `typed.txt`, `swaps.txt`, `train.log`.
  Trained in part on FairytaleQA (research use only; not in the repository).
- **`runs/round8_2026-12-23/`** - four ten-minute runs that compare designs: scores, `stories.txt`, and `once.pt`, the design to go on with (`once=True`, honest chances). Not yet better at puzzles than `loop_2026-12-23b`, which stays the loop to use.
- **`runs/round11_2026-12-25/best.pt`** - the mind before `round12`, which needs the same-word link that is gone: rereads, is told how careful to be and how long it may think. `colab/mind_runs.sh`, T4: 14 min of round 10, then 45 min. `back.log`, `stories.txt`, `choosing.txt`. Trained in part on FairytaleQA (research use only) and marked text (UD GUM and AnCora dev, SemCor); none of it is in the file.
- **`runs/decoder_2026-12-25/best.pt`** - the decoder's net (`counts`). `colab/decoder_runs.sh`, T4, 25 min. `scores.txt`.
- **`runs/trees_2026-12-25/best.pt`** - the encoder in use: the net that knows words went on from `trees_2026-12-24b` with the words of eight languages (en, es, de, nl, it, pt, fr, id; 85,245 sentences), T4, 26 min; the net that sees the form is the same. `words.log`.
- **`runs/round12_2026-12-25/best.pt`** - the mind to use (`naomi.ask`): only names have an identity, all else goes by points. `colab/mind_runs.sh`, T4, 60 min. `pairs.txt`, `cheats.txt`, `stories.txt`, `choosing.txt`, `back.log`. Trained in part on FairytaleQA (research use only) and marked text; none of it is in the file.
- **`runs/trial_2026-12-25/`** - a short trial of three designs and of the past as "before now" on two kinds of puzzle: logs, `before_now.pt` (knows these two puzzles only; not a mind to use), the scripts that split the scores.

- `runs/walker_2026-12-26/`: the walker after its first run (`shown.pt`: perfect on two of four kinds of step puzzle; `answers.pt`: never stops). See with `python scripts/train_walker.py --pack FILE --watch runs/walker_2026-12-26/shown.pt`; FILE from `scripts/steps.py --pack`.

## `rethink_2026-12-28/`: first run of the rethinker (stopped at 32 minutes, no mark reached)
`best.pt` (`scripts/train_rethink.py: load`), `w160.log`, and the scripts that looked into it (`own.py` what it does against what is right, `story.py` round by round, `teach_noise.py` the teacher against itself, `still.py` ways out of a standstill). `best.pt` and the scripts fit the code of a8e794e, `teach_noise2.py` the code of 2026-12-29. They need the pack, which is not in the repository, at the place written in them.

## `rethink_2026-12-29/`: second run of the rethinker (stopped, no mark reached)
`best.pt` and the scripts fit the code of 89a96e7. `part1.log` before the teacher was mended, `part2.log` after. `any_right.py` whether any right deed leads there, `stuck.py` the first step that goes wrong, `circles.py` who goes in circles, `again.py` what trying something else brings, `writing.py` the words.

## `rethink_2026-12-29b/`: third run of the rethinker (stopped at 32 minutes, no mark reached)
`best.pt` fits the code of 270ccdb. `where.py` where it looks and where it should, `paths.py` whether links lead there, `notes.py` with and without notes.

## `rethink_2026-12-29c/`: fourth run of the rethinker, along links only (stopped at 24 minutes, its mark not reached)
`misses.py`, `toward.py` which looks go wrong; `statements.py` on how many statements a reply rests; `lost.py` whether a piece ever looks at nothing.

## `objects_2026-12-29/`: first run with eyes and objects (short puzzles .62, talks .01; stopped at 32 minutes)
`best.pt` fits 79157e7. `slots.py`, `writes.py`: what it does not know in talks.

## `eyes_2026-12-29/`: first run of the eyes that land on a statement (.87 of talks with new words, mark .90)
`best.pt` (`scripts/train_eyes.py: load`), `eyes_score.json`, `eyes_misses.py` what goes wrong, `eyes_ends.py` how clean the key is.

- `runs/clause_2026-12-29/clause_best.pt` (halves): the clause net after 20 minutes. `train_clause.load(path)`. Scores in `clause_score.json`; `inside.py` and `examples.py` look at what it says.
- `runs/clause_2026-12-30/clause_best.pt`: the clause net after 35 minutes more. `kinds.py`, `yes_no.py`, `where_it_decides.py` look at its mistakes (they read a file made by `train_clause.py --prepare`).
- `runs/clause_2026-12-30b/clause_best.pt`: the clause net with phrases read first (data cut by `clauses.cut` as of 56b43de).
- `runs/facts/wordnet.npz`: 113,463 links between meanings (`naomi.facts.Facts(z["links"], len(z["senses"]))`), made by `scripts/build_facts.py`.
- `runs/clause_2026-12-30c/clause_best.pt`: the clause net with the tag, after an hour more. The best so far.
- `runs/clause_2026-12-30d/clause_best.pt`: the clause net that picks, orders smaller clauses and follows links. The best so far (talks .81 / .54). It needs a file made by `train_clause.py --prepare --facts`.

- `runs/clause_2026-12-31/`, `31b/`, `31c/`: the clause net that finds its sentences itself; b and c choose what they keep; c practised with other words, crowds and thoughts, and is the chat's. `typed.txt`: its replies to `data/talks/typed_en.json`. `said.json`: which word it says for a meaning (`scripts/words_said.py`).
- `runs/trees_2026-12-31/best.pt`: the reader in use, `trees_2026-12-25` with drills on questions that begin with is or are. Trained on UD treebanks, some for non-commercial use only; none of it is in the file.

- `clause_2026-12-31e/`: the net that doubts what it says; no better than 31c and not in the chat. `clause_last.pt` is the net after all 95 minutes, `clause_best.pt` the one of minute 12. `reader_best.pt` is the half of the reader that knows words (join_encoder.py). Try it: `scripts/check_typed_talks.py DIR` with `clause_last.pt` named `clause_best.pt`.

- `clause_2027-01-01c/`: the first net that walks (`clause_best.pt`, minute 100 or so; `clause_last.pt` the end). Walks through what it read, adds up, concludes. `typed.txt`, `play.txt`, `village.txt`: what it says.
- `clause_2027-01-01d/`: as 01c, and on from what it read into what is known; everyday talk.
- `clause_2027-01-01e/`: **the net in the chat** since 2027-01-01: as 01d, with twice as many ways of saying things.

- `clause_2027-01-01f/` (the chat's net from 2027-01-01 on): `clause_best.pt`, `clause_last.pt`, `clause_score.json`, logs, `words.npz`, `said.json`, and what it said in each check (`owner*.txt`, `play*.txt`, `typed*.txt`, `kinds*.txt`; `_reader` with the reader below). Load: `train_clause.load`; doubts words (`naomi.doubt`).
- `trees_2027-01-01/best.pt` (the reader from 2027-01-01 on): `reader_best.pt` of the same run with the net that sees the form only put back (`scripts/join_encoder.py`).
- `clause_2027-01-02a/`: on the new points (needs `naomi_points.npz`, not in the repo; `scripts/build_points.py` makes it), eight small courses; better at opposites and facts, worse at adding up; **not** in the chat. Try it: `scripts/talk.py --net runs/clause_2027-01-02a`. `functions.txt`: the courses judged by meaning; `plain.txt`, `owner.txt`, `play.txt`, `typed.txt`, `kinds.txt`, `operators.txt`.
