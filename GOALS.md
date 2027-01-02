# NAOMI — goals and progress

This is the single source of truth for where the project stands. It replaces
tracking progress by milestone number ("M57", "M62b") — new work is tracked
against the goal it serves, with a status and the evidence behind it. For the
full chronological research log (every measurement, including the honest
negatives), see `consciousness_transformer/RESEARCH_NOTES.md`. For how old
M-numbers map onto these goals, see
`consciousness_transformer/dev/archive/MILESTONE_MAP.md`.

The thesis underneath all seven goals: everything the system holds and
manipulates is a **meaning object** over ~65 NSM primes, never tokens. Weights
hold zero information (gradient descent only touches the cognitive policy —
how to perceive, recall, infer, respond); all content lives in a graph/tensor
memory, written by ordinary graph/tensor writes, never by training. See
`consciousness_transformer/MIND_ARCHITECTURE.md` for the design contract.

**What NAOMI is for (owner, 2026-12-23).** It separates knowing from thinking: knowledge is stored, reasoning is trained, so it can

**Dials of a response (owner, 2026-12-23).** Settings that say how to answer, not what is true. What each one turns is learned, never a
rule in code:
- *Carefulness*: how sure it must be to claim, to guess ("maybe"), or to say that it does not know. First version: `data/worth.json`.
- *Explaining*: how much of the reasoning behind an answer is told.
- *Talkativeness*: how far it goes beyond the question: other possibilities, related things that it finds interesting. What is worth
  saying is learned; it is NOT worked out only from which thought contributed to the answer.
  How (owner): a later training step, nearer to how transformers are trained: guess the question that somebody might ask. What is
  guessed is an idea, a tree in memory's terms, not the next word.

**Readings (owner, 2026-12-23).** The mind gets the list of possible readings of a sentence and chooses among them by what it knows from the
context. It is trained to notice when a choice does not hold, to go back and choose again. It is not told when to do so.

learn on the device by writing to memory. Three parts, one shared space: an encoder (language to meaning trees), a memory, and a
trained loop that walks the memory and writes thoughts until it can answer; USVS is the space all three speak in. If something is
neither stored nor trained, it does not belong. The model in detail: `consciousness_transformer/dev/design/NAOMI_MODEL.md`.

## Goal status at a glance

| Goal | Status |
|---|---|
| Read | one learned encoder for English and Spanish, trained on human-made trees: 82% of words with the right head and relation on unseen UD sentences (parser alone 55%); several readings kept (2026-12-22, `Claude_Redemption`, `src/naomi/trees.py`); typed sentences, questions and if-sentences 74 of 78 held out (2026-12-22, `Claude_Redemption`); usable on short simple text (5-8% of links wrong at <=10 words; ~20% beyond); `Reader` upgraded to form-aware USVS-3 (`src/naomi/reader.py`, `src/nsm_ct/ground/usvs.py`) |
| Remember | statements with all their readings, in layers, found by shared words step by step, saved and loaded (2026-12-23, `src/naomi/memory.py`, on `Claude_Redemption`). Not yet: rules the mind works out, certainty of what was read |
| Resolve | meanings and pronouns are soft points, counted from text, and the mind settles them (2026-12-23). "he, she, him, her, it" are in its puzzles; typed pronoun stories 20 of 28 |
| Answer from memory | by the mind alone, a pointer into memory or yes, no, maybe, not known (2026-12-23, `src/naomi/ask.py`). Human questions about a story, given the section that has the answer: right word .37, .71 of the fifth it is surest of; "not known" .76 where it is not there. Being measured again after an audit (`runs/loop_2026-12-23b`); `MindLoopNet` had ROUGE-L .26 (`main`) |
| Think and reply (2026-12-26) | A small mind writes its own trees and the decoder says them (`src/naomi/thinker.py`). Practice pairs: .89 on new words, .71 on new wording. **Fixed test 42 of 100 pairs, mark 50 missed** (15 before) |
| Rethink until ready (2026-12-29) | One workspace of trees that is rewritten round after round (`src/naomi/rethink.py`). Four runs, **no mark reached.** Best: puzzles .59 / .53 (marks .90 / .80), conversations .03 / .06 (marks .70 / .55). Looking only along links: the right place in .94 of the steps of puzzles and .65 of those of talks (mark .90). The owner's eyes that land on a whole statement (`src/naomi/eyes.py`): just the right ones in .87 of talks with new words (**mark .90 not reached**; without learning .60), new wording .77, puzzles .93 / .43. `runs/eyes_2026-12-29/`. The reply made from what they find (first run, stopped at 32 minutes: puzzles .62 / .35, conversations .01: **no mark reached**, `runs/objects_2026-12-29/`), of objects (one free vector for each thing with all that describes it; the decoder takes it apart, `src/naomi/objects.py`). `runs/rethink_2026-12-29c/` **The owner's net that resolves one clause at a time** (`src/naomi/clause.py`), 20 minutes, the right statements given to it: talks with new words .33, new wording .25, puzzles .50 / .40 (both of a pair; marks .70 / .55 / .90 / .80, **not reached**; the maker of 2026-12-28 had .18 / .12 with all statements before it, the four runs of the rethinker .06 at most); from the question alone 0; on talks it practised .32, so it had not finished learning. `runs/clause_2026-12-29/`. Second run (2026-12-30, 35 minutes more, twice the talks, 859 more words): new words **.46**, new wording **.32**, puzzles **.75 / .73**, and no better any more, on practised talks .43: marks not reached, and more data is not what is missing. What decides between yes and no is often inside a phrase, where it cannot look: it says half of each. `runs/clause_2026-12-30/`. Third run (phrases read first, 25 minutes): **.49 / .34**, puzzles **.78 / .73**, no better any more; undecided between yes and no .30 instead of .40. Phrases were a part of it only: what it keeps in mind often tells yes from no, and it does not say it. `runs/clause_2026-12-30b/`. Fourth run, with a learned tag (so, not so, unknown, other), one hour: the tag is right in **.985** (new words) and .876 (new wording); talks **.56 / .35**, puzzles .78 / .73. `runs/clause_2026-12-30c/`. Fifth run (every part of a word picked by itself, smaller clauses ordered inside the reply, links of knowledge that it follows itself, 845 more ways of telling and asking), 75 minutes, the right statements still given: talks with new words **.81 (mark .70: reached)**, new wording **.54 (.55: just missed)**, puzzles .79 / .73 (.90 / .80: not reached); opposites that nobody said .71 with facts it found itself. `runs/clause_2026-12-30d/` |
| Reason | New loop, right answers only: .99 on mixed puzzles, .88 on chains twice as long as trained, .51 with its thoughts taken away; exchanging BEFORE and AFTER turns its answers round. Sentences typed by hand: 83 of 130 (2026-12-23, `src/naomi/loop.py`) |
| Speak | **live (`src/naomi/decoder.py`, `src/naomi/orderer.py`):** deterministic lexicon + `NaomiOrderer` (`runs/naomi_orderer/usvs3_best.pt`) realizes USVS `Tree`s (`roundtrip_meaning=0.6303` on test; no token LM) |
| Any language | same encoder and loop for English and Spanish, language only in lexicon and grammar files (2026-12-22); first Spanish questions 6 of 8; working at curriculum scale (archived code), not yet at real-text scale |

**2026-11-14 refactor.** The curriculum-era code was moved to
`consciousness_transformer/archive/` (same relative paths; pre-refactor tree
also at branch `integration-2026-11`, commit 2e18721). Live code is the slim
`consciousness_transformer/src/nsm_ct` reader/grounding core plus the new
`consciousness_transformer/src/naomi` read -> remember -> recall loop. Paths
below that say `archive/...` point at code that no longer runs from the live
tree.

---

## 1. Read — text → USVS-grounded meaning trees

**What it means.** Turning a sentence into a meaning tree over NSM primes:
predicate + role-bound fillers, with every content word's filler grounded to a
point in the Universal Semantic Vector Space (USVS). Two parallel paths: a
deterministic grammar parser (`quantum_parser`, one grammar file per language)
that is the reference implementation, and a learned encoder
(`src/nsm_ct/encoder_model.py`) meant to generalize past the parser's grammar
coverage.

**Status: in progress.** The grounded lexical space (USVS) is settled and not
being revisited. The learned encoder was frozen pending a downstream
measurement; the owner unfroze it on 2026-10-16 to finish out, now that the
gold it trains on has been fixed. The hybrid reader runs end to end in
`src/naomi/reader.py` (2026-11-14).

**Proven, with numbers:**
- USVS grounding is done: synonym AUC 0.86, syn>ant 0.756, hypernym 0.72,
  random-pair ~0 (`consciousness_transformer/archive/README_pre_refactor.md`, M17-M29 in the
  milestone map).
- The encoder is real but modest: rank-1 edge-F1 0.622 (P 0.750) on the frozen
  checkpoint, vs a POS-heuristic cheat baseline of **0.268** — a genuine +0.354
  margin (`consciousness_transformer/dev/reports/AUDIT_2026-10-15.md`,
  `dev/reports/K12_BENCHMARK_FIX.md`, `scripts/cheat_encoder_baseline.py`). It is
  data-limited (0.49 @788 -> 0.55 @3,000 -> 0.63 @8,000 records), one seed per
  point.
- The gold it trains on was dropping clauses: verb coverage was 53.5%, 40.5%
  of records under 50% covered. The 2026-10-15 clause-extraction fix (three
  targeted bugs in `clause.py`) moved that to **54.3% -> 67.9%** mean verb
  coverage, re-saving 14 of 33 originally dropped-clause holdout sentences as
  fully recovered (`consciousness_transformer/dev/reports/GOLD_COVERAGE_AUDIT.md`,
  `dev/reports/CLAUSE_EXTRACTION_FIX.md`).
- The Spanish grammar-swap acceptance test transfers on one metric with the
  encoder frozen (`dev/reports/SWAP_TEST_RESULTS.md`) — see "Any language" below.
- **Gold v6 (2026-10-15, built on the clause-extraction fix):** 22,990
  records (76.0% yield of 30,232 attempted) over the full Gutenberg
  population plus a seeded 125-whole-story K-12 FairytaleQA subset, holdout
  excluded at the corpus level. Mean VERB coverage **67.8%** (vs v4b-16k's
  53.5%). `consciousness_transformer/runs/encoder_gold_v6.jsonl.gz`;
  `dev/reports/ENCODER_GOLD_V6_STATS.md`.
- **Encoder v6, two seeds (2026-10-15/2026-11), confirms the retrain clearly
  beats the cheat baseline:** seed 0 rank-1 edge-F1 **0.708** (P 0.739 /
  R 0.680), seed 1 **0.677**, both on the 94-sentence v6 holdout, both vs
  POS-cheat **0.288** (the v6-holdout cheat floor; reproduces the documented
  0.268 v4b-holdout number) and random 0.000. Clause-count recall 0.901
  (seed 0). Weak families on both seeds: `speaker_prime`, `quantity`.
  Reference checkpoint: `consciousness_transformer/runs/arms/v6_all_hard_seed0.pt`
  (seed 0 — the higher of the two and the one to build on).
  `dev/reports/ENCODER_V6_SEED0.md`, `dev/reports/ENCODER_V6_SEED1.md`,
  `runs/ARTIFACTS.md` (how to load it). This closes a real gap found along
  the way: the prior "THE CHECKPOINT" (`v4b_all_hard_0.pt`) had never
  actually been committed (only its log/curve were force-added, the `.pt`
  itself slipped through `.gitignore`) — a best checkpoint was lost. Both
  v6 checkpoints are now force-added.

- **Encoder vs. parser head-to-head on unseen prose (2026-11-14, branch
  `encoder-vs-parser`):** the complement question — does the encoder add
  real coverage beyond the deterministic teacher, or just distill it? —
  measured clean for the first time: 2,000 never-seen sentences (1,500
  FairytaleQA val/test + 500 Gutenberg), teacher-OK 58.25% overall (76.3%
  FairytaleQA, 23.7% on the complement the teacher fails). On that
  complement, hand-judged (no LLM, 80 complement + 80 matched + 40
  calibration): encoder any-correct **63.8%** vs. POS-cheat **37.5%**.
  Hybrid coverage (teacher OR encoder) **84.9%**, +26.6pp over
  teacher-only vs. the cheat-hybrid's +15.7pp — the encoder earns ~1.7x
  the cheat floor's gain, a genuine value-add, not re-derivable from POS
  alone. Shared failure mode: negation ("not"/"n't") dropped by both
  encoder and cheat. OOD generalization cost: edge-F1 0.708 (in-distribution)
  -> 0.592 (OOD, vs. teacher on teacher-OK sentences). `dev/reports/ENCODER_VS_PARSER.md`.

- **Hybrid reader in the minimal loop (2026-11-14,
  `consciousness_transformer/src/naomi/reader.py`):** deterministic parser
  first, encoder v6 as fallback. On 300 MCTest sentences: >=1 clause for
  99.3% (parser 289, encoder 9, none 2), ~0.17 s/sentence, 6.2% of clauses
  negated. Negation is now marked deterministically per clause (the parser
  and the encoder both drop it on real prose, where 22.5% of FairytaleQA
  passage sentences and 10.3% of MCTest ones contain a negation cue).

**Known reader weaknesses (2026-11-14).** Noisy argument roles on real
prose; predicate nominals/adjectives dropped ("he was not a favourite"
loses "favourite"); possessors dropped ("jim 's father"); subjects lost
across coordination/ellipsis.

**Open.** This answers "does the encoder add coverage beyond the parser"
(yes). Whether the extra coverage helps downstream comprehension is not yet
measured through the new loop (in the first end-to-end run the encoder
supplied the support for 2 of 60 answered MCTest items; see "Answer from
memory"). Code-switching / multilingual input to the encoder
itself doesn't exist (its hard-coded POS rules and prime set are
English-only).

**Next.** Keep predicate nominals/adjectives and possessors in the reader;
fix argument-role noise; add simple coreference. The encoder is a learned
parser driven by the grammar file and will probably replace the
deterministic parser (2026-11-14 decision); the reader passes candidate word
senses up rather than committing to one. The question-side fixes under
"Answer from memory" come first.

---

## 2. Remember — tensor memory, schema, provenance, long-term memory

**What it means.** Working memory (STM) as an order-3 `entity (x) relation (x)
value` tensor; attribute facts are ordinary writes into that same tensor
(`e_instance (x) attr:<name> (x) value`); a separate long-term memory (LTM)
tensor for what survives consolidation; every write carries provenance
(source, language, timestamp, trust) in an append-only log outside the tensor,
since superposition would destroy an audit trail stored inside it.

**Status: working on the archived flat-tensor path; live memory changed.**
The results below were all measured on the curriculum-era code now under
`consciousness_transformer/archive/` (the flat order-3 tensor, instance
registry, `ltm.py`, `membrane.py`). The live memory since 2026-11-14 is the
layered graph of meaning trees in `consciousness_transformer/src/naomi/memory.py`
(layers current / short_term / long_term / fact, working names; every clause
also has a TPR tensor handle). It has **not** been re-proven for capacity,
LTM or consolidation. The schema decisions in the log below were made for the archived path.

**Proven, with numbers (archived path):**
- Capacity: dim-48 memory holds ~256 facts at >=0.95 forward recall
  (`dev/reports/CAPACITY_CURVE.md`).
- Entity-instance subsystem (registry + attribute facts + provenance) built
  and resolver-driven write-back proven at full scale.
- The read path (post-collapse read at the resolved address + entity-axis
  inverse read) proven: forced-gold accuracy 0.423 -> 0.856.
- The full schema proven on rich (3-8 entity) episodes, with explicit binding
  shown necessary once episodes reach 8 entities.
- Episodic LTM proven: consolidation carries facts across passages; identity
  linking through the existing resolver contract hits 1.000.
(All of the above: `consciousness_transformer/RESEARCH_NOTES.md`, M57/M57a-c
and M59 in the milestone map; design: `dev/design/LTM_DESIGN_BRIEF.md`.)

**Open.** Pruning/forgetting policy at scale beyond what's been tested;
truth-memory promotion (reusing the tier-generic consolidate op for facts
that graduate from "believed" to "known") is designed but not built.

**Next.** Re-establish capacity and long-term behaviour on the layered graph
only when "Answer from memory" needs it; `sleep`/`forget` exist in
`src/naomi/mind.py` but are untested at scale.

---

## 3. Resolve — pronouns, word senses, readings

**What it means.** Binding a pronoun or an ambiguous reading to the right
referent/sense at the point a clause is consumed, via a learned collapse over
a candidate set (never a hand rule).

**Status: working on archived code, with an open gap; to be re-attached.**
(`membrane.py`, `wsd.py` and `resolver.py` are under `consciousness_transformer/archive/`.
The live reader keeps word senses as uncommitted candidates and memory picks
at store time, against what it already holds.) Pronoun resolution ("Track A") is
proven at full scale. Memory-context word-sense disambiguation beat the MFS
floor honestly on a rematch. The one piece that is built but **unmeasured**
is the coherence-driven sense resolver's correctness vs. the MFS baseline on
gold data — that gate decides whether it ever sits in the live perception
slot.

**Proven, with numbers:**
- Pronoun binding ("Track A") resolves reference perfectly at full scale;
  generalizing pronoun binding re-confirmed at 1.000 after a memorization scare
  was caught and fixed.
- Memory-context WSD rematch against the M30 MFS floor: won honestly.
- v1 membrane gate: pronouns and senses proven together at full scale (readings
  — garden-path ambiguity resolution — leak again under the combined load;
  deprioritized, see `dev/archive/AURORA_SPRINT.md`'s 2026-08-11 reprioritization).
(`RESEARCH_NOTES.md` M52-M56c in the milestone map; design:
`dev/design/MIND_INTERFACE.md`.)

**Open.** The coherence `IterativeSenseResolver` (`archive/src/nsm_ct/wsd.py`) has no
correctness measurement yet. Garden-path reading collapse was deprioritized in
favor of the memory-schema work and never revisited.

**Next.** No specific run in flight.

---

## 4. Answer from memory — QA on real prose, abstain instead of confabulate

**2027-01-01, net `clause_2027-01-01f` and reader `trees_2027-01-01`, in the chat:** the mind may doubt a word of what it read ("Will"), gets every other way to take it from the reader, and goes to the one that fits: it finds the wrong word in .48 and leaves the right ones alone in .99. Long sentences .72 / .66 (new words / new wording), sayings .67 / .28, what is newest .64 / .26. 24 of the owner's talks and the like: 15 (10 before; 17 was the mark); playing 68 of 78 (58). See the ledger of that day.

**What it means.** Read real sentences (not synthetic templates), write what
they say into memory, and answer comprehension questions from that memory —
abstaining rather than inventing an answer when memory doesn't contain it.
This is the thesis's central untested risk: the whole architecture is proven
on synthetic curricula, not yet on real text at scale.

**Status: active (`USVS-3 MindLoopNet` beats word-overlap cheat; see `In-flight` & `Proposed next` below).**

- 2027-01-02: new points on which opposites lie apart and one idea lies together, and eight small courses. Plain questions 25 -> 30 of 45, the owner's 15 of 24 as before, play 68 -> 63 of 78: both goals missed, the chat stays with `clause_2027-01-01f`. The new courses word their answers otherwise than the old; that comes first.

#### Current implementation (`v6` & `v7`, `2026-12-12/13`)
Tree-first `MindLoopNet` (`consciousness_transformer/src/naomi/mind.py`) over syntactic (`EDGE_UP`, `EDGE_DOWN`) and cross-episode (`EDGE_REF_BRIDGE`, `EDGE_CONCEPT_BRIDGE`, `EDGE_COREF_BRIDGE`, `EDGE_NEXT_EP`, `EDGE_PREV_EP`) edges, realized deterministically via `NaomiDecoder` + `NaomiOrderer` (`src/naomi/decoder.py`, `src/naomi/orderer.py`). Zero English word literals anywhere in `src/naomi/*.py` (`tests/test_naomi_no_literals.py`).

- **`v6` Colab GPU baseline (Epochs 1–13, `15,176` train / `916` valid, `usvs3_best_v6.pt`):**
  Full `test.json` (`n=1,007`, `scripts/eval_naomi_mind.py --split test --with-decoder`): `coverage=0.9573`, **`rouge_l_all_usvs_decoded=0.2618`** (vs `~0.200` word-overlap cheat baseline), **`rouge_l_all_subtree=0.2837`**, `rouge_l_answered=0.2734`, `token_f1_all=0.2853`, `wrong_passage_abstain_rate=0.84`, `empty_memory_abstain=True` (`explicit=0.3193`, `implicit=0.0902`, `feeling=0.1298`, `prediction=0.1047`, `causal relationship=0.2410`, `setting=0.4164`). On `920/1,007` subtree-matched rows: `ep_head_acc=0.6033`, `Oracle-episode root_acc=0.3576` (`0.4248` ROUGE-L vs `0.7046` when exact root; `oracle=0.7113`), long-story `12-17` sentence `ep_head=0.419` vs `00-05` `0.718`. Caveat: FairytaleQA's published BART `0.536` evaluates against two reference answers (best-of-2), whereas NAOMI's evaluator scores a single answer field; `test.json` was also used repeatedly for diagnostics below and must now stay reserved.

- **`v7` Colab GPU run (Epochs 1–10 completed, stopped mid-Ep 11 at `batch 350/398`; `19,081` train / `1,268` valid, `usvs3_best_v7_ep10.pt`):**
  Added bottom-up subtree pooling (`h_sub`, `sub_align_max`), per-slot `Q -> M` cross-reads, domain-general `FactBank` (`runs/naomi_mind/fact_bank.pkl`: `5,997` USVS trees from `data/gold_explications.json` + WordNet `causes`/`entailments`/`attributes`/`.01` glosses via `scripts/build_fact_bank.py`), and `graft_mem_head`/`graft_q_head`.
  - `valid` Ep 10 (`1,023` positive, `245` neg): `loss=2.8847`, `ep_acc=0.5425`, `oracle_ep_root_acc=0.4450` (`0.4565` at Ep 9), `rouge_l_all=0.2791`, `neg_abstain_acc=0.8735`.
  - Held-out `test.json` Ep 10 (`n=1,007`): `oracle_ep_root_acc=0.3870`, `exact_root=0.2315`, `feeling=0.1535`, `prediction=0.1342`, `character=0.3547`, `rouge_l_all_usvs_decoded=0.2518`, `subtree=0.2771`, `wrong_passage_abstain_rate=0.82`.
  - Native USVS `score_pair` diagnostic (`n=250`, `--with-decoder --with-usvs-score`): `meaning_all=0.1752`, `overall_all=0.2501`, `content_recall_all=0.4212`, `roundtrip_meaning=0.6303`, `corr(ROUGE-L, meaning)=0.621`. Working-tree ablation (`no_graft` vs natural `with_graft`): `with_graft` improved `content_recall` (`0.3842 -> 0.4142`) but climbed `mem_parent` into unasked relative clauses (`mean_len 12.09 -> 15.61`), lowering both `ROUGE-L` (`0.3056 -> 0.2877`) and `score_pair meaning` (`0.2395 -> 0.2086`); `pull_head` fired only `4/1,007` times; and strict node-by-node `score_pair` scored paraphrases near `0` (`"tried to escape"` vs `"ran across the kitchen..."` = `0.002`), motivating whole-tree pooled USVS cosine (`tree_usvs_cosine`, `0.2057` on that pair). *(Note: a temporary `v7` inference workaround artifact that briefly hit `0.2625` ROUGE-L with `0.0` wrong-passage abstain was discarded and reverted.)*

#### Historical baselines (`2026-10` – `2026-11`, pre-USVS-3)
- Zero-shot prose number (frozen system, self-generated QA): overall `0.583` vs `0.250` random; wild text `0.389` (`RESEARCH_NOTES.md` M58b/M58).
- FairytaleQA MC benchmark fix: switching from cross-story distractors (`0.973` substring cheat) to same-passage distractors (`0.250` random); MCTest mc160 word-overlap cheat `0.450` (`dev/reports/K12_BENCHMARK_FIX.md`, `AUDIT_2026-10-15.md`).
- Superseded E2E QA spike (`2026-10` / superseded `2026-11-14`): `0.400 / 0.400` uninformative control (`archive/scripts/e2e_qa_spike.py`).
- Untrained minimal read -> remember -> recall scaffold (`2026-11-14`, hand-written patterns later moved to `archive/naomi_scaffold/`): `38.8%` MCTest / `44.3%` FTQA MC (`99.5–99.8%` wrong-passage abstain, shuffled control at `25%` chance).
- Early `Mind_Loop v1–v3` (`2026-11-27/28`) & action-menu `v3`–`v5`: `v3` reached `~0.345` ROUGE-L on an earlier non-loop path; `Mind_Loop v1–v3` scored `0.177–0.180` (ignoring memory) or `0.000` coverage under asymmetric grading.

#### In-flight & Awaiting Evidence (`v8-usvs-eval-and-graft` & Proposed Thought Loop)
- **Branch `v8-usvs-eval-and-graft` (`35b5b13`, implemented, not yet trained on full dataset):** adds `tree_usvs_cosine`, masks `LAYER_FACT` out of episodic `ep_logits` / `abstain_head`, prunes grafted sibling descendants strictly via `keep_probs`, requires open-class gain on `graft_mem` targets, and adds USVS semantic fallback in `_find_best_subtree_target`. Passes unit checks + 5-epoch `--trial-small` (`valid ep_acc=0.3233`, `oracle_ep_root_acc=0.3023` vs `v7` `0.2157`), awaiting full training and **mechanism ablations** (`1`-step vs multi-step, bridges ON/OFF, `FactBank` ON/OFF, counterfactual swaps) on `valid.json`.
- **Proposed next core architecture (`dev/design/THOUGHT_LOOP_DESIGN.md`, awaiting review):** address the root limitation behind `v6–v8`'s 11 pointer/graft/1-node-synth heads by evolving an explicit intermediate USVS working-thought `Tree` step by step over pointer-bound entities + anchored USVS vector synthesis (`v_new = a @ mem_raw + delta`), proved first on controlled multi-step causal & counterfactual tasks before scaling to FairytaleQA `valid.json`.
- **Open evaluation discipline:** Keep `test.json` untouched during diagnostics; retain text metrics alongside USVS `score_pair`/`tree_usvs_cosine` plus structural checks (negation, entity binding, counterfactual invariance, abstention) since USVS geometry alone does not guarantee factual/binding correctness.

**2027-01-01, trained (`clause_2027-01-01e`), in the chat:** adding up .99 / .98, concluding .78 / .75, why .96 / .59, 44 of 50 typed talks, 19 of 24 everyday kinds. Wording never met is still the weakest (plain talk .40, owned .43), then several steps written down (.33) and the library (.39).

**2027-01-01, trained (`clause_2027-01-01d`):** adding up .95 / .98, concluding .75 / .65, why .89 / .56; 62 of 78 talks as somebody types them, 42 of 50 typed talks. What holds it back is wording that it never met (plain talk .31, owned .43).

**2027-01-01, trained (`clause_2027-01-01c`):** it goes back into what it read while it speaks. Both of a pair: new words .89, new wording .75 (.58 before), adding up over a story .82 / .78 (.46 / .52), **concluding what nobody said .68 / .58 (0 before)**. 47 of 78 talks as somebody types them (30 before). Still weak: several steps written down, library, wording never met of the plainest kind.

**2027-01-01:** the chat lives on the web and remembers from one day to the next; two new exams, adding up over a story (.46 / .52 of pairs today) and concluding what nobody said (0 / 0 today).

**2026-12-31/2027-01-01, built and not trained:** while it speaks it walks through the trees of what it read and builds on them (`src/naomi/walk.py`); memory as one web in layers, in which trees meet in what they have in common (`src/naomi/web.py`): 18 of 18 village questions reach what they need in one step at a time, looking at 8.7 of 6,512 sentences.

**2026-12-31: it finds the sentences it needs itself** (`src/naomi/seek.py`): both of a pair right in .86 with words never met and .56 with wording never met, nothing given; 39 of 50 talks as people type them (20 the day before). An audit found no leak and much that is easy: see the ledger. Stored sentences can be asked about (`/read` in the chat): 5 of 20 so far.

**2026-12-31, trained as `clause_2026-12-31e` and no better (38 of 50 typed talks for 39): it doubts 6 of 15 wrong replies and 1 of 39 right ones, but saying it again does not help yet; 31c stays in the chat.** What was built: what it makes itself lies where words lie, it practises making every word, and it judges what it is about to say and says it again (`sense`, `spoken` in `src/naomi/clause.py`). The run before it (`clause_2026-12-31d`) ran out of memory and gave no net.

---

## 5. Reason — executor / multi-step inference

**What it means.** A small learned executor over typed registers (addresses,
vectors, scalars, candidate sets) that chains ops — one op's output feeding
the next op's input — rather than a single fixed program per clause. D1: hard
(straight-through) selection for memory-key addresses; soft selection only for
distributions/scalars. D2: the GRU's self-loop carries only control signals
(previous op, step, register types, scalar margins), never register data — a
strict split so the controller can't shortcut by reading the answer directly.

**Code archived (2026-11-14):** the executor, op library and learned controller are under `consciousness_transformer/archive/` (`src/nsm_ct/executor.py`, `ops.py`, `mind/`); the results below stand as historical and are to be re-attached on top of the minimal loop (reasoning model learning a set of operations over the memory graph, tensors as its view; to be tested, not settled).

**Status: in progress.** The op library and the deterministic executor (the
VM the controller governs) are built; the symbolic floor (forward-chaining +
unification) reproduces gold answers. The learned controller's navigation
policy is proven on synthetic multi-hop and backward-chaining tasks. Whether
chained op-selection generalizes compositionally to a new task via
leave-one-program-family-out (LOFO) is Phase 2's first gate and has run twice
with a mixed verdict.

**Proven, with numbers:**
- Multi-hop reasoning that reads its own output cracks depth: held-out depth-3
  reaches ~0.97 with adequate hops.
- Backward (goal-directed) chaining takes ProofWriter depth-2 from 0.48 to
  ~1.0 (`consciousness_transformer/archive/README_pre_refactor.md`).
- LOFO gate #1: inconclusive as instrumented (two full-gap recoveries, four
  gap-less cells, one oracle inversion). LOFO gate #2, after an instrumentation
  repair: **GO** — 4/4 informative cells captured 100% of the oracle-floor gap,
  tracelessly (`RESEARCH_NOTES.md`, "Executor LOFO gate" entries).

**Open.** Learned when-to-stop (adaptive halting) is still maturing. PROVENANCE
and FORCE are deliberately not selectable ops. The Advice Test (acquiring a new
task purely by explanation, zero retraining) is a far-endgame target, not
scoped yet.

**Next.** No specific run in flight; the design is `dev/design/EXECUTOR_DESIGN.md`
(D1/D2 and the full decision set), read-ordered behind `dev/design/TRACK_C_DESIGN.md`,
`dev/design/OP_INVENTORY.md`, and `dev/design/MIND_INTERFACE.md`.

---

## 6. Speak — decoder / surface realization

**Status: LIVE (`NaomiDecoder` + `NaomiOrderer`, `consciousness_transformer/src/naomi/decoder.py`, `src/naomi/orderer.py`).**
Replaces the earlier `function_vocab` copy/memory-frame decoders with a deterministic USVS-aware word realizer (`en_lexicon.json.gz`, morphology & closed-class operator mapping without English word lists in code) paired with a learned syntax orderer (`runs/naomi_orderer/usvs3_best.pt`). Decodes both extracted subtrees and synthesized USVS node vectors (`roundtrip_tree_cosine` / `roundtrip_meaning = 0.6303` on 250 test rows; ~0.02 ROUGE-L realization gap vs raw extractive subtree `0.2618` vs `0.2837`).

**2026-12-30: a chat from English to English** (`talk.sh` / `talk.bat`, `scripts/talk.py`) with the clause net: 41 of 70 new talks right word for word. `talk.bat` not yet run on Windows.

**Historical record (`2026-10-16` hold & earlier archive):** The original `function_vocab` realizer memorized `2,047` content words (`train 0.79` vs `dev 0.16`); `dev/design/DECODER_MEMORY_DESIGN.md` remains archived/superseded on `archive/`.

**Next.** Keep surface realization decoupled from reasoning; improve USVS tree realization fidelity as compositional thought-tree outputs (`THOUGHT_LOOP_DESIGN.md`) come online.

---

## 7. Any language — grammar swap / Spanish freeze test

**What it means.** The decisive falsification test of the knowledge/policy
separation: map a Spanish lexicon onto USVS, author a Spanish grammar, and
test reading comprehension with the trained reactor **frozen** — zero
retraining. Sense signatures are keyed to WordNet synset IDs, not English
strings, so a correctly-perceived Spanish sentence should be invisible to the
frozen mind; any gap localizes to perception (parser/lexicon/role-map), which
is inspectable by construction.

**Code archived (2026-11-14):** the curriculum-scale freeze test code is under `consciousness_transformer/archive/`; its results stand as historical and are to be re-attached on top of the minimal loop. The parser/grammar-swap pieces (`quantum_parser`, `encoder_model.py`) are live.

**Status: working at curriculum scale, not yet at real-text scale.**

**Proven, with numbers:**
- Stage 1 (curriculum-scale freeze test): the interlingua claim holds at the
  stream level (`RESEARCH_NOTES.md`, M-ES1).
- The grammar-swap acceptance test (EN-trained encoder, frozen weights,
  evaluated on Spanish records) transfers on one metric
  (`dev/reports/SWAP_TEST_RESULTS.md`).

**Open.** The decisive, real-text-scale version of the test
(`dev/design/ROADMAP_LONG_TERM.md`, "The Spanish Freeze Test") is sequenced *after*
English real-text comprehension reaches its own ceiling — i.e., it waits on
"Answer from memory" landing a real number first. The far-future
"Grammar-as-Memory" arc (grammar rules as addressable, inducible memory rather
than static files) is unscoped design, not in progress.

**Next.** Nothing in flight; blocked behind "Answer from memory."

---

## Decisions log

Dated owner/lead decisions, by topic (not by M-number). Pull requests and
ledger entries should cite the topic, matching the headings below.

- **2026-08-11 — memory schema (M57).** Attribute facts are ordinary writes
  into the `entity (x) relation (x) value` tensor (`e_instance (x)
  attr:<name> (x) value`); the instance registry is an index only (minted
  atoms, id -> vector), no knowledge lives in it; provenance is a
  membrane-side append-only log, one record per gated write (it cannot live
  in the tensor — superposition destroys the audit trail).
- **2026-08-30 — long-term memory.** Separate LTM tensor with additive reads,
  STM-only writes; identity linking through the existing resolver contract
  (`from_ltm` feature + `link_threshold` dial); consolidation as a named
  substate event (READING -> WIND-DOWN -> CONSOLIDATE) gated by `trust_ltm`
  on provenance; the consolidate op is tier-generic so truth-memory promotion
  can reuse it later. See `dev/design/LTM_DESIGN_BRIEF.md` §5.
- **2026-08-30 — executor.** D1: hard (straight-through) selection for memory
  keys (Addr); soft selection only for Dist/Scalar types. D2: the GRU
  self-loop carries only control signals (prev op, step, register types,
  scalar margins), never register data (the Harvard split). Track A stays the
  tournament baseline; LOFO is Phase 2's first gate; PROVENANCE/FORCE are not
  selectable ops. See `dev/design/EXECUTOR_DESIGN.md` §6.
- **2026-08-30 — the sprint clock is dropped.** The Aurora compute deadline no
  longer governs sequencing (Aurora may not happen; that's acceptable).
  Standing priority order from that point: stop requiring minimal episodes
  (long, many-entity discourse) -> make memory comprehensive for the v2 design
  (provenance, morphology, inverse queries, capacity curves, episodic LTM) ->
  then the real-prose test. See `dev/archive/AURORA_SPRINT.md`.
- **2026-10-16 — encoder unfrozen.** Keep finalizing the encoder (close to
  done): retrain on gold rebuilt with the fixed clause extraction
  (`encoder-gold-v6`, in flight), beat the POS cheat baseline clearly, confirm
  with a second seed.
- **2026-10-16 — decoder stays on hold.** It confabulated; believed cause is
  immature memory recall, not the decoder design. Revisit only after memory
  recall / end-to-end QA from memory is proven. The system must abstain
  rather than make up an answer, always.
- **2026-10-16 — docs reorganized by goal.** Progress is tracked against the
  seven goals in this file, not against M-numbers. New ledger entries are
  titled "`<Goal>: <result>`". Old M-numbers remain findable via
  `consciousness_transformer/dev/archive/MILESTONE_MAP.md`.
- **2026-11-14 — `master` is the mainline.** Fast-forwarded to the
  `integration-2026-11` cleanup branch; feature work branches off `master` and the
  director merges it back. The director session has push permission via repo
  `.claude/settings.json` (normal pushes allowed; force-push and branch deletion denied).
- **2026-11-14 — next-step planning handed to a fresh Fable session after
  this cleanup.** This integration (branch `integration-2026-11`: October's
  nine unmerged branches plus `encoder-vs-parser`, encoder v6 landed on two
  seeds, the e2e spike's inconclusive result, the CLAUDE.md/README ops
  rewrite, the branch inventory and root tidy below) was done by a Sonnet
  routine so a fresh Fable session could read the repo cold from one
  branch and decide what's next for "Read" (the downstream teacher-vs-
  encoder-episode comparison the `encoder-vs-parser` result motivates) and
  "Answer from memory" (the full-scale e2e re-run) without first having to
  untangle ~95 branches. See `BRANCHES.md` and
  `consciousness_transformer/runs/ARTIFACTS.md`.

- **2026-11-14 — minimum viable codebase; archive the rest.** Owner
  direction: refactor to a minimum viable codebase, archive the rest, stop
  building on half-working curriculum-era code. Heavy validation/gating is
  deferred while the work is this experimental: one cheat baseline per
  reported number is enough for now. See `consciousness_transformer/archive/README.md`.
- **2026-11-14 — encoder is the future parser; senses are passed up.** The
  encoder is a learned parser driven by the grammar file and will probably
  replace the deterministic parser. Word-sense choice needs feedback from
  memory, so the reader passes candidate senses up rather than committing.
- **2026-11-14 — memory is one multi-layer graph.** Meaning trees in layers
  (fact / long-term / short-term / current — working names, not law), whose
  nodes are also tensors. The reasoning model is expected to learn a set of
  operations over that graph, with tensors as the view it sees (to be
  tested, not settled). Live in `consciousness_transformer/src/naomi/memory.py`.
- **2026-11-14 — what "taught" means; canonical path.** "Taught" = teaching
  it how to think through specific things, teaching new words, having it
  correctly identify facts. Path: finish encoder/decoder, then teach it K-12
  lessons to build the mind up to reasoning over its own data, then hold a
  conversation — deliberately loose, open to discussion.
- **2026-11-14 — decoder stays on hold** (unchanged from 2026-10-16).
- **2026-11-14 — director may push to `master`.**

- **2026-11-14 — no hand patterns; answering is learned; encoder+decoder
  train as a pair.** Hand-written language patterns in code and a rule-based
  answerer are antithetical: the second-pass "question-side fixes" and
  `recall.py` were removed the same day (kept under
  `consciousness_transformer/archive/naomi_scaffold/`; their benchmark
  numbers are a signpost of what trees must contain, not a system result).
  Language rules live only in grammar files. The encoder only parses; the
  consciousness model learns to answer from memory. Encoder training
  signals, in the owner's words: (1) how correct the tree is, as a
  percentage with specific feedback (clause dropped, what is missing);
  (2) paired with comprehension, checking the answer state in USVS;
  (3) plus the decoder, natural-language answer to a natural-language
  question; (4) encoder+decoder round trip, same text in and out. Chosen
  direction: train encoder and decoder together (4) with the middle tree
  validated independently (1), to break the chicken-and-egg between them.
  This lifts the 2026-10-16 decoder hold for the round-trip role only.

- **2026-11-15 — function words live in USVS (design approved).** Meaning
  lives in USVS only; primes are a starting set, special dimensions may be
  added. Function words are a closed class defined per language as data
  (`quantum_parser/lexicons/<lang>.json`) and placed on named dimensions:
  the 26 prime dimensions that were empty by accident (a shared stopword
  list) are filled, and seven are added (KNOWN, UNKNOWN, GOAL, SOURCE, AND,
  MALE, FEMALE). Negation is a graded dimension (0 not negated .. 1 fully).
  Operator dimensions are filled only by closed-class words — content words
  such as "unhappy" get no negation value, and the existing content-word
  placement and antonym design are not touched. Every word is a node in a
  nested tree: the tree gives scope, the dimensions give degree. Numbers
  are treated as names for now (later probably a math language); idioms are
  facts in memory. This supersedes the 2026-09-07 D3/D4 decisions
  (quantity/additive/focus as structural labels; I/YOU outside USVS), the
  preposition-to-role table, and "USVS is settled" for the closed class
  only. Gold and encoder must be rebuilt on the new tree format. Design:
  `consciousness_transformer/dev/design/FUNCTION_WORDS_IN_USVS_PROPOSAL.md`;
  background: `dev/reports/LIT_FUNCTION_WORDS_SEMANTICS.md`,
  `USVS_DESIGN_HISTORY.md`, `USVS_FUNCTION_WORD_AUDIT.md`.

- **2026-11-15 — USVS content-word placement is under review (planning
  only; nothing changed yet).** Diagnosis and alternatives:
  `consciousness_transformer/dev/reports/USVS_CONTENT_DIAGNOSIS.md`,
  `USVS_ALTERNATIVES.md`. Owner rulings so far: degree and negation words
  may act on a word's position on a dimension as well as having their own
  operator dimensions; "minimum" means fewest dimensions overall, judged by
  every dimension earning its place; dimensions may be derived from the
  relation graph and named afterwards (an LLM may label them); finding the
  space may involve training as long as it is transparent, has provenance
  and is reproducible — not opaque random weights; a new version is
  probably built beside the frozen 607-dimension space, replacing it only
  if it wins. Owner idea under test: each dimension stores an importance
  (weight) and a position (value) per word. NSM primes are judged a poor
  basis for content words in a flattened space; they stay for closed-class
  and operator words. Working rule: plan heavily, identify issues and
  alternatives before implementing; use cheaper agents and fewer at once.

- **2026-11-16 — encoder-decoder pair method approved.** Encoder outputs
  each word's head and relation; decoder v1 produces word order from a
  tree; stage B is self-training with the grammar, the parser and the round
  trip as referees; the parser's unconnected pieces are treated as unknown,
  never as targets. `consciousness_transformer/dev/design/ENCODER_DECODER_PAIR_PROPOSAL.md`.

- **2026-11-17 — treebanks as pre-labelled examples.** The stage-B referees
  could not tell right added links from wrong ones, so the missing evidence
  about how clauses connect is taken from human-annotated treebanks,
  converted into the project's tree format by a data table (no words in
  it; the same table runs on Spanish). Owner condition: this is only a
  source of pre-labelled sentences for learning to encode and decode — it
  must not become a way of hand-coding how a particular language works.
  The project's grammar remains the definition of the format and wins
  wherever its parser commits; converted links are used only where the
  parser is silent. Treebank data is fetched by script and not committed.
  `consciousness_transformer/dev/reports/TREEBANK_TEACHER_FEASIBILITY.md`.

- **2026-11-17 — consciousness v1 approved** (`consciousness_transformer/dev/design/CONSCIOUSNESS_V1_PROPOSAL.md`).
  Answers by pointing to a memory node (speaking stays parked); trained on
  the answer only, one step first, then several; MCTest and FairytaleQA
  stand in for K-12 lessons (no particular K-12 source chosen); first
  operations find / follow / compare / answer / abstain. Owner caution:
  do NOT lock the system to basic sentences — it must show generative-
  grammar behaviour (finite means, unbounded sentences by composition).
  So short sentences are where training starts, not a limit: every result
  is reported by sentence length, and generalisation from short to long
  (train on short, test on long) is an explicit test.
- 2026-11-17 — consciousness v2 approved (`dev/design/CONSCIOUSNESS_V2_PROPOSAL.md`): v1's pick-a-node-then-map-to-option test judged broken by the owner. Full chain encoder -> thinker -> decoder, answer scored as TEXT (ROUGE-L + tree score % with reasons); thinker trained toward the reference answer tree, then on the final text score; answer words from story/question only for now; decoder also chooses words from meaning (reported beside order-only); short sentences first as a widening weighting, all lengths always reported.

- **2026-12-12/13 — USVS-3 `MindLoopNet` (`v6` -> `v7` -> `v8` direction).** Tree-first `MindLoopNet` over layered `Memory` + deterministic `NaomiDecoder`/`NaomiOrderer` surpassed the word-overlap cheat baseline (`0.2618` decoded / `0.2837` subtree ROUGE-L on all `1,007` FairytaleQA test rows, `0.84` wrong-passage abstain). Owner direction (`2026-12-13`): avoid dataset-specific inference workarounds (like FairytaleQA answer-length caps); evaluate outputs in USVS meaning space (`score_pair` + `tree_usvs_cosine`, gold answer tree vs re-encoded generated answer) alongside ROUGE-L, and fix `LAYER_FACT` episode masking and `graft` supervision cleanly at the architectural/training level.

## Ops rules

The working agreement (who writes code, agent discipline, training-run rules,
the cheat-baseline and held-out-atom laws) lives in `CLAUDE.md` at the repo
root — read that for how work actually gets done here. This file is *what*
the project is trying to prove and where it stands; `CLAUDE.md` is *how*.
