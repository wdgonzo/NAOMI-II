# THOUGHT LOOP DESIGN: a loop that writes to its own memory web

**Status:** December 21, 2026, branch `Claude_Redemption`. Replaces the December 14 version (kept in git history).
Build steps 1-5 of section 10 are implemented; E1 has only been smoke-tested on CPU. Section 12 lists what is built, what differs from this plan, and what is not started.

## 1. Goal

Each step of the loop reads the memory web, writes a new thought into it, and records where that thought came from. The next step can read what the last one wrote.

Three principles:

1. **Weights hold skill; memory holds knowledge.** Training teaches how to find, match, combine and stop. What is true, including general statements such as "if someone loses an animal, they feel sad", lives in memory, where it can be traced, corrected and distrusted.
2. **Nothing is asserted without a trace.** Every node has a source or a derivation. The system may be wrong, but never untraceably.
3. **Knowledge scales with storage; compute scales with the question.** A step touches a bounded set of nodes, however large the store is.

## 2. Where the current loop stands

`UnifiedThoughtLoop` passes messages over a web of sentence trees, tracks which referents reached each node (`wm_reg`), then points at one node and trims around it.

| Capability | Today |
|---|---|
| Vector updates over a linked web | exists |
| Tracking who is who (`wm_reg`) | exists; temporary, discarded after each question |
| Writing a new node | missing |
| Using layered `Memory` | bypassed; the trainer builds graphs directly from cached trees |
| Pronoun links, sentence order, fact lookup | in `MindLoopNet`, dropped from the current loop |
| Weighing confidence | missing |

**Why the output must change.** On FairytaleQA validation, 89% of explicit answers have all their content words in one sentence. For implicit answers it is 8%, and 85% need a word that is not in the passage. A loop that can only trim a stored sentence cannot express those answers.

**Latest run (valid, epoch 2 of 20):** ROUGE-L 0.188 overall, 0.232 explicit, 0.072 implicit; wrong-passage abstention 0.955; mean steps 4.35. For reference, returning the sentence that best matches the question scores about 0.22-0.23 on the same split.

This run tests the parser and the pointer loop. It is **not** evidence about USVS or about reasoning. See E0.

## 3. The core operation: WRITE

Each step does one of three things: **WRITE**, **ANSWER** or **ABSTAIN**.

WRITE adds one small statement to the working layer (`current`):

| Part | Chosen by |
|---|---|
| Head concept | pointer to any node in view |
| Arguments, 0 to R pairs of (relation, node) | relation classifier + pointer; stops when done |
| Premises | pointers to the statements used |

- **Depth:** an argument may point to a node written earlier, so there is no built-in depth limit. The step budget and training set the practical limit.
- **It is a web:** a node may be used by many statements. `Workspace.parents` allows only one parent per child, so WRITE goes to `Memory`, not to `Workspace.parents`.
- **Phase 1 uses pointers only.** "Sad" comes from the general statement that mentions it. Choosing a concept from the wider USVS vocabulary comes later, once pointers work.
- **ANSWER** starts from the question tree and fills its UNKNOWN node with a node from the web, which may be a derived one.

### Example

    given    s1  Anna lost her dog.
    given    g1  If someone loses an animal, they feel sad.
    WRITE    d1  feel(Anna, sad)      premises: s1, g1     someone = Anna, an animal = dog
    ask          How does Anna feel?
    ANSWER       sad                  trace: d1 <- s1, g1

## 4. NSM dimensions as variable signals

The lexicon already separates the three kinds of open slot, with no word list in code:

| Signal | Meaning | Examples |
|---|---|---|
| SOME or ALL | fill this in | someone, anyone, everyone, something |
| KNOWN | look this up; already mentioned | she, he, it, they, the |
| UNKNOWN | the question wants this | who, what, when |
| SOMEONE / SOMETHING | what kind of thing fits | person / thing |
| IF | what is below is conditional | if |

These are **inputs the loop learns from, not rules in code**. A fixed rule would fail: "Someone broke the window" is one particular unknown person, while "If someone loses an animal" means anyone. The word is identical; only its position under IF differs.

### Required changes

1. **Give the operator dimensions their own input.** Pass Block A (the named operator axes) through a separate small projection beside the main USVS projection, so 48 important dimensions are not lost among 17,334.
2. **Pass scope down the tree.** Each node gets the operator dimensions of its ancestors as a second input. This is how "someone" under IF becomes distinguishable from a plain "someone".
3. **Make variables local.** `Memory._web_key` keys closed-class words by sense, so every "someone" in memory is the same web node, `O:fn.en.someone.1`. Unfixed, filling it in one statement affects all of them. Variables need a key per statement: `V:<tree_id>:<token_index>`.
4. **Separate instances from concepts.** Likewise, every "dog" is `C:dog.n.01`. Anna's dog needs its own instance node linked to the concept, or two people's dogs become one dog.
5. **Track variables in the registers.** `wm_reg` is seeded only from names and concept bridges, and bridges skip words with 4 or fewer nonzero dimensions. "Someone" is therefore never tracked. Seed a register slot for each variable and each instance.
6. **Lexicon data edits** (`quantum_parser/lexicons/en.json`):
   - `they`, `them`, `their`: add a singular reading with SOMEONE + KNOWN (keep MINE on `their`). They are currently PEOPLE only, so they cannot line up with "someone".
   - `somewhere`: SOME + WHERE. `sometime`: SOME + WHEN.

"An animal" is also an open slot: SOME comes from "an", the type from "animal". The loop should learn this from USVS category links. WordNet, which those links come from, does not say that a dog is a pet, so a statement about pets would need "a dog is a pet" in memory, and the check does not use such statements yet.

## 5. Trace and confidence

Every statement carries this in its provenance:

| Field | Content |
|---|---|
| `origin` | `source` (read) or `derived` (written by the loop) |
| `source_id`, `claimant` | document and sentence; who says it (narrator, character, author) |
| `premises` | statement ids used; empty for `source` |
| `bindings` | which variable was filled by which node |
| `status` | `stated`, `verified`, `hypothesis` or `retracted` |
| `confidence` | 0 to 1 |

- "The narrator claims X" and "X is true" are different records.
- **Derived confidence** starts as the minimum over the premises. A learned adjustment may lower it, never raise it.
- **Independent support** raises confidence only when sources share no common origin. Ten copies of one claim count once.
- **Retraction cascades:** withdrawing a premise withdraws what depended on it. `Workspace.invalidate` already does this; port it to `Memory`.
- **Promotion** between layers depends on status, confidence and independent support. A `hypothesis` never enters `fact`.

### The check

The loop decides what to write. A small fixed check then labels the result:

- **verified:** the cited premises match the general statement's condition, each variable is filled the same way throughout, and the written statement is its consequence.
- **hypothesis:** anything else. It stays in the working layer at low confidence. It may guide thinking, but it cannot be promoted or stated as fact.

The check compares structure and dimensions, never words. It does not choose what to think, so it is not a rule-based answerer.

## 6. One step

1. **Fetch.** Search the layers with the current thought, not only the question. Take a bounded set (start with 64 statements), including the working layer.
2. **Think.** A few message-passing rounds over what was fetched. The existing vector update and registers are reused here.
3. **Act.** WRITE, ANSWER or ABSTAIN.
4. **Check and store.** Label the write, set its confidence, add it to `current`.
5. **Repeat** until ANSWER, ABSTAIN or the step budget. A small cost per step gives a reason to stop early.

Restore from `MindLoopNet`: pronoun links, previous/next sentence links, word-sense choice.

## 7. Training

| Stage | Data | Signal |
|---|---|---|
| A | generated problems with correct trees (no parser) | correct writes, any valid order accepted |
| B | same problems | final answer only; keep the derivations that pass the check |
| C | same problems as text, through the encoder | final answer |
| D | FairytaleQA and stories | final answer, plus learning general statements from text |

FairytaleQA cannot be stage A. Its labels say which text overlaps the answer, not which steps lead there.

Learning general statements from stories (stage D) means writing one as a `hypothesis` linked to its example passages, then testing it on stories it has not seen. Successes and counterexamples move its confidence.

## 8. Experiments and gates

Run three seeds each. Set thresholds before looking at results; the numbers below are proposals.

| # | Question | Test | Gate |
|---|---|---|---|
| E0 | Is USVS doing work? | same model with (a) real USVS, (b) random vectors per sense, (c) operator dimensions zeroed | (a) beats (b) and (c) beyond seed noise |
| E1 | Can it derive? | two-step conclusions, correct trees, unseen names | at least 90%; writes disabled must fail |
| E2 | Does depth generalize? | train on depth 1-3, test on 4-6 | at least 80% |
| E3 | Is knowledge in memory? | add a new general statement at test time, no retraining | at least 80%; at chance without the statement |
| E4 | Do NSM dimensions transfer? | train on "someone", test on "anyone" and "everyone" | within 10 points of trained words |
| E5 | Does it know what it lacks? | remove one needed premise | abstains at least 95% |
| E6 | Does it weigh trust? | reliable and unreliable sources conflict | follows the reliable one; cites both |
| E7 | Does it scale? | 1,000 to 100,000 statements | accuracy holds; nodes touched per question stays nearly flat |

E1 decides whether the rest goes ahead. If the loop cannot derive a two-step conclusion from clean input, better parsing will not rescue it.

Always report supported answers and abstentions separately. Keep `test.json` sealed.

## 9. Fix first

These distort any result, including the current run:

1. **Word order.** `Workspace.answer_tree` replaces each word's original position with its visit order. With perfect node choices, ROUGE-L falls from 0.72 to 0.62 without a trained orderer, and to 0.64 with the older USVS-2 orderer. Keep the original index for words from a single sentence.
2. **Unknown names cannot be answers.** They have zero vectors, and candidates with zero vectors are masked out. This blocks 13% of "who" answers in validation. Allow any evidence node that has a referent.
3. **Answer pruning.** Kept words can lie outside the chosen subtree. Restrict them to its descendants.
4. **Missing decoder checkpoint.** `NaomiDecoder.load` continues silently when the orderer file is absent. Make it warn, and record it in the results.

## 10. Build order

1. Section 9 fixes, with a regression test for each.
2. E0 on the current model. It is cheap and tells us what USVS contributes.
3. Lexicon edits, local variables and instance nodes in `Memory`.
4. Provenance fields, retraction and the check, with unit tests and no learning.
5. The WRITE step and the stage A generator, then **E1**. Stop and review here.
6. E2 to E6.
7. Fetching inside the loop, then E7.
8. The encoder, then real stories.

## 11. Open decisions for the owner

- May the loop state a `hypothesis` if it labels it as one ("probably sad"), or must it abstain? *Current default: it abstains (`think(allow_guess=False)`).*
- Who sets the starting reliability of a source: you, or its track record? *Current default: whoever stores it (`provenance={"confidence": ...}`), otherwise 1.0.*
- Should working-layer thoughts survive after a question is answered? *Current default: verified ones stay in `current`; hypotheses are dropped.*

## 12. What is built

| Part | Where |
|---|---|
| Section 9 fixes | `thought_loop.py`, `decoder.py` |
| Statements, trace, confidence, retraction, the check | `statements.py` |
| Derived records, retraction, fact-layer guard, statement-local variables, instances | `memory.py` |
| WRITE, ANSWER, ABSTAIN loop | `write_loop.py` |
| Problem generator (stage A) and test panels E1-E5 | `scripts/derive_problems.py`, `scripts/train_write_loop.py` |
| USVS controls (E0) | `--vectors random`, `--vectors random_operators`; also `--vectors random` in `train_unified_ftqa.py` |
| Baseline without writing | `--no-writes` |
| Colab, Kaggle | `colab/Write_Loop_Train.ipynb`, `colab/Write_Loop_Kaggle.ipynb`, `scripts/fair_test.py` |

**Differs from the plan above**

- *Reading uses attention with link biases* (tree, same statement, same referent or variable, USVS closeness) instead of the GRU and `wm_reg`. It batches well on a GPU, and "same referent" links do the job of the registers.
- *Writing order is premises, head, arguments.* After choosing the general statement the loop reads once more with it in mind.
- *Answers are checked too.* An answer must come from a stated or verified statement that says what the question asked; otherwise it is withheld. Reports separate `abstained_itself` from `withheld_by_check`, because only the first shows that the loop knows what it lacks.
- *Every live statement is read each step.* Bounded fetching is not built, so webs should stay under a few hundred statements for now.

**Result (2026-12-22, corrected generator).** Colab T4, 3,000 steps, batch 128, width 192, 400 problems per panel, correct trees, trained on at most three steps. Two seeds (0 / 1) for the first three columns, one for the USVS controls:

| Panel, percent correct | Main | Main, up to 5 redraws | No writes (10 layers) | Random meanings | Random operators |
|---|---|---|---|---|---|
| 3 steps, new concepts | 94 / 95 | 95 / 95 | 100 / 98 | 85 | 97 |
| 4 steps | 98 / 98 | 100 / 99 | 91 / 83 | 72 | 99 |
| 5 steps | 95 / 95 | 99 / 96 | 80 / 77 | 61 | 96 |
| 6 steps | 94 / 92 | 100 / 95 | 75 / 77 | 52 | 94 |
| 8 steps | 82 / 75 | 95 / 86 | 49 / 70 | - | - |
| Broken 5-step chain, wrong category: answered wrongly | 0 / 0 | 0 / 0 | 15 / 17 | 0 | 0 |
| 30 extra distractors | 100 / 100 | 100 / 100 | 100 / 100 | 83 | 100 |
| Highest rate of wrong answers on any panel | 0 / 0 | 0 / 0 | 25 / 28 | 0 | 0 |

What it supports:
- *Writing helps beyond the trained length*, in both seeds. The criterion was set before the run. It does not help within the trained length, where the baseline is as good or better on new concepts.
- *Concept vectors matter.* Random ones cost 6-15 points at trained lengths and up to 42 beyond. The loss is as large on trained concepts, so this shows that the vectors make category matching easier, not that they are what carries over to new words.
- *The named operator dimensions are not needed here.* A random code per word works as well, also on "anyone" and "everyone", which were not in training; sentence structure gives the variable away. The NSM idea for variables is untested by these panels, not refuted.
- *Zero wrong answers is a property of the check, not something learned.* An answer must rest on statements the check verified; what training buys is finding them.
- *Size matters.* At width 96 and 4,000 steps of batch 64 (CPU, one seed) the main model stays behind the baseline on correct answers at 4/5/6 steps: 74/54/47 vs 89/85/77, with 0 vs up to 43% wrong.

Redraws (`think(..., retries=5)`): a thought that fails the check is withdrawn and another drawn from the model. Off by default.

An earlier run on 2026-12-22 is void: each problem had one rival answer with a chain of one or two links, so the last links gave the answer away at any depth and the no-writes baseline scored 99-100% at 4-6 steps. Rival chains now have full length.

Two lessons from getting here. *Names can only be told apart through links*, so link strengths must start large: from a near-zero start the loop chose the right rule and a random person. *An early 99-100% on long chains was a shortcut*: only the person asked about ever had derived statements, so "use the newest thought" was enough. The generator now gives other people derived thoughts too (`_others_think`), and the earlier model fell to 37-85% per step on the corrected problems.

**Not started:** fetching inside the loop (E7), conflicting sources (E6), stages B-D, instance linking from real text, learning general statements.

**Known limits of the check:** one general statement per derivation; a pronoun with two possible referents is left unresolved; "the animal" in a consequence is not linked back to "an animal" in its condition.

**Before real text (stage C):** on two example sentences the rule-based parser attached "an animal" to the wrong verb in "If someone loses an animal, they feel sad", and read the name "Anna" as the WordNet noun `anna.n.01`, a coin. Both break derivations. The learned encoder was not tested on these.

**USVS builds differ between machines.** On Colab the cause was spaCy, which is preinstalled there: the parser replaced its own tagger with it whenever it could be imported, which changed 527 property axes. It is now used only with `QUANTUM_PARSER_USE_SPACY=1`. The runs above used the spaCy build, the same for every arm. Separately, rebuilding from unchanged sources gave 70 different axes and shifted 4,540 positions against the committed `usvs_meta.json`, with the same total, so the existing size check does not notice. `usvs.npz` now carries its own axis names, and WRITE loop checkpoints match axes by name. **Encoder, orderer and mind checkpoints still check only the count**, so load them with the USVS build they were trained on.

## 13. Typed English and large memories (2026-12-22)

Added after section 12: `naomi.lookup` (which statements one question reads), `view` and `assertions` in `naomi.statements`
(what a read sentence states), typed-looking training problems (`Generator(typed=...)`). Results, limits and open questions:
RESEARCH_NOTES, entry of 2026-12-22 "typed English and large memories work end to end".
