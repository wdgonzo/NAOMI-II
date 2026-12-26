# NAOMI: the goals, the rules and the marks (owner, 2026-12-25/26)

**Read this first, and again whenever the work was summarised or picked up by somebody new.** It comes before `CLAUDE.md`, `GOALS.md`, `README.md` and all older notes where they differ. Only the owner changes the goals, the rules, the fixed test or a mark. A mark that was set before a run is never lowered after it; a missed mark is written down as missed.

## The point
A system that can actually converse. It has background knowledge, learns new words, works out its own rules, and is no next-token predictor. It answers from what it has stored or been told: it can be wrong, but what it says must come from there, and where it came from can be followed. **Knowing lives in storage; thinking is what gets trained.** That should let it stay small.
1. **Encoder**: text -> meaning trees in USVS (WordNet for the senses). Hands on every grammatically valid reading, with weights. Goal: in 98% of sentences the whole right reading is among them, as a whole, not in loose pieces.
2. **Memory**: temporary (lasts the whole conversation), short-term, long-term, facts, words, and rules that it learned. The mind is told which one a thing comes from.
3. **Mind**: loops over trees and memory and writes its own trees.
4. **Decoder**: trees -> text, in any language. All languages share the same trees.

## How the mind must work (owner's words, in short)
- **A state machine.** It loops, each step choosing: look something up, write, correct a thought, read again, reply, ask. It goes on until it is ready to reply or sure that it does not know. The limit may be crazy high; time running out is no answer. **It has to learn to give up and say that it does not know.**
- **It generates.** Thoughts and replies are trees of free USVS vectors, not pointers at words and not labels. Yes, no and maybe are ordinary meanings. One vector may be "red ball"; the decoder splits it. Things that only describe can go into one vector; who did what to whom stays in the branches.
- **Names** go by an ID, with some base information in USVS.
- **It builds from information that can be changed** (memory), not from facts in weights. No gate that forbids; links only show where something came from.
- A slightly blurred vector is the decoder's job to clean up. A clear but wrong one is the mind's to catch by another loop.
- Which things are kept in memory, and where, is for the mind to learn.

## Rules
- No fallbacks, workarounds, hand-written language patterns or arbitrary caps. It belongs in storage or in the model.
- The mind's code never names a USVS dimension. Only names and unknown words get an ID; all else goes by meaning.
- Caution, guessing, asking and giving up are learned. **No hand-written table of what mistakes cost.**
- A new word may be learned from use, with very low confidence at first. The language of a text is a probability, never a lock.
- Look for shortcuts and training wheels that give false confidence. A training wheel that is needed must come off again, and the scores must hold without it.
- One thing after another, no subagents. **No training on the CPU** (dry runs and tests of a few steps only). GPU: Colab CLI, T4 or L4 only, 3 hours at most per session. The owner signs in. Never buy compute units.
- **Do not waste GPU time**: everything is prepared before a machine is rented, the data lies on the GPU, a one-minute trial first, it stops by itself when it gets no better, and the machine is given back however it ends.
- Never touch `main`. Work goes to `Claude_Redemption`. All tests pass before a push.
- The repository is public: never commit licensed text (FairytaleQA, treebanks, books, MCTest), sign-in tokens or the like. Never use the FairytaleQA test split.
- Talk to the owner in plain words, with real questions and answers, not only percentages. Say what failed.

## The fixed test
100 pairs of short conversations; in a pair one thing changes and the right reply with it. Main score: **both of a pair right**. Two marks for a reply: is the answer right, is it a proper reply. Approved by the owner on 2026-12-25 and frozen: sha256 of `naomi_test_v1.json` begins `4451696314ee`. It is NOT in this public repository and never in training; no design is tuned on it; **each finished version is scored once**. Day-to-day work uses the practice talks (`scripts/talks.py`).
Baselines: word matcher 11 pairs, always yes 0. The mind of round 12 (at `fbea7d6`): **15 pairs**.

## The plan, and what counts
| step | passes if | if not |
|---|---|---|
| 0. Clashing words apart, practice talks | the encoder reads as before | **done** (.936 before and after) |
| 1. Decoder says free vectors | 95% of unseen blends; 45 of 50 short replies make sense when read | blends 99%: met. Replies 42 of 50 from free vectors (one word), 49 from trees: just missed; good enough to build on, not finished |
| 2. Small mind: whole replies, "she", what changed | both of a pair right in 70% of practice pairs with unseen words; at least 15 points worse when nothing is written down; 256 wide only if .05 better than 128 | mark its thoughts at first, then take that away. After two failed trials: note it for the owner |
| 3. Knowing when to stop | longer on harder questions; says so in 90% of those that cannot be answered; gives up wrongly in under 10% of the rest | train stopping apart from thinking |
| 4. Whole mind, all ten groups, then the fixed test | **50 of 100 pairs** | the weakest groups say what to mend before anything gets bigger |
| 5. Real text, then a slice of Simple English Wikipedia in the fact layer | set before it begins | |

Later, on purpose: more languages, learning words from use, the licensed files still in the history (`runs/gold_v7.jsonl.gz`, `data/k12_samples/mctest`): the owner knows and will decide.

## Night of 2026-12-26
The owner is asleep and has said: run by yourself towards these goals, mend what breaks, go as far as possible, use the one sign-in for all runs of the night, and **keep every question for the morning** (`NIGHT_LOG.md`).
