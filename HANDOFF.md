# Where things stand (2026-12-28, evening). Read this after `RULES_AND_GOALS.md`.

**Branch** `Claude_Redemption`. No GPU is rented. Notes: the last three sections of `consciousness_transformer/RESEARCH_NOTES.md`.

## What is being built now
Third layer of `dev/design/MODEL_DEFINITION.md`: the mind says whole replies in practice conversations.
- `src/naomi/maker.py`: the mind. Every piece of its draft is a USVS point of its own (729 numbers), any point. It is no node finder and has no list of words (owner, 28 Dec: "the decoder should handle the lookup and resolve step; the mind should basically just be manipulating usvs objects as it pleases"). Names are IDs.
- `src/naomi/words_near.py`: the decoder's first step, the nearest of 92,730 meanings and 170 small words.
- `scripts/replies.py` makes the practice, `scripts/train_maker.py` trains and shows (`--watch`), `colab/maker_run.sh` runs it on a rented GPU.

## Last trained result (runs/maker_2026-12-28): every mark missed
Both of a pair right: new words .18 (mark .70), new wording .12 (.55), opposites nobody said 0 (.30), never says .24 (.02), puzzles .74/.79 (.90/.80). It nearly always says yes and never "I don't know".

## Built since then, not trained
Half the work for a training step; the help goes away by itself, kind by kind; a step that holds the draft against what was told. All 320 tests passed.
A run of 30 minutes at most (the owner's limit) was begun on 28 Dec at about 17:05 and stopped by him after four minutes: nothing came of it. The command, for about 15 minutes of practice and under 30 of the machine:

    NAME=naomi-maker GPU="L4 T4" LONGEST=1440 SCRIPT=scripts/train_maker.py bash colab/thinker_run.sh PACK OUT '[["w128", 15, "--every", "5", "--limit", "80"]]'

To compare: the version before had 0 on new words after 10 minutes and .04 after 20. **Ask the owner before every rental.** A launcher that is stopped by force does not give the machine back: check with `colab sessions`.

## What is not in the repository
- `mind_space.npz` (179 MB, sha256 begins fefbef3c8f205830): the readable USVS 5, 677 numbers for 117,659 meanings. `scripts/replies.py --plain` needs it.
- `maker2.gz` (109 MB, sha256 begins 8480db0ccbd9c562): the practice, ready to train on; with it `mind_space.npz` is not needed to train.
- `direct.gz` (15 MB): the puzzles, for `--beside`; `scripts/steps.py --pack direct.gz --pairs 42000 --tests 1400 --plain mind_space.npz` makes it again.
They are too big for GitHub, and USVS 5 is made from sources with share-alike licences (Wiktionary, ConceptNet): whether and how it goes public is the owner's to decide. They were on the machine of the chat of 28 Dec (`/home/claude/usvs-save`, `/home/claude/walk`).

## USVS 5 (`dev/usvs5`)
Scripts as they were (they ran in `consciousness_transformer/scripts` of another copy and expect their sources there), hand-written pairs, marks, and what the two looks at the locked halves gave. **Both locked halves are used up**: a new version needs a new locked test.
Built from WordNet, Wiktionary, ConceptNet, AscentKB, Visual Genome, GenericsKB, Simple Wikipedia and the Glasgow ratings, in this order: build_axes, read_kinds, read_sides, resense, gather, match_wik, open_wiki, facts_of, fold, fold_net, place, settle, settle2, relevant, strength, kind_dims, readable, save_readable, save_usvs5.
Readable, 479 qualities: right among the first five in .387 of the locked BATS sums, word2vec .435; SimLex .475, word2vec .394. Weak: price, heat, height, wetness, opposites that WordNet does not have. It is used by the crawler and the maker only; the encoder and decoder still run on the old USVS.

## Open
Two facts at once; opposites; "red ball" as one point that the decoder splits; which of several words with one meaning the decoder says; keeping to memory layers; look-up; real text.
