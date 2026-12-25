# Audit of the mind, its data and its measurements (swarm/audit-mind)

## Broken by the many options, and mended
- **Comparison points.** Exact shares of the parts of speech went into the point that stands for a word when words are compared, so every occurrence was a point of its own, and all are compared with all. Six tales (16,758 words): 8,781 points, now 3,051. For all tales the old way would have needed about 300 GB. Shares count in quarters for that hint; the meanings that the mind chooses from keep their exact shares.
- A word unknown as one part of speech, in a form that says something, lost what else it may be. Kept now.
- **Without `--back` the mind never chooses among places.** They then only blur the links.
- Swapped-in puzzle words had nothing else that they may be. They were the only words like that, and the answers are among them. They now carry what the encoder gives them.
- `have, be, not` do not tie statements together in memory: words with a meaning of ours are left out of retrieval, as before.
- Not mended: `Grapher` puts the form of the likeliest part of speech on the others too ("left" as an adjective gets BEFORE). A name as the *less* likely part of speech is not handed on, as it has no meanings (`trees._open`). `marked.chosen_right` picks the best single pair of place and relation, not the best place; `marked` teaches places only.

## Labels
Puzzles read by hand: 30 of each of six older kinds and 28 of the deeds (208), and 12 of `settled`; fewer than the 200 of each kind that were asked for. Wrong English or labels: "Afterwards her borrowed the apple" and "sent the grandmother it" (one each in 30 of `things`); one thing with two likes; "is she carrying it?" after she bought it; "every animal ..." beside a rabbit called "maybe" (from the code, not seen in the sample). All mended. Nothing wrong seen in `order`, `whom`, `acts`, `unclear`, `deeds`.

Stories: 100 questions by people and about 60 hidden ones, dev part, trees of the encoder of 23 December (rates are judgements by one reader):
| | wrong | doubtful |
|---|---|---|
| people, answer in reach (about 65) | about 1 in 8: "one" of "one of her golden shoes", "young", "sir" | about half: the answer is a clause, and the label is its top verb |
| hidden, answer in reach (about 45) | about 1 in 10: "one", "time", "others" | about 1 in 6: the rest of the section does not settle it |

Mended: an answer word that the question says itself no longer counts (89 of 7,104 questions lose a word, 206 are left out). So numbers on stories are not exactly comparable with those before.

## Leaks and baselines
Train and val tales share no text (8-word sequences: at most .004 of a val tale). The kept model is chosen on questions used for nothing else, but by a measure that rewarded silence under `--honest`; now by the word it points at. "The fifth it is surest of" counted being sure of not knowing; mended.

Without understanding, dev, right word where the answer is in reach:
| | people | hidden | whole story |
|---|---|---|---|
| commonest participant (reported so far) | .036 | .116 | .020 |
| commonest that the question does not name | .044 | **.148** | .026 |
| first new word of the statement that shares most with the question | **.137** | .034 | **.161** |
| round 8, `once` | .293 | .349 | .293 |

So the fair distance is about two to one, not nine to one. `check_stories.py` prints all six.

Puzzles, how (yes, no, maybe, not known) guessed from counts on 20,000 others, 4,000 tested: by the form of the question alone .53, by which kinds of statement share a word with it .73 (`unclear` .98, `deeds` .88, `rules` .80, `order` .50, `settled` .50). It leaves the word aside, so it is not the same measure as "right", but .787 of round 8 is not far above it. The chains are the honest number.

## Going back
The gate moves only the choice; the second reading happens whatever it says. `unclear` can be settled in one look, so nothing needed the gate. New kind `settled`: which reading is right follows from a chain of up to three rules. It makes going back useful; it cannot prove that it is used, since the answer can also be reached by thoughts alone. Compare a run with and without `--back` on `settled`.

## Speed
CPU, one thread, 16 graphs, 8 steps, `--back 3`, forward and back: stories 5.3 s with all options (88,563 ways), 5.0 with few (6,442); puzzles 2.3 s (the first call, with few, was a warm-up and is no comparison). `--back 3` reads all three times, `--back 4` twice. Not measured on a T4. A story question is 57 to 105 KB in memory.

## The dials
| dial | what exists | does turning it work? | honest? |
|---|---|---|---|
| carefulness | `data/worth.json`, applied after the answer | yes for a mind trained with `--honest`; hardly for one without | right if its chances are; the mind itself does not know the dial |
| time | `steps`, a cap | on puzzles up to 8 steps; not on stories | no: the mind is not told, and works on after it has stopped |
| explaining | `ask.thoughts`, printed where a part is above .3 and a value above .5 | no dial | a workaround |
| talkativeness | nothing | | |

`round8 once` (300 questions), wrong words of all from bold to careful: .697, .223 (normal), .103, .047 (careful), .023. `loop_2026-12-23b`, trained without `--honest` (60 questions): .650 normal, .583 careful; it holds .94 likely what is right in .31.
Steps 1 / 4 / 8 / 16: `once` stories .292 at every one, puzzles (150) .473 / .560 / .553 / .553; `loop_2026-12-23b` stories .242 / .333 / .333 / .333, puzzles (60) .400 / .817 / .900 / .900. **On stories the ten-minute mind does not think: its first look is its answer.**

**One mind that takes the dials (`train_mind.py --dials`, with `--once --honest`).** Two numbers from 0 to 1 are drawn for every example and given to the thinker before its first look.
- *Careful*: `how` stays what it holds to be so, learned as before. A small part turns that and the dial into what it *says*, and pays what the best thing to say would have been worth more. The price runs between `bold` and `careful` of worth.json, which is then only its pay while learning; no table is asked afterwards.
- *Time*: a step costs up to .1. When it is used it stops once it has more likely stopped than not, and works no further.

With true chances a table is already the best rule, so learning can only match it at the last step. What it can add: the dial reaches the thinking itself, and it can make good for chances that are off. Checked: on made-up beliefs the small part learns to claim and guess less as the dial rises, losing under .05 against the table; training, saving and `check_stories.py --dials` run on real graphs. Not shown: that a trained mind gains by it.

**Explaining (design).** A listener, the same weights without the story, gets the question and the thoughts that are told, and must reach the answer. Loss: the listener's, plus a price per told thought set by the dial. What to tell is learned by what makes another understand, not by which thought weighed most.

**Talkativeness (design, the owner's idea).** Each section has several questions that people asked. Give the mind the section and one of them; it learns to point at the words of another question and its answer, with a pointer like that of a thought. It says a guessed idea when its chance of being asked is worth the price that the dial sets, learned like `dare`. Needs the decoder to be heard; the training needs only the data we have.

**GPU job:** the run in use with `--dials --back 4`, against the same without `--dials`, 25 min each; then `check_stories.py --dials 0 .5`, `1 .5`, `.5 0`, `.5 1`. It passes if wrong words fall with the first dial, steps rise with the second, and the best word is not worse.

## Not from here
Two tests of the USVS schema fail in worktrees: the committed `data/usvs/usvs_meta.json` is of version 3 (17,334 axes), while `usvs.npz` is of version 4 (32,576). In the main worktree the file is marked "assume unchanged", which hides it. The loader takes the names from the npz and warns, so results stand, but a fresh clone has the old file.

## Does it choose better than the encoder? (`scripts/marked.py`, rewritten)
`--read` writes paragraphs with what people marked: place, relation and part of speech from treebanks, meaning from SemCor. `--check MODEL` lets a mind read each paragraph without a question and compares its last choice with the encoder's likeliest one, word by word, wherever the marked reading is one of several. It says in how many they differ and who is right there, how likely that is by chance, and in how many documents the mind is better. A place counts with the weight of all its relations together.

Tried on three GUM test documents, three of AnCora and two of SemCor, with a mind that had eight training steps, so only the encoder's numbers mean anything: GUM place .854 (2,305 words; .681 of the 968 where its first is below .9), relation .827, part of speech .938; SemCor meaning .537 (1,739 words). AnCora gave only 60 words. The mind changed 2 parts of speech and 13 meanings, none for the better.

- **Dials and `--back` get in each other's way.** With dials a mind stops, in use, once it has more likely stopped than not. By the usual rate of stopping (.25 a step) that is step 3, before `--back 4` comes. The tried mind never went back. Use `--back 2`, and look at the line "it went back to".
- SemCor is no fair ground: how common a meaning is was counted on that very text, for the encoder's order and the mind's start alike.
- `marked.py` and `train_trees.py --part` took every AnCora sentence for a document of its own ("-s12"). Mended; without it, halves would have shared documents.

**Is there a sound way to train choosing? Yes, two.**
1. *Now, without a GPU:* files no encoder learned from: the dev parts of the four treebanks, EWT and GSD test, and LinES, ParTUT, PUD and GUMReddit. The dev parts helped to choose the encoder, which is a small debt. PUD, LinES and ParTUT are marked in slightly other ways. GUM and AnCora test stay for the check.
2. *More text:* two encoders, each trained from nothing without one half (`--part 0/2`, `1/2`), each reading the half it has not seen (`marked.py --only`). Both nets must be new; to go on from the one in use would bring back what it has seen. Such encoders are weaker, so the mind learns on more mistakes than it will meet; five parts instead of two would lessen that and cost five trainings. The counted word lists still come from all the text, a small leak.

Then `train_mind.py --marked FILE` mixes the paragraphs in with the stories (checked: six steps on six paragraphs, loss 2.33 to 2.18). Begin with 1. An earlier trial on 5,827 sentences learned them by heart, so judge by the documents kept apart.
