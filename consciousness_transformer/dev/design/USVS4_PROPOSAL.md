# USVS 4: a meaning is the sum of its parts (proposal, 2026-12-26; not adopted)

**Why.** The owner asked for a USVS in which king - man + woman = queen, that is still transparent. In today's USVS that sum gives nonsense: male and female are scattered over about ten dimensions, and king/queen, man/woman, uncle/aunt each have a private scale.

**How it is built** (`scripts/build_usvs4.py`, 40 s, no training). A dimension is a meaning, or a pair of opposites with one at + and the other at -.
1. A meaning is made of what it is a kind of and of what its definition says that it *is*. Each part brings its own parts, 0.9 as strong per step. The same part is the same dimension in every word.
2. Which words of a definition say what a thing is, is counted from the definitions, not listed.
3. Two opposites whose parts already set them apart (man, woman: male, female) get no scale of their own.
4. Opposites are alike in everything but what sets them apart. What the dictionary says of the king holds for the queen, unless it speaks of the scale between them.
5. A meaning has a dimension of its own only for what its definition leaves unsaid.

Every value has one way that explains it: `python scripts/build_usvs4.py --why queen.n.02`.

**Results** (first answer right / among the first five; about 42,000 meanings to choose from in my own pairs).

| | today | USVS 3 | USVS 4 |
|---|---|---|---|
| family questions of the word2vec list, 200, sum | .17 / .40 | .14 / .27 | **.75 / .88** |
| the same, only the last word, no sum | .20 / .39 | .19 / .19 | .40 / .79 |
| my pairs, woman of man, test half | .17 / .43 | .15 / .41 | **.60 / .85** |
| the same, no sum | .19 / .38 | .19 / .44 | .32 / .69 |
| my pairs, all ten kinds, test half | .12 / .26 | .15 / .28 | .23 / .37 |
| big + red + ball, all three found again | .82 | .74 | **.91** |
| likeness as people rate it, SimLex, first senses / best | .44 / .49 | .45 / .58 | .40 / .53 |
| likeness and relatedness, MEN | .41 / .48 | .49 / .57 | **.30 / .42 (worse)** |
| which of 15 is a kind of it, things (share of the wider one that is in it) | .86 | .87 | **.70 (worse)** |
| opposite verbs / adjectives with a clear clash on some scale | .99 / .98 | 1.0 / 1.0 | .81 / .95 (worse) |

**To be fair about it.** Settings were chosen on the dev half. The test half was looked at three times: steps 3 and 4 and two bug fixes came after the first look (then .30 / .59), though they were chosen on the dev half and on king - man + woman itself. The word2vec list was scored in several rounds too, never tuned on. Step 4 uses the dictionary's list of opposites, in which king/queen stands. On pairs that are *not* listed (waiter/waitress, prince/princess) it is .61 / .81, against .48 / .76 without a sum: most of that is that the two now lie close, less that the sum works.

**What a sum cannot do.**
- *Opposites.* hot - cold + small = big would need every scale to share one direction, and then hot and big would be alike. An opposite is a turned sign: turning the scales of a meaning finds the opposite first in .67 of the test pairs and in five in .83 (few pairs).
- *Relations.* teach -> teacher, baker -> bread, soldier -> barracks: about 0 in all three versions. A teacher is not teaching plus something; the two are linked. That belongs to the graph, not to the point.
- *Degree.* warm -> hot: about 0. Open.

So three tools for the mind: sums for shared qualities, a turned sign for opposites, links for relations.

**Open before adoption.** The clash of opposite verbs, kinds four steps up, and relatedness must come back up. 112,807 dimensions (47 values a meaning) against 32,577 (19). The hand-made MALE and FEMALE of he and she must move onto the shared scale. Encoder, decoder and mind must all be trained again.
