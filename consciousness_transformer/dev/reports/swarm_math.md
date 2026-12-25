# Mathematics as one more language (branch swarm/math, 2026-12-25)

Nothing was trained. Files: `quantum_parser/lexicons/math.json`, `data/treebank/counted_math.json.gz`, `scripts/{formulas,check_formulas,sums,check_sums,number_points}.py`, `tests/test_formulas.py`.

## 1. Reading

**The files.** Signs, letters and words are in `math.json`, with points on the dimensions that words use ("=" THE_SAME, "<" MORE and NOT, "+" AND and the wordnet's arithmetic operation). These points were typed by hand. A letter is a variable, as a pronoun is (SOMETHING), or a name. Each level of binding has a part of speech of its own: = < > VERB, sums CCONJ, products ADP, powers PART. The language file can now say what one word is, by a pattern ("2x" is two words). The tree is that of the sentence: "=" on top, its sides SUBJECT and COMPLEMENT; a sign heads what it joins, and where the sides cannot change places the second is its PREPOSITION, since the mind sees no word order inside a statement.

`formulas.py` writes formulas with their right trees as CoNLL-U, so counting, checking and training work as for any language. The conversion table takes our own relation names as they are.

**Can a table say that * binds tighter, or that brackets close?** Trees that the counted table alone allows, 1,000 test formulas, no net (`check_formulas.py --table`):

| exactly one tree is left, share of formulas | table | + what a class takes together | + which brackets stand between | + both |
|---|---|---|---|---|
| all | .00 | .24 | .04 | **.94** |
| one sign | .00 | 1.00 | .00 | 1.00 |
| * before +, brackets, a - b - c, powers (100 each) | .00 | .00 | .00 | **1.00** |
| functions | .00 | .41 | .35 | .72 |
| every sign SYM, as treebanks mark them | .00 | .00 | .01 | .00 |

- Alone it cannot: half of the reason is that 4 * (2 - 1) makes a sum under a product usual, so the table must allow it everywhere.
- It can if (1) each level has its own part of speech, (2) each class has its counted sets of dependents, (3) the table is counted apart for "same brackets", "dependent in brackets that the head is not in", "the other way round". The side in the table then gives a - b - c its left-hand reading.
- (2) is what a trained net learns by itself. **(3) is the smallest general extension**: one more index in the table, for every language (a comma parts like a bracket). It is not built in; `--brackets` measures it.

**The present form net with the counted table, untrained** (200 formulas, 20 of each kind):

| | heads right | all heads of a formula | nothing missing (from .00003) |
|---|---|---|---|
| right parts of speech given, math table | **.813** | .17 | .985 |
| the same, table with brackets | .841 | .23 | .985 |
| the same, English table / Japanese table | .612 / .431 | .07 / .00 | .71 / .86 |
| from the text, nothing given | .252 | .00 | .96 |

So it goes by a table it never met, and by nothing else can it know the signs: from the text it takes numbers for nouns and signs for punctuation. "Nothing missing" is easy here, for the threshold is very low and formulas are short. a - b - c: the right-hand reading has .57 of the second sign's weight, the left-hand one .19 of the first's; with brackets in the table .05 and .19.

**Meeting.** "Three plus four is seven" and "5 plus 1 is 6" come out as the right tree. Of the 12 English and Spanish sentences those 2 have it first; all 12 have it among what is offered, for "times, por, over, entre" with next to no weight (.00005 to .0006). None of the 6 formulas has it first, all have it offered. "seven", "siete" and "7" are now one name (`base_forms` of the language files), so a fact told in one language is found from the other. "Twenty-one" is not yet a number.

**A fault found on the way:** "3.5" was cut into 3 and 5, and "1,000,000" into three numbers, in every language. Fixed.

## 2. Numbers in USVS

Now: a numeral has no point (it is a name). The wordnet nouns lie by what their definitions say: closeness against distance, rank correlation .59; for 3 of 32 numbers the closest one is a neighbour.

Proposal: the amount is a hill over marks one doubling apart, at log2(1 + amount); its place is how much, its width how exactly. One dimension would not do, since closeness is an angle. Measured with the mind's own closeness: correlation .98, neighbours .91; 12 and "about 12" .83, 12 and 13 .99, 12 and 20 .78, 12 and 100 .00; all of 12 lies within "about 12", .69 the other way. About 3.5 values a number. The widths (.6 and 1.5) were chosen by hand and tried on these examples only. That 12 is not 13 is told by the name, not by the point.

Not wired in: it takes `form` of a number node (the field is there) and one condition in `Grapher.meaning`. It changes what the mind sees, so it should come with a training run. **It must not be in the puzzles below**: with points, sums could be learned into the weights.

## 3. Minding

Puzzles (`sums.py`), for `train_mind.py --puzzles sums`: facts, swap, chain, same (rules with letters), value (names worked out one from another), columns (long addition by digit facts). A number is a name without a point, some facts are false, and a rule holds only if told, so nothing can come out of the weights. A second program that sees only the story gives the same answer in 3,000 of 3,000. Always the commonest answer: .56.

**The mind of round 8, which has only met English stories** (100 of each, right trees, names it never met):

| | right |
|---|---|
| a stored fact, 3 + 4 = ? | **.93**; another number put into the fact: .95 |
| 4 + 3 = ? where the rule a + b = b + a is told (its rule is needed) | .88 |
| the same, the rule taken from memory: should say not known | **.00** |
| all questions that need a rule / their rules taken away | .39 / .33 |
| chain of 4, 6, 8, "yes" | .00 |
| a name worked out through 1 to 3 facts, word | .00 |
| columns, 2 / 4 / 6 / 8 | .33 / .17 / .12 / .12 |

It looks up and follows what memory says. It uses no rule: it answers 4 + 3 from 3 + 4 whether told that it may or not. In the columns some answers are right because the digit stands in the nearest fact.

Memory brings the asked fact out of 200 stored ones every time, among 44 statements.

| wanted | there | missing |
|---|---|---|
| (a) a stored fact | reach, same-word links, pointing | saying "not known" when only a similar one is there: training |
| (b) a rule with letters | a thought of up to 5 parts can hold "a is 3" | nothing in the net, as far as can be seen; a letter in two rules is one word to it (the same-word link crosses statements). First to be tried by training |
| (c) many steps | digits of the answer all stand in the facts | (1) more steps than trained (about 3 a column); (2) an answer longer than one word: the question asks for one place at a time. To say 105 the mind must hand out a written thought, not a pointer; (3) after reading, facts further on are not brought in: reach is asked once, by the question |
| (d) a new rule | the layers of memory | a thought is a soft mixture that ends with the answer. Needed: a thought made firm into a tree and added to memory; a node for "anything" that it can put where examples differ; examples kept back to try the rule on. The first is also what learning new words needs |

## GPU jobs, with marks set before

**A. Form net, T4, 15 min.** `formulas.py --n 4000`, the 40 languages' set with `math:train.conllu` added, `train_trees.py --plain --init` the form net. (On 32 formulas the loss fell from 5.1 to .7 in 8 steps, a check that it runs.) Passes if, from the text alone on the 1,000 test formulas: all heads right in at least .90; nothing missing in at least .98; (a - b) - c first in at least .90 while a - (b - c) is still offered; read with the English table at least 10 points worse; and the four test files of the gate lose no more than .003.

**B. Mind, T4, 25 min.** `train_mind.py --puzzles sums --once --written-only --thoughts 4 --steps 12 --batch 96 --lr 1e-3 --minutes 25`; then the same with `--one-step`. (24 puzzles, 8 steps: 2.6 to 1.8.) Passes if `check_sums.py --size 300` gives: stored fact and changed number .95; needs its rule .90 **and** rules taken away .90; chain and value of 4 .90, of 6 .75, of 8 .60; columns of 2 .90, of 4 .80, of 6 .60; and one look is at least .20 worse on 4 and more steps. Training has 1 to 4.

## 4. What it buys

Against a calculator: nothing in arithmetic. It will be slower and sometimes wrong, and a user who needs a sum should get one from a calculator. What it buys is a test: here it is known for certain whether an answer came from memory, a rule or the weights, which stories never show. Rules with letters, "not known" without the rule, and going on for more steps than trained are what the mind needs for everything else.

**The first experiment that would tell most is B, and in it one pair of numbers: needs its rule against rules taken away.** Today .39 and .33. If both reach .90, the mind follows rules that it is told. If only the first does, it has learned arithmetic habits and separating knowing from thinking has failed there. A can wait: B uses the right trees.
