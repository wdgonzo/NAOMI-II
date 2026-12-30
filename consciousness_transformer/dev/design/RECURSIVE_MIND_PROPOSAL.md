# Proposal: a mind that calls itself (2026-12-29, the owner's idea; not approved, not built)

The owner: "it should be like a recursive neural net and each one knows what it's looking for (subject; object, etc) and then look for it, and be able to order more smaller ones for subordinate clauses"; "we handle subordinate clauses first then right? resolve that, then work on what it's describing"; "we need better methods on usvs objects for flattening".

## One small net, used again and again
| in | out |
|---|---|
| **an order**: a point in USVS that says what is wanted, and the part it is to play | **an object**: one free vector, or that it cannot be had |
| the question here, and the statement here: a node each, with its parts folded | **smaller orders**: for each part that is still missing, what is wanted there |
| what the parts beside it have brought back | whether it is done |

It never sees more than one node and its direct parts, twice. How long the sentence is only changes how often it is called.

1. **Fold, from the inside out.** Clauses inside clauses first. Each becomes one vector in which every part is bound to the part it plays.
2. **Find.** The question's vector against the vector of each statement that a link leads to; then part by part: the same, another, missing (this is the truthiness).
3. **Build, from the outside in.** The top gives orders to its parts, they to theirs. What comes back is folded and handed to the next one, and up.
4. **Check.** The folded reply against the question and what was found. If it is not right, the order is given again with what was wrong about it.

It does away with the blank piece that does not know what it is for: nothing is made without an order.

## Folding (measured on USVS 5, no training; `runs/folding_2026-12-29/`)
Added up, "the dog chased the cat" and "the cat chased the dog" are the same vector. So each part's numbers are first put in an order of their own for the role it plays, which can be undone, and then added.
Meanings drawn at random from all 92,730, told neither how many parts there are nor which of 11 roles:

| parts in one vector | all right | blurred by .25 | by .5 |
|---|---|---|---|
| 2 / 3 / 4 (60 each) | 1.0 / 1.0 / 1.0 | 1.0 / .97 / 1.0 | .95 / .98 / .98 |
| 6 / 8 (25 each) | 1.0 / 1.0 | 1.0 / 1.0 | .92 / .96 |

A clause of 2 or 3 parts inside a clause with 2 more: all right in 100 of 100 each (told which roles). Clauses stay comparable: one part of three different .67 alike, who and whom exchanged .40, nothing shared .05.
**Not measured:** the 52 basic numbers (small words, forms), deeper than two levels, vectors that a net made. Bound numbers no longer stand on the dimension they are named after until the order is undone.

## What the papers say
- **Orders and smaller orders:** Xie & Sun 2019 (10.24963/ijcai.2019/736). A goal vector is split into smaller goals, finished parts are folded and handed to the next. 74.3% against 70.0% without handing them on. Larger trees still did worse.
- **Calling itself is what makes length not matter:** Cai et al. 2017 (arXiv 1704.06611). Bubble sort learned from short lists: 100% on 90 numbers, 0% from 8 on without. Taught step by step, as here.
- **Trees as vectors with exact operations:** Soulos et al. 2023 (arXiv 2306.00751). 100% on new kinds of trees where the others had under 30%. But its chooser is a transformer, and the size of its vectors grows exponentially with depth.
- **A tiny net going round on its own answer:** Jolicoeur-Martineau 2025 (arXiv 2510.04871). One net did better than two; without attention better on Sudoku, worse on large mazes.
- **Against:** Shi et al. 2018 (10.18653/v1/d18-1492). On ten language tasks, trees without any grammar did as well as real ones or better, and deep trees worse. Bowman et al. 2015 (arXiv 1506.04834): nets without trees learn it too, with more examples.

## Before any GPU
The order for each part has to be teachable from the pack: is it settled by the question's and the statement's part of the same role, and by what came back from the parts beside it? To be counted first. Then a small run on that alone.
