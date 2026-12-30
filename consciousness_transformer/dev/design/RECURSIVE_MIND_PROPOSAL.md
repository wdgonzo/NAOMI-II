# Proposal: a mind that calls itself (2026-12-29, the owner's idea; not approved, not built)

The owner: "it should be like a recursive neural net and each one knows what it's looking for (subject; object, etc) and then look for it, and be able to order more smaller ones for subordinate clauses"; "we handle subordinate clauses first then right? resolve that, then work on what it's describing"; "we need better methods on usvs objects for flattening".

## The unit is the clause (the owner, later the same day)

"shouldn't we just have it resolve clauses? so subject verb object and any other things that directly attach to the verb? and then rnn in that it resolves suboord clauses and like noun phrases before doing that?" Yes. It takes the place of one call for each part, as first proposed here.

A clause is a verb and what hangs directly on it. One small net resolves one clause, all its slots at once.

1. **Noun phrases first:** a thing and what describes it become one vector, by adding (`naomi.objects`; built, no learning).
2. **Then the innermost clause,** then the one it hangs in, up to the top. A clause that is done is folded into one vector, each part bound to its slot, and fills a slot of the next.
3. **The net, for one clause.** In: the question's clause and the statement's clause, slot beside slot, and an order from above (what is wanted; none for the top). For every slot it says: the same, another, only asked, only told. Out: the clause of the reply, for each slot the question's, the statement's, one of its own, or none; and for a slot that needs a clause itself, an order.
4. **Again** over its own reply, until it is ready.

It sees two clauses and nothing else. A longer sentence has more clauses or fuller objects, not more to look at.

## Does practice look like that? (counted, `runs/folding_2026-12-29/clauses.py`, 24,000 talks and 12,000 puzzles)

| | talks | puzzles |
|---|---|---|
| replies with no clause inside a clause | .92 | 1.0 |
| sentences heard with none / one / two inside each other | .74 / .23 / .03 | 1.0 |
| slots to a clause of the reply, the verb with them | 3: .68, 4: .29 | 3: .69, 5: .29 |
| a slot is the question's, from the same slot | .30 | .69 |
| the statement's, from the same slot | .18 | .07 |
| of either, from another slot | .04 | .13 |
| its own | .47 | .11 |

What is used again comes from the same slot in 11 of 12 cases in talks. Of its own (12,000 talks): .45 small words (he, yes, is, not), .31 a meaning that nobody said, .12 the same thing with another "the" or "a", .10 an object put together. 30 heads cover .81 of them, 100 cover .89.
**Is the plan of the clause (where each slot is from) settled by the two clauses?** Guessed from same / another / missing alone, on talks kept back: .36 (from nothing .07); with the small words of the question .47, and .14 of those had not been met before. Puzzles .88. So it carries much and not all: the meanings have to say the rest, or it is not settled. This does not show that a net can learn it.
Only .08 of the replies have a clause inside a clause. So practice hardly teaches a reply that goes deeper; what is heard does (.26).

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
Build it, and try its parts by hand: that every reply in the pack can be made in this way, clause by clause, and is read back as itself. Then a short run on finding the clause of the reply when the right statement is given, before the eyes are joined to it.
