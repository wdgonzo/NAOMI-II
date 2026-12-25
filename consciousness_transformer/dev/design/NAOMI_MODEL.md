# NAOMI: what it is and how the model works

Agreed with the owner, 2026-12-23. This is the design the code has to follow. Older proposals in this folder are history.

## The point

**NAOMI separates knowing from thinking.** Knowledge is stored, reasoning is trained. Learning a new fact means writing it to
memory, never retraining, so it can learn on the device it runs on.

1. **Encoder**: turns language into meaning trees, using that language's grammar and lexicon files.
2. **Memory**: holds facts, rules and working thoughts, each with its certainty and time.
3. **Mind** (called the loop until 2026-12-24): the trained reasoning. It walks the memory and writes thoughts until it can answer.

**USVS** is the space all three speak in. If something is neither stored nor trained, it does not belong. No fallbacks.

## Who does what

| | given | learned | taught by |
|---|---|---|---|
| Encoder | a grammar table (counted, or from a grammar file), lexicon files, USVS | how likely every place, relation and part of speech of a word is, what the form implies | trees made by people |
| Memory | what was read and thought | nothing: it is storage | - |
| Mind | trees with weights, USVS points, links | what every dimension does, where to look, what to write, when to stop | right answers only |

The encoder is two nets: one knows the words (English, Spanish), one sees only the form and goes by the grammar table it is given (40 languages).
Their shares are added, .75 and .25. All readings are handed on in one tree, word by word, with weights; the mind chooses.

The encoder says what the *form* of a sentence says ("he laughed, and said" implies a somebody who said). The mind works out
what follows in the *world* (who that is; that you no longer have what you gave away).

## USVS

A meaning is a sparse point on about 32,600 axes, each traceable to a dictionary relation or a line in a data file. Words that
share a dimension share its use: "never", "nobody" and Spanish "no" lie on NOT. A name has no point: it is a variable. A pronoun,
spoken or implied, is a variable with a description (SOMEONE, KNOWN, MALE).

Certainty and time are meant to be USVS too, not numbers beside a sentence (what the encoder adds unsaid still has a number of its own, `Node.sure`, which
the mind is not given): how open something is, is its place on MAYBE; "before" links two
events.

## The mind, step by step

**The graph.** Every word of every statement in reach is a node. A node starts as a learned projection of its USVS point (several
possible meanings: a weighted mix, sharpened by context), its relation, and whether it is a name.

**Links** between nodes, all of them facts about storage: head and dependent, same statement, same name, earlier or later in the
text, part of the question. Two more come from vector math: how close two points are, and how much of one lies within the other
("dog" within "animal").

**Reading once.** The memory is read once and a step works out only the thinker and its newest thoughts. After some steps the mind may go
back, read again with its thoughts in view, and choose otherwise among the readings (`back`; not shown to help yet).

**One step** (the same weights every time):
1. *Look*: every node takes in what the others have, in two ways at once. By vector math: query times key, plus a learned weight
   for each link. And along the graph: what each kind of link brings it, which also tells that a link is missing. With the first
   alone it stalled at 45% (2026-12-23); with both it learned.
2. *Write*: the mind adds a few thoughts to the graph, each a head and its parts, each a pointer into the graph (stored words or earlier
   thoughts), and its own values on the function-word dimensions (this is NOT so, this holds AFTER that, this is MAYBE so).
   Pointers are soft while training, so the whole chain learns from the answer. Taking the strongest one of each gives a readable
   trace.
3. *Stop or go on*: a learned probability of stopping. More steps cost a little.

**Only what is written lasts.** What a node took in while looking is gone at the next step; the thoughts stay. Without this rule the
mind reasoned in hidden numbers and its thoughts were decoration: taking them away cost it 1 point. With it, taking them away
costs it nearly half its answers, so its reasoning stands in the graph.

**The answer** is a pointer too: to a word in the graph, or to one of the words the language's lexicon has for yes (TRUE), no
(NOT), maybe (MAYBE) and not known (UNKNOWN). There is no vocabulary to predict from.

## Two rules for the code

1. **The mind's code never names a dimension.** It sees vectors and links. Training decides what NOT or MAYBE does. A test checks
   the source for this. The names are for people, and live in data files.
2. **Nothing between the encoder and the mind decides anything**: not which meaning, not who "he" is, not what follows, not
   whether an answer may be given.

## Training

Answers come from simulated worlds: who has what, who is where, what came first, what holds of every dog. The simulator describes
a world in sentences, the encoder reads them, the mind is asked and told only the right answer. The simulator knows what "not"
means; it is a teacher and never part of NAOMI. All kinds of puzzle are mixed in one story, many of them absurd ("the bread ate
the dog"), so that neither likelihood nor the kind of puzzle gives the answer away. Half of the training is real stories (FairytaleQA) with
questions written by people, since 2026-12-23.

Not built yet: learned rules go into a memory layer of their own, in the same form as anything read, with their certainty and the sentences they
come from.

## How we know it thinks

- longer chains than in training; words, and combinations, it never met
- memory swapped for another story: the answer changes. Emptied: it does not know
- the same mind held to one step, and one that sees only the question: both must be clearly worse
- a dimension scrambled: what depends on it fails, the rest stays
- Spanish, with a mind trained on English

## What was wrong before (removed)

Hand-written logic for if, not, all and some produced the training steps and could veto answers; function words such as tenses
were dropped before the mind saw them; meanings and pronouns were chosen outside the mind; confidence was a number beside the
sentence.
