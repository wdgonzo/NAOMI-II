# Is the mind designed right? What published work says (2026-12-26)

The idea holds up. The mind trained so far does not carry it out: it reads everything at once and answers in one round, as a small transformer would. The version without tables is nearer, and four things about it are still open or wrong.
No paper found builds the whole of what NAOMI is meant to be. The evidence is for its parts, mostly from made-up puzzles and fact graphs, not from conversation.

## What kind of model it is

A network that walks a graph, in a loop, and writes its own notes. What was said and what is stored are trees; each round it looks at them and at its notes, writes new nodes made of the meanings it looked at, and at the end says a tree. The nearest published
relatives are networks that reason over knowledge graphs and small looped networks. It is not a language model: nothing predicts the next word.

## Choices that the evidence supports

**No table for every dimension.** A model needs no weights of its own for each relation or thing if it works from how they relate. [ULTRA](https://doi.org/10.48550/arXiv.2310.04562) has about 177,000 weights and none for any relation; trained on three fact graphs, it did
as well as or better than models trained for the purpose on many graphs that it had never seen, though not on the largest. More than about 200,000 weights did not help it.

**Thoughts that are clean meanings.** What a loop hands to its next round decides whether it can combine facts. In
[DiscoLoop](https://lacuna.tiptreesystems.com/work/discoloop-looping-discrete-embeddings-and-continuous-hidden) a plain looped transformer reached about 71% on two-step questions and 8% on things kept back; handing on a clean copy of the meaning it had found, a
weighted mix of known meanings, brought both near 100%. That is how a thought of NAOMI is made.

**Thoughts that stay as written.** In looped transformers what was found early is slowly spoiled by later rounds, and that is what breaks long chains ([When Do Two Hops Suffice](https://lacuna.tiptreesystems.com/work/when-do-two-hops-suffice-learning-reusable-composition-z7kd)).
A thought of NAOMI is written once.

**Small.** With 2 layers the [Tiny Recursive Model](https://doi.org/10.48550/arXiv.2510.04871) solved 87% of hard Sudokus, with 4 layers and fewer rounds 80%. Trial 6 pointed the same way for width.

**A lookup that is learned.** [A*Net](https://lacuna.tiptreesystems.com/work/a-net-a-scalable-path-based-reasoning-approach) learns which nodes to go on from. On 2.5 million things and 16 million facts it touched 1% in each round, with 6.8 million weights, and came close to the
best method, which had 250 million. Its learned choice beat hand-made ones (.41 against .35 and .27). This is the pattern for a big fact base.

## What the evidence speaks against, or leaves open

**A loop is not used just because it is there.** Most of what the Tiny Recursive Model gets right on ARC it has after the first round ([Roye-Azar 2025](https://doi.org/10.48550/arXiv.2512.11847), abstract only). Large looped language models did no better on two-step questions than plain ones,
and got none of the new combinations ([Depth Without Composition](https://lacuna.tiptreesystems.com/work/depth-without-composition-why-pretrained-looped-language)): each round started again from the text. Trial 8 is the same: .883 after one round, .891 after five. Loops did
work, and went deeper than trained, where the practice asked for several steps and the number of rounds varied ([Loop, Think & Generalize](https://lacuna.tiptreesystems.com/work/loop-think-generalize-implicit-reasoning-in-recurrent-depth)).

**Only what is written, or a private state too?** DiscoLoop hands on both. NAOMI hands on only what it wrote, so that a reply can be followed back. What that costs is not known; it has to be tried.

**Reading only downwards.** Letting a network see a sentence only through its tree helped with grammar and hurt with whole documents ([Transformer Grammars](https://doi.org/10.48550/arXiv.2203.00633)). NAOMI's thoughts can still look at every word, which should avoid the second. Nothing found
shows that top-down alone beats seeing the whole statement. So the version that sees its own whole statement (D) belongs in the comparison after all.

**Statements read before the question is known.** ULTRA fell from .37 to about .20 when it did not start from the question. Statements may be read once and kept, but thinking has to set out from the question.

**Replies learned by distance.** A model that is taught to get near the right point learns the middle of all likely ones, which may mean nothing; Meta's [Large Concept Model](https://doi.org/10.48550/arXiv.2412.08821) did far worse that way than with a method that commits to one. NAOMI's
half "he", half "she" was that. A reply should be taught as a choice among meanings, and then be exactly the meaning chosen.

**Stopping.** [PonderNet](https://doi.org/10.48550/arXiv.2107.05407) learns the chance of stopping in every round together with the answer. It thought longer on longer puzzles than it had been trained on, and got them right, where the older method was at chance. It needs a mild expectation of how many
rounds are usual, which is a setting, though the results hardly depended on it. The Tiny Recursive Model only learns to tell whether its answer is right. Either would replace the check that was made by hand.

## What has never been checked

NAOMI has never been compared with an ordinary transformer of the same size on the same practice. Until then nobody can say what USVS and the trees bring.

## Proposed, before any long run

1. A puzzle with steps that can be counted, as this field uses: questions that need 1 to 3 steps for training and 4 to 6 for the test, with things never met before. It is small and quick, and it shows whether the loop is used.
2. On it, side by side: an ordinary transformer of the same size; the mind as it is; without tables, reading the whole statement; without tables, reading downwards; and the better of these two with a private state.
3. Replies taught as choices, and stopping learned as in PonderNet, in all of ours.
4. Only the winner goes on to conversation, and then to learned lookup in a big fact base.

Read as an automatic summary, not as the text itself, and cut short in places: ULTRA, Tiny Recursive Model, Large Concept Model, Transformer Grammars, PonderNet. The others in excerpts of their text. Exact numbers should be looked up in the paper before they are used elsewhere.
