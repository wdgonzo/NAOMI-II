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

**Only what is written, or a private state too?** Settled for now: only what is written. See "No private state" below.

**Reading only downwards.** Letting a network see a sentence only through its tree helped with grammar and hurt with whole documents ([Transformer Grammars](https://doi.org/10.48550/arXiv.2203.00633)). See "Node and children, one after another" below.

**Statements read before the question is known.** ULTRA fell from .37 to about .20 when it did not start from the question. Statements may be read once and kept, but thinking has to set out from the question.

**Replies learned by distance.** A model that is taught to get near the right point learns the middle of all likely ones, which may mean nothing; Meta's [Large Concept Model](https://doi.org/10.48550/arXiv.2412.08821) did far worse that way than with a method that commits to one. NAOMI's
half "he", half "she" was that. A reply should be taught as a choice among meanings, and then be exactly the meaning chosen.

**Stopping.** [PonderNet](https://doi.org/10.48550/arXiv.2107.05407) learns the chance of stopping in every round together with the answer. It thought longer on longer puzzles than it had been trained on, and got them right, where the older method was at chance. It needs a mild expectation of how many
rounds are usual, which is a setting, though the results hardly depended on it. The Tiny Recursive Model only learns to tell whether its answer is right. Either would replace the check that was made by hand.

## What has never been checked

NAOMI has never been compared with an ordinary transformer of the same size on the same practice. Until then nobody can say what USVS and the trees bring.

## Node and children, one after another (the owner's idea)

A sentence is taken in as one node with its children, then the next. Checked on 2026-12-26:

**It does not by itself make the model smaller.** The same weights are used at every place, however much is seen at once. The present mind has 9,338,278 weights whether it reads everything, its own statement, or only downwards; without tables it has 1,203,134 in all three. The tables are the size (8.34 million of the 9.34).

**It makes each step small, and that is worth more.** In the practice talks a node with its children is at most 7 things, 3.9 on average for the widest in a sentence. In real text (12,504 English, 977 German and 427 Spanish sentences of the treebanks) the widest is about 5 on average, 99% of sentences have none wider than 9, and the widest found
is 19. A talk of the practice has about 29 nodes: everything against everything is about 1,000 comparisons, node to child about 25. A step that always looks the same whatever the length of the talk is what lets a network go on to longer things than it was trained on:

- [Making Neural Programming Architectures Generalize via Recursion](https://lacuna.tiptreesystems.com/work/making-neural-programming-architectures-generalize): sorting lists of up to 70 after training on 4 worked examples of length 5: 100% when each step handled a small piece and called itself for the rest, 0% when not.
- [Recursive Algorithmic Reasoning](https://lacuna.tiptreesystems.com/work/recursive-algorithmic-reasoning-9x7y): walking a graph three times as big as any in training: 100% with a place at each node to leave a note and come back to, 54% for the usual design.

Whether a smaller network is then enough is likely, but not shown for this.

**Down alone is not enough; it has to come back up.** "The man who sold the car to Mary is not happy": under "is" hang "man" and "happy", and "not" hangs under "happy". Whoever stands at "is" does not know that he is unhappy before having gone down to "happy" and come back. Published tree networks go up and then down for this reason
([Tree-Transformer](https://lacuna.tiptreesystems.com/work/learning-program-representations-with-a-tree-structured)).

**The version called `--read down` is not this idea.** There a word sees itself and what it hangs on, not its children: "eat" does not see the "not" of "did not eat". It should be replaced, not tested.

**What it costs.** Steps one after another instead of all at once: about 12 for a talk of the practice (its nodes that have children) where one was enough. And links between statements (the same person in two of them, the same meaning) are not in any one tree, so the walk has to be able to jump along them.

**Against it.** In [On Tree-Based Neural Sentence Modeling](https://lacuna.tiptreesystems.com/work/on-tree-based-neural-sentence-modeling) meaningless trees did as well as grammatical ones, on ten tasks such as sorting sentences by kind. Those tasks hardly ask who did what to whom, but it is a reason to run our puzzle once with scrambled trees: if that does as well, the trees bring nothing.

## No private state

A private state is numbers that a network carries from step to step and that nobody can read. The evidence now leans against it for NAOMI:

- [On the Markov Property of Neural Algorithmic Reasoning](https://lacuna.tiptreesystems.com/work/on-the-markov-property-of-neural-algorithmic-reasoning): taking it away made networks better on bigger problems in 23 of 30 tasks. What was written down at each step was enough, and the rest was noise.
- [Discrete Neural Algorithmic Reasoning](https://lacuna.tiptreesystems.com/work/discrete-neural-algorithmic-reasoning): forced to a few clean states, networks went on to bigger problems without a mistake, and every step could be checked.
- With DiscoLoop's language models the difference was small: 49.3 with the private state only, 49.8 with clean meanings only, 50.5 with both.
- But a walker that does not know where it has been does badly: [MINERVA](https://lacuna.tiptreesystems.com/work/go-for-a-walk-and-arrive-3hqz) lost 27 points on one graph. So where it stands and where it came from must be written down like any other note.

In the first two, and in both papers on calling itself and coming back above, the right steps were shown in training. That matters, see next.

## Showing the steps

Taught by the answer alone, networks tend to answer in the first steps and leave the rest idle ([Neural Algorithmic Reasoning Without Intermediate Supervision](https://lacuna.tiptreesystems.com/work/neural-algorithmic-reasoning-without-intermediate)); trial 8 did. The discrete networks above were never perfect without shown steps. Yet that same paper did better
without them on 14 of 18 tasks, after a change that lets the network write and read back its own notes. So both ways are open: in a puzzle that we make ourselves the right steps are known and can be shown at first, then left out. Going from short to long without any shown steps has worked as well: [Neural-Symbolic Stack Machines](https://lacuna.tiptreesystems.com/work/compositional-generalization-via-neural-symbolic-stack) searched for the steps of short examples first,
built on those for longer ones, and got 100% on commands longer than in training, where others got about 20%. Its operations were built by hand and only their use was learned. Asking for the answer after every step is another way: +4 points on simple stories
([DICE](https://lacuna.tiptreesystems.com/work/designing-training-objectives-for-iterative-reasoning-agents)), but it also pulls answers to the front, which is what we do not want before the loop works.

## Things that change

Change is among the weakest groups in the closed test (3 of 10). Big language models fail there too: the new value is known, but the old ones together get more attention ([When Context Changes](https://lacuna.tiptreesystems.com/work/when-context-changes-understanding-update-failures-in-llms); 331 of 333 mistakes were an old value). Weighing everything at once invites this. Going to the
latest statement about somebody and choosing one does not, if the walk can follow "said later about the same".

## The design this points to

One small network, the same at every step. At each step it sees only: the question; the node where it stands, with its children and what it hangs on; the links that leave from there (same person, like meaning, said later); and its notes. It then chooses: go along one of these links, go back, write a note, say the answer, or give up. A note is clean USVS with links to
what it was made of. Where it stands and its notes are all it has. No table for each dimension. Choosing among these, going back and stopping are all learned.

Differences from what is built: it now sees everything at every step, thinks with four nodes at once, and never goes anywhere.

Not known: whether it can be taught to walk in talks, where nobody knows the right steps; whether one place at a time is too slow or too narrow (several walkers at once would be the way out); and how it does against an ordinary transformer.

## Proposed, before any long run

Built on 2026-12-26: `src/naomi/walker.py`, `scripts/steps.py`, `scripts/train_walker.py`, `colab/walker_run.sh`; the marks are in `RESEARCH_NOTES.md`.

1. A puzzle with steps that can be counted: questions that need 1 to 3 steps for training and 4 to 6 for the test, with people and things never met before, and some where a fact changes. The right steps are known.
2. Side by side, same practice: an ordinary transformer of the same size; the mind as it is, without tables; the walker with steps shown at first; the walker with answers only; the walker on scrambled trees.
3. Replies taught as choices and stopping learned, in all of ours.
4. What would count: the walker keeps at 4 to 6 steps nearly what it has at 1 to 3, and beats the transformer there. If the transformer does as well, the design has not earned its place.
5. Only the winner goes on to conversation, and then to learned lookup in a big fact base.

Read as an automatic summary, not as the text itself, and cut short in places: ULTRA, Tiny Recursive Model, Large Concept Model, Transformer Grammars, PonderNet. The others in excerpts of their text. Exact numbers should be looked up in the paper before they are used elsewhere.
