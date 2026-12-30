# NAOMI's mind: the definition, second version

**Approved by the owner on 2026-12-28:** every piece may act in a round; it is taught by repair; the marks were left to me. **Added by him:** it must not be a pure graph crawler; it should be Turing complete through USVS. It replaces `MODEL_DEFINITION.md` of 2026-12-26. Built on the same day (`src/naomi/rethink.py`, `scripts/repair.py`, `scripts/train_rethink.py`). First run on the same day: no mark reached (`RESEARCH_NOTES.md`).

## In one sentence

The mind keeps a **workspace** of trees and goes round: in each round every piece of the workspace looks one link further and may change itself, until the mind judges that it is ready to speak, or to stay quiet.

## What goes in, what comes out

**In, at the start of a turn**
- New trees from the encoder, with every likely reading and its weight. Or nothing: then it can think by itself (later).
- Memory, in its layers.
- The dials: how much to trust, and how sure to be before speaking.

**Out, in every round**
- For each piece: where it looks next, and what changes.
- For memory: what is kept, corrected or retired.
- For the whole: **go on**, or **end the turn**. Ending with a draft is speaking. Ending without one is staying quiet.

Taking something in and answering are not two modes. One turn can do both, either or neither, with the same network.

## What exists

All of it is trees in USVS and all of it can be read. **Nothing else is carried from round to round: no hidden numbers.** (The note below was added with the owner's yes on 2026-12-29.)

1. **Memory.** What is heard goes into temporary memory by itself. The other layers are short-term, long-term, facts, words and learned rules. Every entry has its source, its time, how sure it is, and what it rests on.
2. **The workspace.** The draft of the reply, and thoughts. Both are made of the same kind of piece. Thoughts are kept apart and are not said.
3. **A piece** has:
   - a meaning (a free USVS point), a name, or **open**: something belongs here and is not known yet
   - what it hangs on
   - **a spot where it is looking**: in memory, in the draft, or in a thought; and where it has looked
   - how sure it is, and what it rests on
   - **a note of what it is after** (2026-12-29): a point in USVS, only ever a mixture of what the piece has seen, so it can be read and traced. A new piece begins with the note of the one that made it

That last part is new. Each piece looks for its own answer. So there is no fixed number of "hands", and several pieces can be worked on at once.

## One round

1. **Look.** Each piece sees itself, its neighbours in the workspace, its spot, and that spot's direct neighbours. Of its neighbours it also sees how each fits what *that one* looks at. Nothing further away.
2. **Act.** Each piece picks one thing to do. Most will pick nothing.
3. **Judge.** The whole draft is held against what it rests on: go on, or end the turn?

**What a piece can do**

| | |
|---|---|
| **Go** | one link: up, down, to the same person or thing elsewhere, earlier or later |
| ~~Jump~~ | taken out by the owner on 2026-12-29: a jump to a place that nothing leads to is no traversing. **It only follows links:** up and down a tree, the same word or person elsewhere, what was said just before or after, and back to the question. Which one is learned, by meaning |
| **Write** | fill or change its meaning: take what it stands at, add, turn round, or a free point |
| **Grow or cut** | add a piece below itself, or remove itself |
| **Open** | "this may be wrong", and look again |
| **Keep** | put itself into a layer of memory |
| **Correct** | mark an entry as replaced, and link the new one to it |
| **Nothing** | stay as it is |

Asking is a draft that is a question. Giving up is a draft that means "I don't know". Choosing another reading of a sentence is going to that reading. None of them is special.

There is no limit on rounds. Time running out is no answer.

**When it is back where it was** (2026-12-29), its first choice has led it in a circle. Then it draws among all it could do, each as likely as it is sure of it.

## Not a pure crawler: it computes

Following links finds things. Thinking also has to *work things out*. Two things make that possible:

- **It reckons with meanings.** Compare, add up all that hangs below, choose among links by meaning, and write a new point number by number.
- **Thoughts are working space.** A piece can add a thought, read it later, write over it and add more without end. What it has to do next can itself be written there as a meaning.

Together that is a machine with a tape: the thoughts are the tape, meanings are the symbols, and the state is a meaning too. **So whatever any computer can work out, some set of decisions on this workspace can.** That is what Turing complete means.

**Shown, not only claimed** (`tests/test_rethink.py`): a known machine (the "busy beaver" with four states) runs on the workspace. It uses only what a piece sees and only what a piece can do, with symbol and state added into one meaning, and stops after 107 steps with 13 marks, as it should.

**What that does not show:** the decisions in that test are written down by hand. That the workspace *can* hold any computation does not say that the network *learns* one. So it is tested separately (below). And a network of a fixed size carries out a large program only if the program is written in memory and followed there. That is also what learned rules are for.

## Example: a chain

"The ring is in the box. The box is in the bag. Anna has the bag. Who has the ring?"

- **First:** the draft grows from the question: *[open] has the ring*. The open piece looks at "ring".
- **Then:** ring > in > box. It is not a person, so the piece stays open and goes on.
- **Then:** to the other "box" > in > bag. To the other "bag" > has > Anna.
- **Write:** *Anna has the ring*, resting on those three sentences.
- **Judge:** every link holds. Speak.

One round sees one link. So this cannot be answered in a single look, however strong the network is.

## Example: a correction

"The meeting is on Monday." Later: "Sorry, I meant Tuesday."

- The new entry is kept. The old one is marked *replaced*, with when and by what.
- "When is the meeting?" gives Tuesday. "What did you think before?" gives Monday.
- Its own mistakes are kept in the same way: "I took *bank* to mean the river."

## When things contradict

- Nothing is overwritten. Both stay, each with its source.
- What counts is the **evidence** (how much, how direct, how recent) and the **authority** of the source.
- Authority is itself something stored: a source is an entry, and how often it was right before belongs to it.
- The **trust dial** moves how much weight sources get before they have shown anything. It is an input. The mind practises with it at many settings and learns what to make of it; no rule says who wins.
- The **confidence dial** says how sure the judge must be before the turn may end with that draft.

## What powers it

- **One small network**, the same for every piece and every round. A guess at the size: 1 to 2 million weights.
- **USVS 5 at the entrance** (729 numbers). No big translation table.
- **Attention only over what is in sight:** a piece, its neighbours, its spot, that spot's neighbours. Never over everything said.
- **A jump** compares one point with all of memory and goes to one entry. It brings back a place, not a mixture.
- **The judge** is a second output of the same network. It sees the draft and what the draft rests on.

Where the parts come from (read as summaries; nobody was found who built the whole):
- One operation on one thing with one neighbour in view: Neural Production Systems. Went from 4 objects in training to 6-8.
- Repairing damaged trees over many rounds: Diffusion on Syntax Trees. 10M weights, 32% of tasks; a tuned 7B model 1%.
- The right links matter more than more rounds: Depth Is Not Enough.
- Checking is easier than making: Energy-Based Transformers.
- Judging one storing decision by trying several from the same memory: Memory-R2.
- Conflicts need a trust setting and evidence, not a fixed rule: Don't Pick a Winner.

## How it is taught: repair

The right workspace is known for the practice. So:

1. **Damage it:** blank a piece, put a wrong meaning in, hang it elsewhere, add one that does not belong, look at the wrong spot, call it ready too soon. From one small fault up to an empty page.
2. **Teach the next improvement** from exactly there. Every action that brings it closer counts as right, not one chosen way.
3. **Do the same from its own workspaces**, mistakes included. This is what the maker never had.

As each round depends only on what is in the workspace, each round can be taught by itself. That should make it far easier to train than a long hidden chain.

**Two rules, because this is where false confidence would creep in**
- **It is never taught to write what it cannot see.** If the evidence is not in sight, the right action is to look further. Otherwise it learns to guess.
- **The teacher must not peek.** In 11% of the present practice talks, the shown way depends on knowing the answer. There, only the end result is taught.

**Order.** Every ability is in the network from the first day. What gets practised most moves on:
1. finding and rethinking, on puzzles and talks together
2. ending the turn: speak, "I don't know", go on
3. keeping and correcting. Temporary memory is wiped, and only what was kept can answer a later question. Several choices are tried from the same memory, so that it shows which one helped. Short histories first
4. sources that contradict each other, with the dials
5. thinking with no input
6. real conversation

The shown ways are a training wheel. They come off, and the scores must hold without them.

## What counts

Set on 2026-12-28, before any run (the owner left them to me). "Both" means both of a pair right.

**It must work (first run)**

| | mark | now |
|---|---|---|
| puzzles, 1 to 3 steps, both | .90 | crawler .98 |
| puzzles, 4 to 6 steps, both | .80 | crawler .93 |
| talks, new words, both | .70 | thinker .91, maker .18 |
| talks, new wording, both | .55 | thinker .78, maker .12 |
| says "I don't know" when it cannot be known | .90 | maker 0 |
| says it wrongly | under .10 | |

The first four marks are the ones that were already set. *Never finishes* at most .02 stays. *Opposites nobody said* at least .30 goes: opposites will be stored and not guessed. Until they are, that score is reported and does not count. *Meanings exchanged* was .15 worse on everything; it is now .30, on the puzzles that need meaning.

It replaces trial 8 as the version to talk to only when it is at least as good on the same talks. The thinker's figures were taken with 8,162 other words to choose from; it has to be scored again with all of them.

**It must really think. If one of these fails, the version fails, whatever its score:**
- *(Dropped: "one round only". One round cannot hold a whole reply any more, so the test would pass by itself and show nothing.)*
- **Links scrambled:** at least .30 worse.
- **Meanings scrambled:** at least .30 worse on puzzles that need meaning. Otherwise it only crawls.
- **Longer chains take more rounds:** 4 to 6 steps need at least 1.3 times as many as 1 to 3, and stopping it halfway costs at least .30.
- **It computes** (after the first run, before anything gets bigger): it learns to carry out a procedure on its thoughts, such as counting or following a rule that it was told, from short examples, and gets at least .80 right on examples three times as long. A crawler cannot: no link leads to the answer.
- **It mends itself:** of the talks where its first full draft was wrong, at least 30% end right, and fewer than 5% of right first drafts end wrong.
- **It can be followed:** in 95% of right answers, what it rests on really supports the answer.

**Beside it, in the same time:** an ordinary transformer that is told of the same links. That comparison is still owed.

## USVS

It can go on being refined. Two rules keep that from upsetting the mind:
- A run uses one fixed version. Changed points mean training again.
- What can be mended in storage is mended there. "Dogs have tails" is a stored fact that outweighs a wrong number.

In this order:
1. **Opposites as stored links.** Changes no points, so it can be done now.
2. **Blank where nothing is known.** A noun now has a value on about 249 of 448 qualities, which makes a dog and a hammer "disagree".
3. **Plainly wrong qualities**, such as tails.
4. **Happy/sad and dark/bright** on one scale each.

Every new version is measured on the same tests as the last.

## What could go wrong

- **Random damage is not like real mistakes.** Then it repairs what it practised and nothing else. That is why its own workspaces are part of the practice from early on.
- **Pieces get in each other's way** when several change at once. Then fewer per round, by learning, not by a cap.
- **It never settles**, or ends too early. The judge is the least certain part.
- **It is slow:** many rounds.
- **Keeping is hard to learn from nothing.** The published work began with large pretrained models.
- **Practice is not life.** Trial 8 has .91 on practice and 42 of 100 on the fixed test. This design does not solve that by itself.

## If following links alone is not enough: eyes that build a tree (the owner's idea, 2026-12-29)

A piece sets not one eye but several, each with a part to play: one on who does it, one on what is done, one on what it is done to, and more when the mind wants a fuller sentence. What the eyes stand on makes a small tree by itself: a thought. That tree is then held against what is known, and gets a **truthiness** before anything is built on it. So a look yields a statement that can be right or wrong, and not only a place.

- It fits what is there: a thought is a tree beside the draft (`APART`), each of its pieces already has a spot and a part to play, and the spots move along links.
- Not there yet: that they are set together, and the truthiness. For that the opposites have to be stored as links, and it has to be said how strong evidence and authority count (the trust dial).
- It is no step towards a transformer: a few eyes on links, not everything looking at everything.
- **When:** now. Links alone have been tried and are not enough for talks (`RESEARCH_NOTES.md`, 2026-12-29).

**How it is built** (`src/naomi/eyes.py`; the owner's yes of 2026-12-29):

1. **The eyes land on a statement, all together:** one on what it says, and one on each part that hangs there. A fuller sentence gets more eyes. They only go where a link leads: to a statement that shares a word or somebody with the question or with one they have found, or that was said just before or after. Round after round they go to one more, or it is enough. Enough at once: nobody said anything about it.
2. **Is it true?** What was found is held against what is known: said, contradicted, never said. *Not built yet but for "never said".* When two say opposite things, **the newest goes for now** (the owner, 2026-12-29); the old one stays and is marked as replaced. The trust dial comes later. *So far the eyes see which of two that are alike is newer and learn to go there; the mark is not set yet, because it is not settled what tells a statement that replaces another from one that is only like it ("likes tea", "likes cake").*
3. **The reply is made from it:** the draft looks only at the question and at what was found. Setting the eyes again when the draft comes to nothing is not built yet.

## What a reply is made of: objects (the owner, 2026-12-29)

"The reply is supposed to be a usvs object tree NOT just direct matches to existing objects but it should be able to make objects of arbitrary usvs depth and the decoder should have the job of taking that out."

- **Every thing is one object:** one free vector that holds it and all that describes it, however much that is. It need not be a word, nor ever have been said. Who did what to whom stays in the branches (`src/naomi/objects.py`).
- **The mind makes the vector number by number:** some of what the piece says, some of what it looks at, something of its own, and anything in sight put in or taken out, each with a weight of its own. Whoever takes a tree over takes objects.
- **The decoder takes it apart:** which meanings it is the sum of, among all 92,730 that people have a word for, and in which form. Nobody tells it how many they are.
- **The exam judges what the decoder takes out,** not which nodes were hit: the same whether what describes a thing is in its vector or has a piece of its own.
- *Not yet:* memory still holds one node for each word, as the encoder gives them; and practice only asks for objects that the right replies in the pack come to.

## Not answered yet

**What is a good reply when there is no single right one?** "My dog is sick." Repair needs something to repair towards. This has to be settled before stage 6, not before the first run.

## What changes from the approved definition

| approved | proposed |
|---|---|
| one piece per cycle | every piece may act in a round |
| cycles with steps inside | one loop: rounds |
| one place in memory for the mind | one for each piece |
| taught by showing one right way | taught by repair, from any state |
| keeping is taught last | in from the start, practised after questions begin to work |
| corrections change the entry | the old entry stays, marked as replaced |

Unchanged: trees in USVS, nothing hidden, thoughts apart from the draft, one network, no caps, no rules for words or kinds of questions, and not a pure crawler.

## As built, and what is still missing

- **Checked:** from an empty page, from a damaged draft and from the muddle an untrained mind makes, the teacher led every sampled talk and puzzle to the right reply. From an empty page a talk usually takes 6 to 9 rounds (the maker needed about 21 deeds in a row).
- **1.4 million weights.** No table.
- **There but not taught yet:** thoughts, keeping, correcting. They work and are tested; the first run does not use them.
- **Missing:** the dials, looking up in the large stores, opposites as stored links, choosing between readings, practice that needs computing.
- **One help is still on in the first run:** in every round the teacher says what is right. The scores are taken without it, but the training is not yet done without it.
- **"What it rests on"** is kept as where each piece has looked. Whether that really supports the answer is not measured yet.
