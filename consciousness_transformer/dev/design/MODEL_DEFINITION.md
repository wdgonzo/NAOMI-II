# NAOMI's mind: the definition (first version; replaced on 2026-12-28 by MODEL_DEFINITION_V2.md)

**Approved by the owner on 2026-12-26 (second draft, with his decisions in it).** Only he changes it.

## In one sentence

The mind goes round in **cycles**; in each cycle it picks one piece of its reply to work on, and works on it in small **steps**, until it decides to say the reply.

## Two loops, one inside the other

- **Cycle (outer loop): what to do next.** It looks at the draft of the reply: what is missing, what is doubtful? Then it picks one thing to do.
- **Step (inner loop): doing it.** It walks through what was said and stored, one link at a time, and changes that one piece of the draft. Then it hands back to the cycle.

A cycle is like deciding "I need to know who the patient of Dennis is". The steps are finding out.

## What exists

All of it is trees in USVS, and all of it can be read. Nothing else is carried from one cycle or step to the next.

1. **Memory.** What was said in this conversation, and what is stored: facts, words, earlier talks. Every tree knows where it came from.
2. **The draft.** The reply as it stands. Each piece of it has:
   - a meaning (a free USVS point), a name, or **open**: something belongs here and is not known yet
   - what it hangs on
   - how sure it is
   - where it came from
3. **Thoughts.** Trees of the same kind that it writes for itself and does not say. They lie in the thinking layer of memory, apart from the draft (owner).
4. **Where it stands.** One place in memory, one in the draft, and the way it came.

## What a cycle can do

It picks one. Which one is learned.

- **Work** on one piece of the draft, or on a thought. This starts the steps.
- **Look up**: bring stored things into view.
- **Keep**: write something to a layer of memory, or correct it there. This is how it takes in what is not a question.
- **Say** the draft. Then it listens.

Asking and giving up are not special. To ask is to say a draft that is a question. To give up is to say a draft that means "I don't know".

## What a step can do

- **Go** along one link: up, down, to the same person or thing elsewhere, earlier or later.
- **Jump by meaning**: make a point in USVS and go to whatever in memory fits it best, with no link needed.
- **Edit** the piece: fill it, change it, add something under it, take something away, open it again.
- **Hand back**: done, or not found.

A step sees only the piece, the node where it stands with its children and what it hangs on, and the way it came.

## Not only a crawler: what the maths of USVS is for

Going along links finds who hangs on whom. It does not know that a dog is an animal. The points do, so a step can reckon with them:

- **Add.** "Red" + "ball" is one point, and one piece of the draft.
- **Compare.** How well does what I found fit what I look for? That is part of how sure a piece is.
- **Is it one of those?** How much of "animal" lies in "dog"?
- **Turn round.** Hot and cold point away from each other.
- **Search.** One point held against everything in memory at once. That is also what a big memory needs: nobody can walk through a million facts.

"Anna has a dog. Ben has a hammer. Who has an animal?" No link leads from "animal" to "dog". It makes the point for "animal", jumps to what fits, and goes on from there: dog > has > Anna.

**Measured on 2026-12-26, before relying on it** (18,261 usual meanings):

- Adding works: a thing and what it is like were both found again in their sum, among 15 others each, in 300 of 300.
- Opposites work: 91% of 864 pairs have less than nothing in common.
- "Is it one of those" works mostly: the right one of up to 15 things in 230 of 277 (83%).
- **"King - man + woman" does not work**: it gives "broad", not "queen". Nothing here relies on it.
- **Some words that mean nearly the same are far apart**: "have" and "own" have almost nothing in common (.02), "have" and "possess" nothing. That is a gap in storage, to be mended there and not in the mind.

**The check that it is no crawler:** some puzzles can only be answered by meaning, like the one above. And once with the points of all words exchanged at random (the same word still the same): if it does as well then, it only crawls, and has failed.

## Example 1: steps inside cycles

"Louis is the mother of James. James is the patient of Dennis. Who is the mother of the patient of Dennis?"

- **Cycle 1, work.** Steps: read the question, start the draft. *[open] is the mother of [the patient of Dennis: open]*
- **Cycle 2, work** on "the patient of Dennis". Steps: Dennis > of > patient > is > James. Fill. *[open] is the mother of James*
- **Cycle 3, work** on what is still open. Steps: James > of > mother > is > Louis. Fill. *Louis is the mother of James*
- **Cycle 4, say.**

However long the question, every cycle is a short piece of work. That is why it should go on to longer questions than it practised.

## Example 2: it is not known

"The key is in the box. Who has the key?"

- Cycle 1: *[open] has the key*
- Cycle 2: Steps: key > in > box. Nothing says who has the box. Hand back: not found.
- Cycle 3: change the draft to *I don't know*, or to a question: *Who has the box?*
- Cycle 4: say.

## Example 3: a mistake put right

"Anna has the bag. ... Anna gave the bag to Ben. Who has the bag?"

- Cycle 2 fills in Anna. Cycle 3 looks at the draft again, finds the later sentence, opens the piece and fills in Ben. Cycle 4 says it.

## Example 4: no question at all

"My dog is sick." Cycle 1: **keep** it, in the layer of memory where it belongs. Cycle 2: a draft, if there is something to say. Which layer, and whether to say anything, is learned. **This is taught last** (owner), once questions are answered well.

## What is learned and what is given

- **Given:** memory, the links in it, and the list of things that a cycle and a step can do.
- **Learned:** which to do, on which piece, where to go, what to write, how sure it is, when to hand back, when to say it, when to give up.
- No word, no USVS dimension and no kind of question has a rule of its own. Example 1 does not start from the question because a rule says so, but because it learned that this works.
- No limit on cycles or steps. Time running out is no answer.

## One network

The same small network does cycles and steps (owner). What it is shown tells it which of the two it is doing: in a cycle the draft, in a step the piece and the place where it stands. The nearest published design tried both: one network for both loops got 87.4% of hard Sudokus, two got 82.4%, with twice the weights
([Tiny Recursive Model](https://lacuna.tiptreesystems.com/work/less-is-more-recursive-reasoning-with-tiny-networks)). My suggestion of two was wrong.

## How it is taught, one layer after the other

1. **Steps**, on short pieces of work: find one thing, by link or by meaning, fill one piece, or hand back "not found".
2. **Cycles**, on whole questions. In puzzles the right drafts are known: they are shown at first, and then no more.
3. **Saying it**: whole replies that the decoder can speak.
4. **Keeping**: what is told and not asked goes to the right layer of memory. What shows whether it was right to keep something is a question much later that needs it.
5. **Conversation**, where only the right reply is known.

Each begins when the one before it holds, and the ones before are tried again each time, so that nothing is lost.

## What there is of it already

- **Step, going:** built (the walker). Right in 100% of two kinds of puzzle, 0% of two others. **It is close to a pure crawler:** all that it does with meanings is to tell whether two are the same.
- **Jumping by meaning; editing; the draft; cycles:** built on 2026-12-26 (`src/naomi/builder.py`), not trained yet.
- **Keep; thoughts apart from the draft:** new.
- **Look up:** new. First only among what was said; the big fact base later.
- **Trees, USVS, encoder, decoder:** as they are.

## What can go wrong

- **It crawls after all**, because that is enough for most puzzles. So there must be enough that it is not enough for.
- **A wrong piece spoils the next one.** So every piece keeps how sure it is and where it came from, and can be opened again. Whether it learns to do that is not known.
- **Too many cycles** of looking again without getting anywhere. It has to learn when it is good enough.
- **Slower:** many small steps, one after the other.
- **It is a guess until it is tested.** I found parts of this in published work, not the whole.

## How we will know

The same puzzles and the same marks as before (90% on 1 to 3 steps, 80% on 4 to 6, both of a pair right), with the walker alone and a transformer beside it. If the draft does not mend the two kinds that failed, this definition is wrong somewhere, and we come back to it.

## Decided by the owner (2026-12-26)

1. One piece per cycle: yes.
2. Thoughts apart from the draft, in the thinking layer of memory: yes.
3. One network for both loops.
4. What is not a question has to be committed to a layer of memory; taught as a layer of its own, after questions work.
5. Not a pure node crawler: it has to use what vectors can do in USVS.
