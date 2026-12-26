# Night of 2026-12-26: what was run, what came out, what to ask

Times are the owner's (Chicago).

- 01:30 **Trial 1** of the small mind, T4, 20 min, 128 wide, 24 people, 15 things and 12 places. First start failed at once (numbers of half the size), mended.
  **Both marks missed.** Both of a pair right, words kept back: .57 (mark .70); known words .88. With nothing written down: .50 / .88, so its thoughts did next to nothing (mark: .15 worse). The run at 256 was stopped: its data were known by then to be too few words.
  Why: (1) it learned few words by heart; (2) it could look at the conversation while speaking, so it never needed to think.
- 01:55 to 02:25 Mended: about 700 words; eleven kinds of talk (`scripts/worlds.py`), so this is already the material of step 4; what the wordnet has stored of the words asked about comes to mind as statements; and a second way of speaking (`own`): the reply is made of what it wrote and of nothing else.
- 02:26 **Trial 2**: `own` (35 min) and `direct` (25 min), same data, 60,000 pairs.
  **`own`: step 2 passed.** Words kept back, both of a pair right: **.88** (mark .70), eleven kinds of talk. With one thought .40, two .86, four .90: it needs its steps. (With nothing written it scores 0, but that is by design and proves nothing.) By itself it stopped after 1.5 thoughts on average and had .83.
- 03:05 For step 3 it now learns two things after every step: how likely it is to be right now, and how likely if it thought on; it is ready when the second is no more. No price, no threshold.
- Many more ways of saying things (224 ways to tell, 149 to ask); every fourth is kept back, to see whether it copes with wording that it never met.
- 03:26 `direct` for comparison (it may look at the conversation while it speaks): .895 on words kept back, .99 on known ones, faster to learn; but the same with nothing written (.305 to .303 on the wider set), so it does not think.
- 03:30 **False confidence found:** on wording that it never met, the .88 of trial 2 falls to **.27** (`direct` .23). It had learned about 225 patterns.
- 03:31 **Trial 3** (T4, more wording; stopped after 21 min for better data): .535 on words kept back and .50 on wording kept back, still rising. The gap between known and new wording is nearly gone, but it learns more slowly; numbers overflowed once on the T4.
- Mended for trial 4: each word is looked at by all its meanings with their weights (before: the likeliest only, and that is often wrong: "broke" was "interrupted"); 650 ways of saying things; what is told may be told with a narrower verb (whoever tiptoes there, goes there; from the wordnet); L4 instead of T4.

- 04:10 to 04:12 **Trial 4** (old design, T4 since no L4 was free; all meanings, 650 ways of saying things): .455 on new words and .448 on new wording after 25 min, and flattening. Stopped.
- **Two old faults found in the encoder**, both about time. (1) "kicked" was read as half past and "sang" as no time at all, since such a form is often a participle, or was never met in the
  counted texts. A verb with a subject and no helper is now read as the finite verb that it is. (2) Folding helper verbs into the verb ("did not break" = break, past, not) had been off
  without anybody noticing since a threshold was lowered for something else. Both mended; the 250-sentence check of the encoder is as before (.936 complete).
- **Decoder**: which helper goes with which form ("has caught", "did not catch"), and beside which words a helper is needed at all, is counted from the treebank (`scripts/count_helpers.py`).
  Of 99 practice replies given as perfect trees it says 80 word for word (55 before); nearly all others are the same thing in another word. No training was needed. It now says a thing
  again with the word it heard for it.
- **The mind reads a conversation once and keeps it**; each thought looks at it afresh. Before, everything was read again in every step.
- 04:55 **Trial 5** (that design, same data as trial 4): new words **.78**, new wording **.66** after 32 min. The old design had .45 and .45.
- 05:48 **My mistake, trial 5's end was lost.** I started trial 6 while trial 5 was still being scored, under the same session name; the clean-up of the new one stopped the machine of the old one
  before its files were copied. Gone: its last weights and its score by kind and by steps. Kept: the readings every 4 minutes (at 40 min: known words .82, new words .78, new wording .64) and
  the weights of minute 24. The two never trained at once. `colab/thinker_run.sh` now takes a lock and starts nothing while another run holds a machine.
- 05:49 **Trial 6**: three nodes written in one step instead of one: learns about twice as fast (.69 on new words after 12 min; trial 5: .39) but ends at the same place (.74 to .77, new wording .60). 256 wide with one
  node: slower (.45 after 36 min), stopped. So neither speed nor size was what held it back.
- 06:00 **What did: storage never said that a king is a he.** Three quarters of the mistakes on known words were he or she for "the prince", "the maid". The encoder has now read the definitions of 6,728 kinds of
  person and put male or female where a definition says so (339 of them). In the practice talks only those have he or she as the right reply.
- 368 more ways of telling and asking, and openers ("By the way, ..."). Two tests said that no everyday word may lie on a named dimension; they now say: only where an anchor or a definition accounts for it.
- 07:25 **Trial 7** started on all of that.
- 07:46 Trial 7 reached **.77 on new words and .61 on new wording** (known words .84) after 20 min on harder material, then **fell apart** (.32 at 35 min) and was stopped. Its best weights are kept. Learning swung too much. I looked for
  the numbers that overflow: not the attention, not growing thoughts, and none in 105,000 replies on the GPU with healthy weights, so the cause is not known for certain. From now on: numbers of full size, slower
  learning, an average of the weights is what counts, and batches that overflow are left out and counted.
- Talking to it (trial 6) showed that it did not know when to stop: it expected to become surer, did not, and thought on. It now stops when thinking on for as long as it was taught to expect did not make it surer.
- New practice: "A did it. Did B?", if one thing is so then another is, "what do I like?", and questions about what was never mentioned. "Taller" can be said now.
- 08:18 **Trial 8** started.
- 08:20 A first start of trial 8 ran out of memory in its one-minute trial (full-size numbers); half the batch.
- 10:23 **Trial 8, the finished version** (`runs/thinker_2026-12-26`, 110 min on a T4, no batch left out, no swings). Both of a pair right: known words .99, **new words .89, new wording .71** (.44 and .45 for the design that the night began with).
  Step 3, measured after five thoughts and not with its own stopping: says so in 96% of what cannot be answered (new wording 91%; mark 90%), gives up wrongly in 0.1% (3.3%; mark under 10%). It always came to an end by itself, after 2.5 thoughts on
  average; harder kinds take a little longer (3 against 2), not much.
- 10:40 **The fixed test, once: 43 of 100 pairs by the automatic rule, 42 after reading all 200 replies. The mark of 50 is missed.** (Old mind 15, word matcher 11.) By group, automatic, of 10: told 4, elsewhere 7, pronouns 7, time 5, change 3,
  two facts 7, nobody said 5, meaning 0, known 1, talk 4. Many replies are right but badly put. The test's replies were read to grade them, so I have now seen its questions.
- The machine stood idle for about 20 min at the end, since the script did not see that the job was done. Mended. Compute units: about 129 before the night, 119.66 after.

## Questions for the morning
1. **Stopping.** You said that time running out is no answer. That holds while it is still getting surer. When three steps later it is less sure than it had expected to be, it now stops and says what it had at its surest. Is that right for you, or should it then
   say that it does not know?
2. **The fixed test.** To grade it I had to read it, and what fails is plain to see. If I now write practice for just those, the next score says less. Three ways: (a) I mend only by group (what words mean, stored facts, what changed) from practice talks of
   my own; (b) you or I make a second test that is kept closed; (c) both. I would take (c).
3. **What to mend first.** Weakest: what words mean (0 of 10) and stored facts (1 of 10). There the mind sees only the kinds and the opposite of a word that is asked about, not what it is made of, what it can do or what its definition says. That belongs in storage. All right to
   have the encoder read the definitions of all words, as it did for people tonight?

## Day of 2026-12-26
- Correction to the morning's report: step 2 was passed by trial 2, whose mind needed its steps. The finished mind of trial 8 does not: it has .883 after one step and .891 after five. It hardly loops.
