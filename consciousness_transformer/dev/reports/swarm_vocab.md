# Words in the memory (swarm/vocab, 2026-12-25)

The encoder gets every word from one place, `naomi/words.py`; it asks neither the tagger, the lexicon files nor the wordnet any more. The memory adds
words to that place by statements like any other. What decides to add them, the mind, is not trained yet.

## 1. Where words came from, and what is left
| what | before | now |
|---|---|---|
| parts of speech at first sight | `pos_tagger.tag_sentence / tag_spanish_sentence / tag_by_files`, `readings_of` | `Words.in_sentence`, `Words.may_be` |
| all else a word may be | `trees._all_it_may_be` with `forms`, `_kinds`, `_by_letters`, `_counts` (wordnet) | the same rules in `trees._all_it_may_be`, asking `Words` only |
| base forms, meanings | `reader._wn_lemmas, _wn_senses, _bases, _bases_by_ending, sense_candidates`, `USVS.senses_of_surface` | `Words.lemmas`, `Words.meanings` |
| what a form says | `pos_tagger.suggests, form_says` | `Words.suggests, form_says` |
| how usual a meaning is | `memory.usual` (wordnet counts) | `Words.count` |

**Still beside it:** splitting text into words (`corpus_text`: which spellings are one word, Spanish verbs with pronouns); points of our own function
words (`USVS.extend` reads `en.json`, `es.json`); degree, helpers and answers in the same files; the new decoder, which goes from a meaning to words and
still asks the wordnet and `<lang>_paradigms.json.gz` (the store has both directions in it, so it can be moved over); the grammar parser, which is only a teacher.

## 2. The store
`data/words/<lang>.txt.gz`: a line for each spelling, parsed when the word is met. A form points to its base form; the base form has the meanings with their
counts. Endings and the rules for base forms are in the same file. `scripts/build_words.py en es` makes it from the lexicon files, counted lists and wordnet
(2.5 min). **After any change of `quantum_parser/lexicons/` it must be run again.** Another language needs only its files and its name on that line.

| | English | Spanish |
|---|---|---|
| spellings | 177,289 | 145,853 |
| file | 1.99 MB | 1.47 MB |
| load | 0.39 s | 0.30 s |
| one gz json: load | 1.18 s | 0.73 s |
| sqlite: size | 20.1 MB | 15.0 MB |
| first look-up, ours / sqlite | 5 / 15 µs | 9 / 14 µs |

**The same options as before.** Old code (Claude_Redemption at 59ca3cb) against new: same first reading, parts of speech, marks, base forms, meanings and hints.

| | English | Spanish |
|---|---|---|
| 500 sentences of dev files (7,848 and 14,251 words) | 0 differ | 0 differ |
| 200 of them with known names | 0 | 0 |
| 6,000 spellings, each in four places (24,000; against swarm/coverage, 7af6f37; 1,000 of them again against 59ca3cb) | 0 | 0 |
| 75 odd ones (unknown words, numbers, signs) | 0 | 0 |

Two things are not compared: the order of the options after the first, and repeats. The old way listed each adjective's meanings twice (7% of all meanings
handed on in English); now once. Read with both languages at once, 200 of
the sentences: the same, but for hints that differ by .00001 in ten.

`check_complete.py`, 150 sentences each, old and new the same: GUM test .940 (every word asked: .907), AnCora test .993 (.953). `check_complete.py` and `marked.py`
had to learn that an open meaning stands for a part of speech; `marked.py` was also broken on Claude_Redemption by the merge before (a reading now has its form as a fourth part).

**Speed**, words per second for the word lists alone, sentences seen for the first time, one run after the other with other jobs beside them: English 3,553 -> 4,319,
Spanish 3,798 -> 5,858. The nets take most of the time of reading; reading as a whole was not timed.

**Found:** 15% of the words in Spanish text (1,064 of 7,103, GSD dev) have no meaning at all, "que" and "finalmente" among them; in English 2.6%. Old oddities that
were kept so that nothing changes: a capital "Well", "Right", "Open" at the start of a sentence is first taken for a name; Spanish does not look
at quotation marks or counted capitals.

## 3. Learning a word
**A word nobody knows** is handed on as every part of speech, each with an open meaning of its own (`new.en.glorp.VERB`) at the point that words of that class
have in common, and as a name. Before, only the first reached the mind, for the others had no meanings. "The glorp ate the leaves" and "They glorp every day":
noun, verb, adjective, adverb, interjection and foreign word all arrive (`tests/test_words.py`). The places are there for all of them, but in one list: which place goes
with which part of speech is not said, for any word.

**An entry is a statement** (`Memory.learn`): one node with spelling, base form, part of speech, and a point or known meanings, with a weight and a source. The
meaning of the word is the sum of what was told. Nothing is overwritten; saving, loading and `clear(layer)` are those of all statements. What was read earlier
gets the new meaning, and loses it when it is forgotten. The same call does a new meaning of a known word, a new form ("glorpen" of "glorp"),
and another language's word ("perro" with the meanings of dog; "perros" then follows). Limit: a known word that was read earlier does not get a meaning learned later.

**What a sentence tells** (`Memory.told`): the mean of the points of its other words. No rule, no dimension named. After "A glorp is a small green animal. The
glorp ate the leaves. The glorp slept in its nest." animal.n.01 is 5th of 82,000 noun meanings. After the first sentence alone it was 1st: use adds noise.

**40 real words hidden and learned back** (`scripts/check_learning.py`; 20 nouns, 12 verbs, 8 adjectives; place of the true meaning among all of its part of speech):

| learned from | median place | first 100 | first 1% | it or its hypernym: median, first 100 |
|---|---|---|---|---|
| definition | 17 | .72 | .82 | 12, .75 |
| example sentences | 9,060 | .05 | .07 | 6,561, .05 |
| both | 26 | .60 | .78 | 19, .70 |
| parts of the word alone | 7,474 | .07 | .12 | 7,190, .07 |
| definition + parts | 24 | .60 | .72 | 22, .62 |
| examples + parts | 6,208 | .12 | .17 | 5,100, .12 |
| most frequent meanings | 2,692 | .00 | .12 | 884, .10 |
| random | 15,061 | .00 | .00 | 9,646, .03 |

- **Being told works; meeting the word in use does not**: one or two examples are worse than always guessing the commonest meanings.
- The definitions flatter: some axes of the space were made from these definitions. Compared without those axes: median 110, first 100 .50.
- Tried and dropped, on 40 other words: weighing each word by the way it hangs together with the new one (counted on 2,800 treebank trees), and adding what
  stands in the same place elsewhere (9,300 trees). Neither beat the plain mean.
- The part of speech was given, not guessed. It was among those handed on in .97 of 92 sentences.

**Etymology.** The owner is right that context is enough where the word is explained: parts make that slightly worse (17 -> 24). Where it is only used they
help a little (9,060 -> 6,208), still worse than guessing the commonest. No side model, and no stored affix points for now; if ever, as one more telling with a small weight.
Latin roots shared with Spanish were not measured.

## 4. The mind pointing at the word itself
What was missing: (a) a graph had the base form only as a label, so nothing led back from a node to its spelling; (b) the parts of speech of an unknown word did not
arrive, so none could be chosen; (c) the choice of meaning stayed inside the net; (d) thoughts are thrown away after the answer.
Done, without new weights: `Graph.nodes`, open meanings, `Out.means` (from the audit of the mind; only for one that reads once), and `memory.entry_of`: a thought is an entry if its first part points at the word; the
part of speech is the meaning chosen there; the point is what its other parts point at, with its own values. `Memory.learn` writes it.
**Missing and to be trained:** one more output for each thought, "keep this" (a number from the thinker's state), and the call in `ask.py`. A tree also does not say its language; the caller does.

**Puzzles** (`scripts/new_words.py`, `data/puzzles/new_words.json`, data only): told of a new word, then all is forgotten but the entries, then the word is used and a question asked.
Right answers alone thus teach what to write. Five kinds: told what it is, worked out from use, means a known word, a verb by its place, only a name (nothing worth
writing). With the entry written by arithmetic the used word gets its meaning in 46 of 47.

**GPU job, not run:** (1) the encoder, with 5% of the known words of its training text hidden at random: it calls an unknown word in small letters a name first
(.6 to .7 for "glorp"); (2) the mind with the keep output, on these puzzles among the others, 25 min on a T4. Writing is a yes or no, so in training the
entry should be added in proportion to how far it is kept.
