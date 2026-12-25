# One sentence, several languages at once (2026-12-24)

`lang` may be a language, several (`("en", "es")`) or several with weights (`{"en": 1, "es": 3}`), in `Reader`, `words_of`, `TreeEncoder`
and `ask.Naomi`. Nothing is trained; the encoder is `runs/trees_2026-12-24b`.

## How

1. **How likely each word is of each language** (`trees.whose`): how usual the spelling is there (counted, `<lang>_kinds.json.gz`; for one never
   counted, by its letters, from the same list), and the words before and after it: people stay in the same language from one word to the next in
   .831 of cases (`data/treebank/switching.json`, counted in 3,944 neighbours of the part of the Miami corpus used to look). These are weights.
   Of 1,731 marked words of the test part, the marked language is the likelier one for .970; it has less than .01 for .005.
2. **Every word has all its options in every language**, each with its language's meanings and share (`Option.of`, `Option.share`).
   What it is in the other language reaches the mind as one more thing it may be (`Node.also`): "red" is the colour and the net.
3. **The table for a pair comes from the language that the head is read in** (`Batch.allowed`). Tables are never averaged: an option belongs to one
   language, and the shares of the options do the mixing.
4. **Parts of speech are weighed within each language, then the languages by their shares** (`TreeNet.tags`). The first version weighed all options
   together and read "vamos *a* la store" with "a" as a number: the nets give wild scores to what a word was never offered as. Found on the
   examples of the task, after the test files had been read once; both runs are given below.

One thing is decided, not weighed: how a written word is taken apart ("al" = a + el, "mom's" = mom + 's) goes by its likeliest language, for a
tree has one row of words. An option of a language with less than `OFFERED` (.00003) for the word stays in the list, but its places are not worked out.

## Data

`UD_Spanish_English-Miami` has no release; its branch `annotating` (CC BY-SA 4.0) has 2,669 spoken sentences as work in progress. Only those marked
"checked" were used, split by conversation before any measuring: 464 to look, 213 for the end (maria40, herring14, herring7, zeledon1).
`UD_Turkish_German-SAGT` (released): dev to look, test for the end. Also there: `UD_Frisian_Dutch-Fame` (no Frisian table here; not used).

## The whole reading handed on (`check_complete.py`)

| sentences with nothing missing, test files | read with en | with es | with both | (both, first version) |
|---|---|---|---|---|
| English and Spanish mixed (Miami, 213; 207, 197, 197 lined up) | .140 | .503 | **.898** | .898 |
| English alone (GUM, 150) | .973 | | **.980** | .980 |
| Spanish alone (AnCora, 150; 148 lined up) | | .993 | **1.000** | 1.000 |

Mixed, places and relations alone .959, parts of speech alone .934. One sentence is .005 to .007, so "both" is as good as "its own", no better.
What is missing in the mixed ones (seen in the part to look): two ways to mark the same thing ("voy" as AUX, "como" as ADP, "several" as DET), words
said twice, and mistakes of an unfinished treebank. The likeliest places get a little less weight with both: everything from .003 up, English
.853 -> .840, Spanish .791 -> .764 (test, first version).

## Does the net follow a mixed table it was never given? Yes, where the languages differ (`check_mixed.py`)

The net that sees the form only, parts of speech given, each word's language as marked by people. Heads right, test parts:

| | Turkish and German, 400 sentences (Turkish never trained on) | English and Spanish, 213 |
|---|---|---|
| all words by the first table | .521 | .746 |
| all by the second | .592 | .726 |
| **each head by its own** | **.621** | .741 |
| each head by the wrong one | .512 | .732 |
| own, links between the two languages (.15 and .20 of all) | .436 | .702 |

English and Spanish are so alike that the table makes no difference beyond chance. Links between two languages are the weak place in Turkish and German.

## Training (written, not run)

- `train_trees.py --train en+es:FILE` reads a training file with both at once, as sentences are read when nobody says which language it is.
- `--mixed SHARE`: that share of the made-up word orders are of two made-up languages in one sentence, each part ordered by the table of its head's
  language, and each word also given another word's options as "the same spelling in the other language", with a share.

Checked: 18 sentences, six steps on the CPU, both nets: the loss falls (words 1.32 -> .44, form 1.60 -> .60).
**GPU job** (T4, both nets side by side, 20 min; go on from `best.pt` with `--init`): the four training files as `en+es:` and the 38 others as now,
`--other-orders 0.5 --mixed 0.4`. It passes if Turkish and German "each its own" gains (.621 now) and the pure test files keep their numbers.
Not needed for use.

## Any set of languages, and all of them as the default

Tried with the unfinished files of the other branches, seven at once (en, es, fr, it, pt, nl, id), from a scratch copy:

| nothing missing, first 80 of each test file | its own | en + es | all seven |
|---|---|---|---|
| English and Spanish mixed (73, 73, 74 lined up) | | .904 | **.946** |
| English alone (80) | .975 | | **.988** |
| Spanish alone (80; 79 with seven) | .988 | | **1.000** |

More languages only add to the lists, so a gap in one may be closed by another by chance; read it as "no loss", not as a gain.


- The right language is the likeliest for .925 (Indonesian) to .986 (Dutch) of the words of 150 dev sentences each; it falls below .00003 for .0002 to .011.
- **Cost:** .24 s a sentence with two and about .45 with seven, against .15 to .2 with one (one thread, 30 sentences, busy machine). Every
  language's files are in memory. Meanings a word: 13.2, 13.6 with two, 21.1 with seven, nearly all of the extra ones with shares under .01.
- So all at once can be the default. The mind has not been trained on the longer lists, and what it does with them is not measured.

## Open

- Spanish "come" has no "comer" (nor its meaning): the counted forms have it as a name once. A gap of the Spanish list, not of mixing.
- `known_names` from counted capitals is used only if every language given has a `_casing` file (Spanish has none).
- `ask.Naomi` answers yes and no in the first language given. `Reader(use_encoder=False)` still takes one language.
- After merging Claude_Redemption (names among the readings, GPU reading): mixed .904 of 73 and English .975 of 80, as before.
- After merging swarm/coverage (the gate now looks at the graph that the mind gets, so these are not comparable with the table above), first 60 of
  each test file, all complete / strict: mixed .949 / .900 with both; English .967 / .933 with both, .950 / .917 alone; Spanish 1.000 / .967 with both and alone.
