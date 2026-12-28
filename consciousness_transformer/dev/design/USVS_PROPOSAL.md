# USVS 3: a proposal (2026-12-26, not adopted; nothing that runs uses it)

## What was wrong, and why
1. **A bug: French "or" negates English definitions.** The builder pools the negation words of all languages. "Or" (French "yet") therefore turned round the next three words in every English definition that contains "or". 28,327 of 117,659 definitions have no English negation at all and were hit (nearly all by "or", a few by "sin", "non", "al"). "Have **or possess**" put *own* at -.39 inside *have*, hence have/own .02. With only this mended in the old builder, have/own is .33.
2. **Meanings of definition words were guessed**, mostly by the first dictionary sense ("concrete" in *have* became the building material), although people had chosen them by hand in the Princeton Gloss Corpus.
3. **Verbs start with little**: 48% of verb pairs of one VerbNet class have (almost) nothing in common. The new design hardly changes that share (47%); what it does have in common is better.
4. **Opposites were laid on one line even when there are three.** Male, female and androgynous all exclude each other. And 56% of the listed opposites among verbs and 36% among nouns did not part (built in, and still not below 0).
5. **"King - man + woman"** never worked, not even by luck: asking only "what is near woman" does better (first answer right .195 against .17). King/queen has a private scale besides man/woman.

A separate defect, not of USVS: **NLTK 3.10.4 numbers 2,007 adjectives differently from our files** ("able.s.04" is now "able.s.03"). 489 of our names now mean something else there and 1,518 do not exist. Every `wn.synset(name)` in the project is affected where that version is installed. `wordnet_as_named()` in `scripts/read_glosses3.py` sets the names right.

## The new design
A dimension is a meaning, or a pair of opposites. Four blocks: `lex:` subject field, `anc:` what it is a kind of, `about:` what is said of it, `scale:` where it lies between two opposites.

    up    = 1 + 1/2 KIND + 1/4 KIND^2 + ...       a thing has what its kinds have, half as much per step
    point = up x (1 + every other link x up)       definition, word family, see-also, part, cause ...
    and an opposite is said NOT to be the other: hot has -1 on about:cold

- **Transparent**: every value is a sum of ways, and each way is a chain of dictionary links. `python scripts/build_usvs3.py --why own.v.01 about:have.v.01` prints them. For 598 values drawn at random the ways add up to the value (gap at most .0005, rounding). On average there are 2 ways, 47 at most. Each definition link says whether a person, a program or a guess chose the meaning.
- **Addable**: links go one way only, so a new meaning moves no other point.
- **Negation is counted, not listed**: a word that stands before a meaning's own opposite ("unfree: *not* free") but not before similar meanings. That gives 16 words, among them not (299 times against 4), lacking, without, no, remove, absence, fail. It turns only the next word with a meaning. By eye about 35 of 40 are right.
- Weights: about a dozen numbers, set by hand on one half of the outside tests. Results hardly move when they do.

## Old against new
"Outside" = the source went into neither build. For ratings, the best pair of meanings of the two words counts (with first meanings: verbs .30 to .36, SimLex .44 to .45, MEN .41 to .49). These figures are from the half of the pairs that no weight was chosen on. The kind block was changed once after a first look at these figures (far-up kinds had been lost); fields and the negation count came after it too, all three chosen on the other half.

| | old | old, "or" mended | new |
|---|---|---|---|
| outside: as people rate verbs (SimVerb) / words (SimLex) / words (MEN) | .48 / .49 / .48 | .49 / .51 / .48 | **.54 / .58 / .57** |
| outside: verbs of one VerbNet class against any two (area) | .74 | .75 | **.78** |
| outside: same against sisters in the wordnet that VerbNet keeps apart | .24 | .24 | **.13, worse** |
| outside: family questions, first / in five | .17 / .40 | .18 / .40 | **.14 / .27, worse** |
| opposites below 0 (built in) | .91 | .91 | **.99** |
| opposites the wordnet does not list, below 0: adjectives / verbs / nouns | .78 / .04 / .06 | .78 / .02 / .05 | **.91 / .34 / .14** |
| alike in meaning but wrongly below 0: adjectives / verbs / nouns | .029 / .017 / .026 | **.013 / .003 / .003** | .030 / .010 / .003 |
| links taken out before the build: kind of (things / doings) | .96 / .90 | | **.99 / .94** |
| ... near to / see also / word family / part / entails (only 63) | .65 / .65 / .64 / .89 / .85 | | **.79 / .71 / .88 / .96 / .87** |
| ... opposites: below 0 / apart from any two (area) | .30 / .65 | | **.40** / .59, mixed |
| "red ball" / "big red ball", all found among all usual words | .97 / **.82** | .96 / .81 | .98 / .74, worse for three |
| which of 15 is a .. (built in): things / doings | .85 / .86 | .84 / .86 | .87 / .97 |
| dimensions / values in a meaning | 32,577 / 19 | 32,577 / 19 | **63,280 / 37** (twice as big) |
| time to build | 58 s | 61 s | 58 s |

(Links taken out: 15% of each kind, both designs built again without them. The old one keeps the subject field there, and so does the new one.)

## "Told big, asked small": from the two points alone
Kept, and tested: compare the points; below 0 they exclude each other. Nothing is looked up. Two cautions:
- **The dark/bright gap is general.** The row above takes, of all meanings of two words, the pair with most to do with each other. Taking only each word's main meaning, of 866 pairs of opposite adjectives that the wordnet does not list as such only 38% are below 0 (old 31%). 18% are linked through a similar word, and those work (.99). 80% are linked in no way (.28). dark.a.01/bright.a.01 themselves: .09 (old .04), **not solved**. What did improve: those pairs now mostly read "open" (55%) and no longer "goes together" (7%, was 58%).
- **Degree does not work.** On hot/cold the new values run in the right order (hot 1.5, warm .75, cool -1.04, cold -1.5; before only +1 and -1). But on words that people put in order from weak to strong, the stronger lies further out in 204 pairs and less far in 230: chance. How near a word is to the end of a scale in the wordnet is not how strong it is.
- Verbs and nouns: listed opposites now part (.96 and .93, before .44 and .64), unlisted mostly not. Kinds: "a dog is an animal" is read off `anc:` exactly, as before. That a dog is *not* a cat is nowhere in the wordnet, and must stay open.

## How to add
`Space3.add(links, new=[...])`, shown and checked by `scripts/show_usvs3.py`:
- *florp* (a small dog, not dangerous): one new row, **0 old points changed**.
- "Puppies chew": only *puppy* changed. "Dogs are loyal": 191 meanings, dog and its kinds, florp too, each by a printed amount.
- *Glimmy*, opposite of loud: lands at the other end of the existing scale; 0 old points changed.
- The florp and both facts are as in a whole new build from the same links (gap .001, from the point where fading kinds are cut off). For the new opposite only "nothing old moved" was checked, not a new build.

A new dimension is a new column that old meanings mostly do not have; the network's old inputs stay as they were.

## What it would break or need
- Every trained encoder, decoder and mind: other dimensions, twice as many. It needs retraining, so it is a decision for the owner.
- `prop:`, `attr:`, `mero:`, `cause:`, `ent:`, `id:` are gone by name. `load_usvs` and `is_a` work unchanged (kinds identical in a sample of about 1,200 meanings).
- `kind_overlap` must weigh kinds by rarity itself: dog/tool gives .50 instead of .05 now.
- `add` works on the builder's full tables, not yet on the loaded file. The file leaves out values under .1 and meanings that fewer than 5 points use.
- The files are 52 MB. The gloss corpus is under the WordNet licence and may be passed on. The test sets are not in the repository.

## Unsolved
Degree; opposites that no link connects; family questions; three descriptions in one point; "not *having* a good education" turns "having", not "education"; for a third of the definition words the meaning is a guess.

## Advice
Mend the "or" bug and the NLTK names now: small, and nearly free of drawbacks (but the points shift, so trained parts must be checked). Take USVS 3 at the next point where everything is trained anew anyway.
