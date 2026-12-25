# The decoder: a meaning tree to a sentence, in any language that has files (2026-12-25)

`src/naomi/decoder.py`, `scripts/{count_orders,train_decoder,check_decoder}.py`, `colab/decoder_runs.sh`. **Nothing is trained yet**: every number here is
of the untrained net, whose last layers begin at zero, so that it says what the counts say.

## How it works
- *Words*: the files backwards. Meaning -> words of the language (wordnet; for function words the entries whose point is alike), base form -> forms
  (`lexicons/<lang>_paradigms.json.gz`, counted: spelling, count, what it says). A form never met is made from the endings that base forms with
  the same ending take ("caminar" -> "caminó"). All kept, with weights.
- *Net* (464,714 parameters, `SayNet`): for each node, which side of its head and how near (a probability for every order), which of its forms, and
  whether a pronoun that nobody spoke is said. It is given the grammar table, the counted orders, and what the forms can say. It sees no meanings.
- *Counted orders* (`data/treebank/counted_orders.json.gz`, 43 languages): the encoder's table says only whether a side is taken. On dev files that settles the
  side of .72 (German) to .92 (Tamil) of the links; the share on each side settles .83 to .96. So the same count is kept finer, with nearness and
  how often a pronoun as subject is said. This is an addition to "the same table"; the run has a control without it.
- *Training*: UD trees of 40 languages, half of them put into made-up languages (kinds of dependents change sides, near and far change places, the tables say so).
  Passives are turned round first, as the encoder hands them on.

## The old one
Right in it: a net that orders head and children pair by pair, no position given, subtrees kept together. Older than today's trees: `Node.form`, helpers, unspoken
words, passives. Against the principles: fallbacks where the net or a word is missing. Its checkpoint `usvs3_best.pt` is not in the repository, so it ran on
the hand-written grammar with ties broken by **where the word had stood in the text**. Deleted: old `decoder.py`, `orderer.py`, `roundtrip.py`, `referee.py`, their
scripts, tests and `runs/naomi_orderer`. `ask.py` never used them.

## 1. Words, no training (200 dev sentences: EWT, AnCora; each word alone; names, numbers, punctuation left out)
| | n | right spelling among the options | first | in the first five |
|---|---|---|---|---|
| en closed / open, base form given | 885 / 888 | 1.000 / .999 | .886 / .902 | .994 / .998 |
| en closed / open, only the point given | | .995 / .999 | .918 / .839 | .994 / .982 |
| es closed / open, base form given | 2438 / 2137 | 1.000 / .983 | .790 / .797 | .990 / .976 |
| es closed / open, only the point given | | 1.000 / .964 | .790 / .728 | .989 / .936 |

Easier than it sounds: the form given is read off the spelling itself, and "the point" is all the meanings of the word, not one chosen meaning.
What is not first in Spanish is mostly agreement ("el, la, los"), which only the tree can tell.

## 2. Order, untrained (dev, up to 300 sentences; base forms, tags and relations as people marked them)
| | whole order right | neighbours | side | form | neighbours with the English table |
|---|---|---|---|---|---|
| English | .323 | .693 | .897 | .893 | |
| Spanish | .087 | .707 | .893 | .700 | .575 |
| Turkish | .353 | .603 | .873 | .481 | .270 |
| Welsh | .217 | .743 | .905 | .682 | .407 |
| Tamil (80) | .162 | .652 | .946 | .647 | .193 |

In the data of the job the words come from two treebanks each for English and Spanish; there the untrained net has .894 and .761 of the forms, the rest is the same.
Checked on the CPU: the data loads (100,189 sentences, 1.83 million words), three steps run; in a test and on one batch the loss falls over 5 to 8 steps.

**The GPU job** (`colab/decoder_runs.sh`, T4, one-minute trial, then two nets side by side for 25 min: `counts`, and `table` without the counted orders).
Data: `dec.train` (43 MB) and `dec.dev` (1 MB), built by `UD=/tmp/udmany S=DIR bash colab/decoder_runs.sh build`; ready in
`/home/claude/swarm/decset`, to go to `/content/decset`. Licensed text, not for the repository. About half a second a step on one CPU core: some 7 passes.

Pass marks, set before any training (`counts`, same dev sentences, own table):
1. English: whole order >= .50, neighbours >= .82. Spanish: >= .25 and >= .80.
2. Forms: English >= .93, Spanish >= .88.
3. Turkish, Welsh, Tamil (never trained): neighbours on average >= .03 above the table here, none more than .01 below.
4. Each of these three loses >= .15 of the neighbours with the English table.
5. `counts` beats `table` by >= .03 neighbours, average of the three. If not, the counted orders are deleted.
6. Round trip (below): links kept >= .77 English, >= .82 Spanish.

The dev sentences also choose the checkpoint (only by the languages trained on), so the final word needs the test files.

## 3. Round trip: text -> tree -> text -> tree (100 dev sentences of at most 25 words; share of the first tree found in the second, by base form and link)
| | nodes | links | whole tree |
|---|---|---|---|
| English, today | .907 | .693 | .303 |
| the same words in their own order, unpointed | .959 | .843 | .545 |
| Spanish, today | .879 | .715 | .100 |
| the same words in their own order, unpointed | .988 | .915 | .480 |

The decoder sees neither word numbers nor the order in which nodes are listed. Before the last merge and the last change to function words, old and new on the same
sentences: English links .612 old, .643 new; Spanish .161 old, .705 new. Shown the numbers, the old one had .826 in English: that was the text's own order.

## 4. Ten translations, untrained
| read | said | |
|---|---|---|
| Anna gave the lamp to Peter. | anna dio el lámpara para peter | understandable; el/la, para |
| The children did not eat the red apples. | el hijos no había comer el manzanas rojo | bad: agreement, helper, "hijos" |
| She walked home yesterday. | ella en la diana andaba yesterday | wrong: "home" as a target; no adverb in the Spanish wordnet |
| My brother has two dogs. | mi hermano posee two perros | understandable; number words are names to us and are not translated |
| The old man lives in a small house. | el hombre viejo habita en un casa menudo | understandable; agreement |
| I want to buy a car. | yo quiere comprar un auto | understandable; person |
| La niña comió una manzana. | the child ate a apple | nearly right; "girl" lost, a/an |
| Mi hermano vive en Madrid. | my brother is in madrid | "vive" as "is": meaning half lost |
| Quiero comprar una casa roja. | i want i buy a red house | understandable; second "i", no "to" |
| Los hombres trabajaron en la ciudad. | the men worked in the city | right |

One of ten is right, one nearly, five more can be understood. Agreement and person are what the net is to learn. Meanings are not chosen here: the first ones weigh most.

## Open
- Helpers: `TreeEncoder._finish` folds a helper into its verb only if the helper can be no other part of speech. Since every word carries all it may be, that is
  almost never so now ("will", "was", "did" stayed nodes in the trees looked at). The decoder does both, but English and Spanish trees grow apart by it.
- Which helper is put in for a folded one is by nearest point, not learned (`_helper`, `SHORT`); so are `HALF` and `NEAR_POINT`, which are typed numbers.
- No punctuation, no capitals, no a/an, no number words across languages. Sentences whose links cross cannot be said in their own order.
- A new language needs a paradigms file, a counted order and a lexicon file; `scripts/count_orders.py` makes the first two from a treebank.
