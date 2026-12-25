# Audit of the code (branch swarm/audit-code)

## 1. What is on the path
Live: `ask`, `reader`, `trees`, `memory`, `mind`, `tree`, `types`, `grammar`; of the old `encoder.py` only `build_tree`, `decode_heads`, `tree_score`, `TokenInfo`; `nsm_ct/ground`, `corpus_text`; `pos_tagger.py`. Training only: `treebank`, `train_trees`, `puzzles`, `stories`, `marked`, `train_mind`.

Deleted (about 10,200 lines): 12 modules (thought_loop, reading_loop, semantic_goal_loop, the word-sense experiments, typed_fact_bank, prose_bridge), 23 scripts, 6 test files, 7 notebooks (six call scripts that no longer exist), `data/thought_loop`, `configs`, `logs`, the readings half of `encoder.py` (870 lines), the spaCy tagger, unused types. RESEARCH_NOTES still names them.

Not sure, left:
- `decoder, orderer, referee, roundtrip, score`, the rest of `encoder.py`, `train_naomi_*`, `eval_naomi_*`, `build_gold_v7`, `build_treebank_gold`: one group. It goes when the new decoder is in use.
- The grammar parser (`quantum_parser` except `pos_tagger`; `nsm_ct/{input_encoder,quantum_adapter,structure,tokenizer,data_structures}`; the parser half of `reader.py`): used by `train_trees --teach` (in no run script) and by that group.
- Checkpoints of 12-23 and `form_2026-12-24` in `runs/`.

## 2. Bugs, each shown by a small case, fixed, with a test
| | shown by | now |
|---|---|---|
| A word that may be a name lost that reading unless it came first (`trees._open`; `Grapher.meaning`) | "Did Anna see Will?": name .13, dropped. A marked name or number was missing in 36 of 449 dev sentences (GUM 17 of 150, EWT 12 of 149, AnCora 7 of 150) | 0 of 449 |
| Memory: if the nearest statement did not fit, the search ended, so one long sentence could leave the mind with nothing | made-up memory of three | shorter ones are still found |
| A missing encoder file gave empty readings without a word (a test demanded it) | `Reader(encoder_ckpt="missing")` | an error |
| Readings kept on disk did not say which encoder made them, so a new encoder got the old one's | two made-up encoders, one file | the file's hash is in the key |
| "She said no. He left." and text in curly quotes were not split; "Etc! He" neither | 6 cases | split |
| `ask("?")` crashed far from the cause | | says that the question has no words (no test) |
| `stories.py --read`: after a break, everything written later could not be read again | made-up broken file | the broken end is cut off |

Typed stories, mind of round 8, the 172 questions: 97 right before, 96 after. That mind was not trained on any of this, so it says only that nothing broke.

**The gate is measured in the wrong place.** `check_complete.py` asks `enc.shares`, not the tree, and `check_delivered.py` skips words without meanings. So neither saw the lost names, and .936 to .976 was too high for what the mind really got. It should read `Tree.open` and `Node.also`.

## 3. Found, not fixed
1. **Memory of the mind's training.** `Points.mix` makes a new row for almost every word in context, as the weights differ each time: 1,856 words 1,180 rows, 3,674 words 2,220, 7,143 words 4,009. `pairs()` is rows x rows x 4 bytes: at the same rate (an estimate) 40,000 words need about 2 GB, 200,000 about 40 GB. Compare inside a batch, on the GPU, instead of keeping all pairs.
2. **Helper verbs.** `_finish` folds "did, will, can" into their verb only if all their other readings together have under .00003. English dev: 45 of 168 folded; Spanish: 0 of 76. Which ones is chance, and it undoes "one tree in two languages". Fold never (simplest, and nothing is dropped) or fold always and keep the other readings.
3. **Yes-or-no cuts at .5** in `_finish`: unsaid subject, order/question, passive, agent. The mind does not get `Node.sure`. For the passive, 41 of 631 Spanish verbs (English 12 of 764) lie between .1 and .9. Hand on both links in `Tree.open` with their weights, and what is added as an edge with its weight.
4. **Scores of the languages without a dictionary use people's parts of speech and features**: `train_trees.words_as_marked` puts the marked tag first and into `HINTS`. "Turkish .588, Welsh .717, Tamil .679" are with these given. The notes do not say so.
5. **Spanish meanings have no counts**: `memory.usual` compares Spanish lemmas with English ones, so all counts are 0 and only the order of the wordnet file decides ("banco": bank.n.09 first, .37). Count per synset, as data.
6. Puzzles: `ReadPuzzles` empties `also` for every exchanged word, so people and things in puzzles have one part of speech, in real text several.
7. The model kept by `train_trees` is still chosen by first guesses, though the gate is completeness.
8. `Memory.words` finds by the likeliest reading only.
9. The committed `usvs_meta.json` (20 MB) is of an older USVS than the vectors: two tests fail in a fresh checkout and pass with the right file. Take it out of git, or build it.
10. Numbers are torn apart ("1,000", "3.5"): fixed on swarm/math, so left alone here.
11. **FairytaleQA text is in the repository**, its test part too: `data/corpus/k12_fairytaleqa_{train,val,test}.txt`, `runs/k12_fairytaleqa_manifest.jsonl`, `runs/fairytaleqa_episodes*.jsonl`. Not touched: taking it out of the history is the owner's decision.

## 4. Principles
| where | verdict |
|---|---|
| `_SIGNS, _DASHES, _ROMAN, _ALSO` | now data (`data/word_classes.json`), same values. `_ALSO` is typed by hand and should be counted from the 40 treebanks |
| `_all_it_may_be` | six rules on spelling. Right place: one counted table per language (spelling, else ending, else shape -> parts of speech), made by the count scripts |
| `_finish` | the passive exchange and helpers are grammar in code; see 3.2 and 3.3 |
| `memory.usual`, half to the function word | a number made up in code. Count it: SemCor and the treebanks say how often "have" is the helper |
| `pos_tagger.py` | the worst: separate code for English and Spanish, "I" and "A" by name, a chain of fallbacks, missing files read as empty. `tag_by_files` does it for any language: use it for all, after a gate run |
| `reader._wn_*`, `sense_candidates` | `except Exception` turns a missing wordnet into words without meanings (swarm/vocab rewrites this) |
| `reader.read(use_encoder=False)` | a second way to read; goes with the grammar parser |
| `mind.py` | names no dimension. `function_axes` picks the axes without ":" in the name for a thought's own values: a role by naming habit; say it in the USVS file |
| the literals test | an allow-list of several hundred words, and it does not see capitals or signs. It proves little |

## 5. Documents
Rewritten: both READMEs. Brought up to date: NAOMI_MODEL.md. Outdated: GOALS.md below its table; CLAUDE.md (branch `master`, `archive/` which does not exist, "encoder and decoder as a pair"); BRANCHES.md; MIND_ARCHITECTURE.md (all its modules are gone); `dev/INDEX.md`; nearly all of `dev/design` except NAOMI_MODEL; `quantum_parser/{README,STATUS,ARCHITECTURE,QUICK_START,RECENT_UPDATES,TRANSLATION_DESIGN}.md`.

## 6. The three greatest risks
1. **"Nothing missing" is bought by offering nearly everything.** 26 to 36 places with relations a word, from .00003. A gate without a price is passed by offering all. The mind must then do the parsing again, and both trials of choosing by context gained nothing (.742 against .740). *Do*: report the gate with its cost, and before any long run show on unseen marked text that the mind beats the encoder's first choice. If it cannot, all these readings are noise to it.
2. **Reasoning is shown on puzzles we wrote, reading on 23 stories.** Puzzles .99, people's questions .29 to .37. Typed stories, unlike the puzzles, are near half. *Do*: one fixed outside set, scored once a round; more kinds of text before more puzzle kinds; always beside a plain baseline.
3. **Knowledge and memory are thinner than the claim.** Retrieval is by equal words, so a pronoun, a synonym or a Spanish question about an English text finds nothing once memory is larger than 220 words; thoughts are thrown away after each answer; no rule is ever learned. So "learns on the device" is not there yet. *Do*: find by USVS closeness, which all three parts already share, and write thoughts back as statements with their certainty.
