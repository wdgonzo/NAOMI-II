# consciousness_transformer: what is where

The model in two pages: [`dev/design/NAOMI_MODEL.md`](dev/design/NAOMI_MODEL.md). Status: `../GOALS.md`. All measurements: `RESEARCH_NOTES.md`.

## text -> encoder -> memory -> mind -> answer (`src/naomi/`)

| file | |
|---|---|
| `ask.py` | ties the parts together: `Naomi.tell`, `Naomi.ask` |
| `reader.py` | sentence -> words with their meanings (language files, wordnet, USVS); calls the encoder |
| `trees.py` | the encoder: two nets, one that knows words and one that sees the form only; a tree with every place, relation, part of speech and meaning, each with a weight |
| `encoder.py` | of an older encoder. The live path uses only `build_tree`, `decode_heads` and a few names of it; the rest serves the decoder's scripts |
| `memory.py` | stores statements in layers, finds those that hang together with a question |
| `mind.py` | the mind: a small trained net that looks, writes thoughts, chooses readings, answers |
| `tree.py`, `types.py`, `grammar.py` | the tree itself, files, the grammar file as a table |
| `treebank.py` | trees made by people (UD) in our terms; training only |
| `decoder.py`, `orderer.py`, `referee.py`, `roundtrip.py`, `score.py` | tree -> text and its checks; not on the path above |

`src/nsm_ct/`: `ground/` builds and loads USVS, `corpus_text.py` splits text into sentences and words, the rest is the bridge to the grammar parser.

## Scripts

Train: `train_trees.py` (encoder), `puzzles.py`, `stories.py`, `marked.py`, `train_mind.py` (mind). Count: `count_grammars.py`, `count_kinds.py`.
The gate before the mind is trained: `check_complete.py`; what really reaches it: `check_delivered.py`. The mind: `check_mind.py`,
`check_typed.py`, `check_stories.py`, `check_swaps.py`. The other `check_*` look at one side of the encoder each.
