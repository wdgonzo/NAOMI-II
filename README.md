# NAOMI

NAOMI is a small system that holds short conversations. It answers from what it was told and what it has stored, says when it does not know, and can show what a reply rests on.

## Talk to it

You need Python 3.10 or newer, about 1.5 GB of disk, no graphics card, and the word table `naomi_words.npz` in this folder (it is not in the repository: it holds share-alike sources).

```bash
git clone --depth 1 -b Claude_Redemption https://github.com/wdgonzo/NAOMI-II.git
cd NAOMI-II
./talk.sh            # Windows: double-click talk.bat
```

The first start sets everything up in `.talk/` (some minutes). After that it loads in about half a minute.

```
you    > Peter gave the lamp to Anna.
you    > Who has the lamp?
NAOMI  > Anna has the lamp.
```

A line that ends in `?` gets a reply; any other line is only remembered. `/why` what it judged and which facts it went to, `/heard` how it understood the last line, `/tree` the reply before it became words, `/new` another conversation, `/bye`.

**What to expect.** This is research, not a product. Short plain sentences work best; several about the same people are fine. Of 50 talks as people type them, 39 replies were right word for word (2026-12-31). `/why` also shows which sentences it went to. `/read FILE` reads a text and keeps every sentence of it, to be asked about; that is new and mostly wrong still (2 to 6 of 20 questions). It does badly at: reasons and rules of more than two steps, full names, "how" questions, and anything about the world beyond what words mean.

The older mind (`scripts/chat.py`, the thinker of 2026-12-26) still runs, and needs no word table.

## How it works

Knowing is stored and thinking is trained. Text becomes a tree of meanings, a small network thinks about it by writing trees of its own, and the reply, a tree as well, is put into words.

| Part | What it does | Trained numbers | of which it thinks with |
|---|---|---|---|
| Encoder (`src/naomi/trees.py`) | text to trees, with the other readings a word may have | 9.7 million | 4.6 million |
| Mind (`src/naomi/thinker.py`) | writes thoughts, up to four nodes at a time, until it is ready, and then the reply | 9.3 million | 1.0 million |
| Decoder (`src/naomi/decoder.py`) | trees to text | 0.46 million | 0.46 million |

The rest are tables that turn the 32,577 dimensions of meaning into something that the networks can take in. What words mean is not in the networks: it is stored (USVS, from the WordNet) and can be changed without training.

**How it grows.** With N words in the conversation (stored facts that come to mind included) and T thoughts: what was said is read once, which takes memory in N², and every thought after that looks at N + T things. Measured: 53 words need 0.2 MB for
their links, 1,203 words 81 MB. The encoder reads one sentence at a time, so it grows with the square of the longest sentence only. How much is stored costs disk, not thinking, as long as only what matters is brought to mind.

## Start here (new agent? read in this order)

1. This file: repo map and setup.
2. [`RULES_AND_GOALS.md`](RULES_AND_GOALS.md): the goals, the rules and the marks; it comes before all else. [`NAOMI_MODEL.md`](consciousness_transformer/dev/design/NAOMI_MODEL.md) describes the parts, with the mind as it was before 2026-12-26. [`MODEL_DESIGN_REVIEW.md`](consciousness_transformer/dev/design/MODEL_DESIGN_REVIEW.md): what published work says about the design.
3. The top of [`GOALS.md`](GOALS.md) (what it is for, the dials, the status table). The sections below the table describe code that is mostly gone.
4. The last 200 lines of `consciousness_transformer/RESEARCH_NOTES.md`: what was measured most recently, negatives included.
5. `consciousness_transformer/runs/ARTIFACTS.md`: which trained files are in use.

## Repo map

- **`consciousness_transformer/`**: the project. Its [README](consciousness_transformer/README.md) says what each file does.
- **`quantum_parser/`**: the language files (`lexicons/`, `grammars/`), the tagger that proposes what a word may be, and the grammar
  parser, which is only used to teach the encoder and by the decoder's older scripts. Its own long documents describe an earlier project.
- **`legacy/`**: Go prototypes from before all this. Nothing reads them.

## Tests and training

```bash
pip install -e '.[dev]'
pytest -q                         # about 5 min
```

`python scripts/build_usvs.py` makes the meanings anew; they are in the repository, so it is only needed after changing how they are made.

Training runs go to a GPU, never to the CPU: `colab/thinker_run.sh` for the mind.
