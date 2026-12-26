# NAOMI

NAOMI is a small system that holds short conversations. It answers from what it was told and what it has stored, says when it does not know, and can show what a reply rests on.

## Talk to it

You need Python 3.10 or newer, about 2 GB of disk, and no graphics card.

```bash
git clone --depth 1 -b Claude_Redemption https://github.com/wdgonzo/NAOMI-II.git
cd NAOMI-II/consciousness_transformer
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
python -c "import nltk; [nltk.download(x) for x in ('wordnet', 'omw-1.4', 'omw-2.0')]"
python scripts/chat.py
```

It takes some seconds to load. Then tell it things, one line at a time. **An empty line gives it the turn.** `new` starts another conversation, `bye` ends.

```
you    > Peter ate the cake.
you    > Did Mary eat the cake?
you    >
NAOMI  > i do not know. you only said that peter ate the cake
```

`python scripts/chat.py --why` also shows how many thoughts it took and which of your words the reply rests on.

**What to expect.** This is research, not a product. Short plain English sentences work best.

Tried on 38 new examples on 2026-12-26, right in substance (the wording is often off):

| Kind | Right | For instance |
|---|---|---|
| who has what | 5 of 6 | "Ben gave the key to Rita. Who has the key now?" -> rita has the key |
| rules | 6 of 6 | "All pilots are tired. Ben is a pilot. Is Ben tired?" -> yes he is tired |
| where | 5 of 6 | "Ben went to the school. Then he went to the park. Where is Ben?" -> he is in the park |
| not known | 5 of 6 | "Sam has a dog. Does Sam have a cat?" -> i do not know. you only said that he has a dog |
| kinds, of what was told | 4 of 6 | "Max sold a truck. Did Max sell a vehicle?" -> yes he sold a truck |
| kinds, from what it has stored | 4 of 8 | "Is a rose a flower?" -> no a flower is a flower |

It does badly so far at open questions ("Why is the sky blue?"), at long or unusual sentences, and when the subject changes within a conversation (type `new`).

On a fixed test of 100 pairs of short conversations, where both of a pair have to be right, it gets 42 (2026-12-26).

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
