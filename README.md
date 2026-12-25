# NAOMI

NAOMI separates knowing from thinking: knowledge is stored, reasoning is trained. How it works, in two pages:
[`NAOMI_MODEL.md`](consciousness_transformer/dev/design/NAOMI_MODEL.md).

## Start here (new agent? read in this order)

1. This file: repo map and setup.
2. [`NAOMI_MODEL.md`](consciousness_transformer/dev/design/NAOMI_MODEL.md): what the three parts are and the rules for the code.
3. The top of [`GOALS.md`](GOALS.md) (what it is for, the dials, the status table). The sections below the table describe code that is mostly gone.
4. The last 200 lines of `consciousness_transformer/RESEARCH_NOTES.md`: what was measured most recently, negatives included.
5. `consciousness_transformer/runs/ARTIFACTS.md`: which trained files are in use.

## Repo map

- **`consciousness_transformer/`**: the project. Its [README](consciousness_transformer/README.md) says what each file does.
- **`quantum_parser/`**: the language files (`lexicons/`, `grammars/`), the tagger that proposes what a word may be, and the grammar
  parser, which is only used to teach the encoder and by the decoder's older scripts. Its own long documents describe an earlier project.
- **`legacy/`**: Go prototypes from before all this. Nothing reads them.

## Setup and tests

```bash
cd consciousness_transformer
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[dev]'
python -c "import nltk; [nltk.download(x) for x in ('wordnet', 'omw-1.4', 'omw-2.0')]"
python scripts/build_usvs.py      # needed: the vectors are not in the repository
pytest -q                         # about 2 min
```

Two tests of the USVS version fail until `build_usvs.py` has been run: the `usvs_meta.json` in the repository is from an older build.

Try it (a trained mind and encoder are in `runs/`):

```bash
PYTHONPATH=src python -m naomi.ask runs/round8_2026-12-23/once.pt "Anna gave the lamp to Peter. Peter went home." "Who has the lamp?"
```

Training runs go to a GPU: `colab/encoder_runs.sh`, `colab/mind_runs.sh`.
