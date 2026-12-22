"""An installed spaCy must not change how text is tagged unless it is asked for."""
import os
import subprocess
import sys
from pathlib import Path

PARSER = Path(__file__).resolve().parents[2] / "quantum_parser"
CODE = "import sys; sys.path[:0] = {paths!r}; import src.parser.pos_tagger as p; print(p.tag_sentence.__name__)"


def tagger_in_use(tmp_path, **env):
    (tmp_path / "spacy.py").write_text("def load(name): raise RuntimeError('must not be used')\n")
    run = subprocess.run([sys.executable, "-c", CODE.format(paths=[str(tmp_path), str(PARSER)])], capture_output=True, text=True, check=True,
                         env={**{k: v for k, v in os.environ.items() if k != "QUANTUM_PARSER_USE_SPACY"}, **env})
    return run.stdout.strip()


def test_an_installed_spacy_is_ignored(tmp_path):
    assert tagger_in_use(tmp_path) == "tag_sentence"


def test_spacy_is_used_on_request(tmp_path):
    assert tagger_in_use(tmp_path, QUANTUM_PARSER_USE_SPACY="1") == "tag_sentence_spacy"
