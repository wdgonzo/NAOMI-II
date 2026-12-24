"""Put the net that knows the words and the net that sees the form only into one encoder file.

  python scripts/join_encoder.py WORDS.pt FORM.pt OUT.pt"""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]
from naomi.reader import _sense_space  # noqa: E402
from naomi.trees import TreeEncoder  # noqa: E402

if __name__ == "__main__":
    u = _sense_space()
    words, form = (TreeEncoder.load(p, u) for p in sys.argv[1:3])
    assert form.net.plain and not words.net.plain
    words.form = form
    words.save(sys.argv[3])
