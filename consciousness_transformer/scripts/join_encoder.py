"""Put the net that knows the words and the net that sees the form only into one encoder file.

  python scripts/join_encoder.py WORDS.pt FORM.pt OUT.pt
  python scripts/join_encoder.py --apart BOTH.pt WORDS.pt FORM.pt"""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]
from naomi.reader import _sense_space  # noqa: E402
from naomi.trees import TreeEncoder  # noqa: E402

if __name__ == "__main__":
    u = _sense_space()
    if sys.argv[1] == "--apart":
        words = TreeEncoder.load(sys.argv[2], u)
        words.form.save(sys.argv[4])
        words.form = None
        words.save(sys.argv[3])
        sys.exit()
    words, form = (TreeEncoder.load(p, u) for p in sys.argv[1:3])
    assert form.net.plain and not words.net.plain
    words.form = form
    words.save(sys.argv[3])
