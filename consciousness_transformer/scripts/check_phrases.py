"""Phrases that are no sentences, cut from marked text that no encoder was trained on: are they read as phrases?

  python scripts/check_phrases.py FILE.conllu [ENCODER.pt]"""
import random, sys, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi import treebank as TB  # noqa: E402
from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space  # noqa: E402
from naomi.tree import walk  # noqa: E402
from naomi.trees import TreeEncoder  # noqa: E402
from train_trees import one  # noqa: E402


def main():
    enc, rng, sents = TreeEncoder.load(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_ENCODER_CKPT, _sense_space()), random.Random(5), TB.read_conllu(sys.argv[1])
    n = clean = links = right = offered = 0
    for x in (TB.phrase(rng.choice(sents), rng) for _ in range(3000)):
        got = x and one(("en", x))
        if not got or not got[2] or n == 400:
            continue
        n += 1
        t = enc.readings(x.text, "en", words=got[1])[0].tree
        clean += not any(m.implied is not None and m.pos in ("VERB", "PRON") for m, _d, _p in walk(t.root))
        may = {}
        for i, h, _r, _p in t.open:
            may.setdefault(i, []).append(h + 1)
        for i, (h, _r) in got[2].items():
            links, right, offered = links + 1, right + (may.get(i, [-1])[0] == h), offered + (h in may.get(i, ()))
    print(f"{n} phrases: nothing unsaid added (no order, no implied somebody) in {clean / n:.3f}; right place first {right / links:.3f}, offered {offered / links:.3f}")


if __name__ == "__main__":
    main()
