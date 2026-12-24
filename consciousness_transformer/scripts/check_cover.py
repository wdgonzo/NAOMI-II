"""Is the marked way to read a sentence among what the encoder offers, and how much does it offer? Not which comes first: choosing is the
loop's work.

  python scripts/check_cover.py FILE.conllu [ENCODER.pt] [--lang en]"""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi import treebank as TB  # noqa: E402
from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space  # noqa: E402
from naomi.trees import TAGS, TreeEncoder  # noqa: E402
from train_trees import one  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file"), ap.add_argument("encoder", nargs="?", default=DEFAULT_ENCODER_CKPT), ap.add_argument("--lang", default="en")
    a = ap.parse_args()
    enc, rows = TreeEncoder.load(a.encoder, _sense_space()), []
    for s in TB.read_conllu(a.file):
        got = one((a.lang, s))
        if got is not None and got[2]:
            tags, heads = enc.shares(got[1], a.lang)
            d = np.array(sorted(got[2]))
            rows.append((heads[d], np.array([got[2][i][0] for i in d]), tags, got[3]))
    n = np.array([len(h) for _p, h, _t, _g in rows])
    for limit in (.05, .02, .01, .003):
        hit = [p[np.arange(len(h)), h] >= limit for p, h, _t, _g in rows]
        line = f"from {limit}: marked links {np.concatenate(hit).mean():.3f}, places a word {sum((p >= limit).sum() for p, *_ in rows) / n.sum():.2f}; whole sentence"
        for lo, hi in ((1, 999), (1, 8), (9, 15), (16, 25), (26, 999)):
            line += f"  {'all' if hi - lo > 990 else f'{lo}-{hi}' if hi < 999 else '26+'} {np.mean([h.all() for h, k in zip(hit, n) if lo <= k <= hi]):.2f}"
        kinds = [(t[i, g] >= limit, (t[i] >= limit).sum()) for _p, _h, t, gold in rows for i, g in gold.items() if t[i, g] > 0]
        print(line + f"; marked part of speech {np.mean([x for x, _y in kinds]):.3f}, parts a word {np.mean([y for _x, y in kinds]):.2f}", flush=True)


if __name__ == "__main__":
    main()
