"""How the mind does on questions about real stories, with what it could get without understanding beside it.

  python scripts/check_stories.py MODEL.pt DATA.pkl [--steps 8] [--n 300]       DATA: from train_mind.py --data --stories
"""
from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

from naomi.mind import REL_ID, Batch, Mind, worth_of  # noqa: E402
from naomi.reader import _sense_space  # noqa: E402
from puzzles import MAYBE, UNKNOWN, YES  # noqa: E402
from stories import TAKES_PART, guesses, usual_guess  # noqa: E402


@torch.no_grad()
def look(m, gs, points, steps, write, worth=None, honest=False, dials=None):
    """Per question: (answers, how likely it holds its word to be right, the word it points at)."""
    out = []
    for lo in range(0, len(gs), 12):
        b = Batch(gs[lo:lo + 12], points, next(m.parameters()).device, None if dials is None else torch.tensor([dials]))
        o = m(b, steps, 4, write)
        how, _p, what, _stop = m.answers(o, worth)
        claim = (o.how[..., YES].exp() * o.stop).sum(0)             # not of what it says: to be sure that one does not know is not to be sure
        out += [(int(h), float(q) * (1 if honest else float(w.max())), int(w.argmax())) for h, q, w in zip(how, claim, what)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("data")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--worth", default="", help="normal or careful: what a mistake costs (data/worth.json)")
    ap.add_argument("--dials", type=float, nargs=2, default=None, help="how careful, how much time (0 to 1), for a mind that was trained with them")
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    u = _sense_space()
    test, _easy, _pool, _tales, points = pickle.load(open(a.data, "rb"))
    points.usvs = u
    m, meta = Mind.load(a.model, u)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m.to(dev).eval()
    r, part = meta["args"], {REL_ID[x] for x in TAKES_PART}
    steps = 1 if r["one_step"] else a.steps or r["steps"]
    for kind in ("people", "hidden", "whole"):
        if kind not in test:
            continue
        gs = [g for _p, g in test[kind]][:a.n]
        got = look(m, gs, points, steps, not r["no_writes"], worth_of(a.worth).to(dev) if a.worth else None, r.get("honest", False), a.dials)
        hit = [bool(g.what is not None and g.what[x[2]]) for g, x in zip(gs, got)]
        for name, h in (("claims it", YES), ("guesses ('maybe')", MAYBE), ("says it is not known", UNKNOWN)):
            at = [i for i, x in enumerate(got) if x[0] == h]
            print(f"{kind}: {name} {len(at) / len(gs):.2f} of the time" + (f", right {np.mean([hit[i] for i in at] or [0]):.2f}" if h != UNKNOWN else f"; its word would have been right {np.mean([hit[i] for i in at] or [0]):.2f}"))
        got = [(x[0] in (YES, MAYBE), *x[1:]) for x in got]
        known = [(g, x) for g, x in zip(gs, got) if g.what is not None]
        none = [x for g, x in zip(gs, got) if g.what is None]
        said = [(g, x) for g, x in known if x[0]]
        any_ = [g.what[[i for i, (s, q, e) in enumerate(zip(g.stmt, g.asked, g.rel)) if s >= 0 and not q and e in part]].mean() for g, _x in known]
        print(f"{kind}: {len(known)} with an answer in the story: answers {len(said) / len(known):.3f}, and is then right {np.mean([g.what[x[2]] for g, x in said] or [0]):.3f}; "
              f"its best word right {np.mean([g.what[x[2]] for g, x in known]):.3f} | any participant {np.nanmean(any_):.3f}, the commonest {np.mean([g.what[usual_guess(g)] for g, _x in known]):.3f}"
              f" | {len(none)} without: says it is not known {np.mean([not x[0] for x in none] or [0]):.3f}")
        easy = [(g, guesses(g)) for g, _x in known]
        print("    without understanding: " + ", ".join(f"{k} {np.mean([g.what[y[k]] for g, y in easy]):.3f}" for k in (easy[0][1] if easy else ())))
        top = sorted(known, key=lambda x: -x[1][1])[:max(1, len(known) // 5)]
        print(f"    the fifth it is surest of: right {np.mean([g.what[x[2]] for g, x in top]):.3f}")


if __name__ == "__main__":
    main()
