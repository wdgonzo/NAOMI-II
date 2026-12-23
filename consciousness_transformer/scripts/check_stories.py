"""How the loop does on questions about real stories, with what it could get without understanding beside it.

  python scripts/check_stories.py MODEL.pt DATA.pkl [--steps 8] [--n 300]       DATA: from train_loop.py --data --stories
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

from naomi.loop import REL_ID, Batch, Loop  # noqa: E402
from naomi.reader import _sense_space  # noqa: E402
from puzzles import YES  # noqa: E402
from stories import TAKES_PART, usual_guess  # noqa: E402


@torch.no_grad()
def look(m, gs, points, steps, write):
    """Per question: (says it knows, how sure, the word it points at)."""
    out = []
    for lo in range(0, len(gs), 12):
        b = Batch(gs[lo:lo + 12], points)
        how, p, what, _stop = m.answers(m(b, steps, 4, write))
        out += [(int(h) == YES, float(q) * float(w.exp().max() if w.max() <= 0 else w.max()), int(w.argmax())) for h, q, w in zip(how, p, what)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("data")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    u = _sense_space()
    test, _easy, _pool, _tales, points = pickle.load(open(a.data, "rb"))
    points.usvs = u
    m, meta = Loop.load(a.model, u)
    m.eval()
    r, part = meta["args"], {REL_ID[x] for x in TAKES_PART}
    steps = 1 if r["one_step"] else a.steps or r["steps"]
    for kind in ("people", "hidden"):
        gs = [g for _p, g in test[kind]][:a.n]
        got = look(m, gs, points, steps, not r["no_writes"])
        known = [(g, x) for g, x in zip(gs, got) if g.what is not None]
        none = [x for g, x in zip(gs, got) if g.what is None]
        said = [(g, x) for g, x in known if x[0]]
        any_ = [g.what[[i for i, (s, q, e) in enumerate(zip(g.stmt, g.asked, g.rel)) if s >= 0 and not q and e in part]].mean() for g, _x in known]
        print(f"{kind}: {len(known)} with an answer in the story: says it knows {len(said) / len(known):.3f}, and is then right {np.mean([g.what[x[2]] for g, x in said] or [0]):.3f}; "
              f"its best word right {np.mean([g.what[x[2]] for g, x in known]):.3f} | any participant {np.nanmean(any_):.3f}, the commonest {np.mean([g.what[usual_guess(g)] for g, _x in known]):.3f}"
              f" | {len(none)} without: says it is not known {np.mean([not x[0] for x in none] or [0]):.3f}")
        top = sorted(known, key=lambda x: -x[1][1])[:max(1, len(known) // 5)]
        print(f"    the fifth it is surest of: right {np.mean([g.what[x[2]] for g, x in top]):.3f}")


if __name__ == "__main__":
    main()
