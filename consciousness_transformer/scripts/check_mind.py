"""Does it think? Tests of a trained mind that a memorised habit would fail.

  python scripts/check_mind.py runs/loop_X/best.pt [--size 400]
"""
import argparse
import json

import numpy as np
import torch

from naomi.mind import Batch, Mind
from naomi.reader import _sense_space
from puzzles import MAYBE, SHOWN, UNKNOWN
from train_mind import LONG, USUAL, Maker, right, score


@torch.no_grad()
def said(m, gs, points, steps, n, write=True):
    """What it answers: (how, word) per graph."""
    out = []
    for lo in range(0, len(gs), 32):
        b = Batch(gs[lo:lo + 32], points)
        how, _p, what, _s = m.answers(m(b, steps, n, write))
        out += [(int(h), g.words[int(w)]) for h, w, g in zip(how, what.argmax(-1), gs[lo:lo + 32])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=[], help="scramble only these dimensions")
    a = ap.parse_args()
    u = _sense_space()
    m, meta = Mind.load(a.model, u)
    steps = a.steps or meta["args"]["steps"]
    mk = Maker(u)
    pts, n = mk.graph.points, len(mk.graph.answers)
    test, rows = mk.many(a.size, 101, **USUAL), {}

    def show(name, x):
        rows[name] = x
        print(f"{name:34s}", json.dumps(x), flush=True)
    show("words and stories as in training", score(m, test, pts, steps, n))
    show("words it never met", score(m, mk.many(a.size, 102, "new", **USUAL), pts, steps, n))
    long = mk.many(a.size, 103, **LONG)
    show("longer stories and chains", score(m, long, pts, steps, n))
    show("the same, twice the steps", score(m, long, pts, 2 * steps, n))
    show("no thoughts written", score(m, test, pts, steps, n, write=False)["right"])
    show("one step only", score(m, test, pts, 1, n)["right"])
    es = Maker(u, "es")
    show("Spanish (trained on English)", score(m, es.many(a.size, 104, "new", **USUAL), es.graph.points, steps, n))

    # another story than its own: nothing in it is about the question
    other = [mk.graph_of(p, q.story) for (p, _g), (q, _h) in zip(test, test[1:] + test[:1])]
    s = said(m, other, pts, steps, n)
    show("story exchanged: says maybe/unknown", round(float(np.mean([h in (MAYBE, UNKNOWN) for h, _w in s])), 3))
    s = said(m, [mk.graph_of(p, []) for p, _g in test], pts, steps, n)
    show("story taken away: maybe/unknown", round(float(np.mean([h in (MAYBE, UNKNOWN) for h, _w in s])), 3))

    # one dimension scrambled at a time: what does it carry?
    base = rows["words and stories as in training"]["right"]
    has = {u.axes[i]: i for i in m.own.tolist()}
    hurt, w = {}, m.point.weight.data
    gen = torch.Generator().manual_seed(0)
    for name, i in has.items():
        if a.only and name not in a.only:
            continue
        keep = w[i].clone()
        w[i] = keep[torch.randperm(len(keep), generator=gen)]
        x = score(m, test, pts, steps, n)
        w[i] = keep
        hurt[name] = {"right": round(x["right"] - base, 3), **{k: round(x[k] - rows["words and stories as in training"].get(k, 0), 2) for k in ("yes", "no", "maybe", "order", "rules") if k in x}}
    for k, v in sorted(hurt.items(), key=lambda t: t[1]["right"])[:8]:
        show("scrambled " + k, v)


if __name__ == "__main__":
    main()
