"""Does a mind work by the mathematics it is told? scripts/sums.py, with what the answer rests on taken away or changed.

  python scripts/check_sums.py --reach                       does memory bring the right one of 200 stored digit facts? (no mind)
  python scripts/check_sums.py MODEL.pt [--size 200]"""
from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
import sums as S  # noqa: E402
from puzzles import Puzzle  # noqa: E402


def reach():
    from naomi.memory import Memory
    read, m = S.ReadPuzzles(), Memory()
    told = [S.fact(s, a, b) for s in "+*" for a in range(10) for b in range(10)]
    for f in told:
        m.add(read(f), source=S.text_of(f))
    at = []
    for f in told:
        q = S.eq(f[2], S.ASK)
        got = [s.source for s in m.reach(read(q))]
        at.append((S.text_of(f) in got, len(got)))
    print(f"{len(told)} digit facts in memory; the one asked for is brought in {np.mean([x for x, _n in at]):.3f} of the questions, among {np.mean([n for _x, n in at]):.0f} statements")


def changed(p: Puzzle):
    """The same puzzle with another number in every fact of its question: the answer is what memory says now."""
    q = p.question[2]
    story = [S.eq(q, S.num(int(s[3][1]) + 1)) if s[2] == q else s for s in p.story]
    return Puzzle(story, p.question, p.how, (str(int(p.what[0]) + 1),), p.kind, p.steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?"), ap.add_argument("--size", type=int, default=200), ap.add_argument("--reach", action="store_true")
    a = ap.parse_args()
    if a.reach:
        reach()
    if not a.model:
        return
    import train_mind as T
    from naomi.mind import Mind
    from naomi.reader import _sense_space
    u = _sense_space()
    m, meta = Mind.load(a.model, u)
    T.use("sums")
    mk, steps = T.Maker(u), meta["args"]["steps"]

    def show(name, ps, n=0):
        items = [(p, mk.graph_of(p)) for p in ps]
        print(f"{name:44s}", json.dumps(T.score(m, items, mk.graph.points, n or steps, len(mk.graph.answers))), flush=True)
    r, words = random.Random(7), S.Words("new")

    def some(kind, size=(1, 3), ok=lambda p: True):
        out = []
        while len(out) < a.size:
            p = S.make(r, words, size=size, worlds=(1, 1), only=kind)
            if ok(p):
                out.append(p)
        return out
    for k in S.WORLDS:
        show(k, some(k))
    rules = [p for k in ("swap", "chain", "same") for p in some(k, ok=lambda p: p.how == S.YES and p.steps > 1)[:a.size // 3]]
    show("needs its rule", rules)
    gone = [Puzzle([s for s in p.story if s[0] != "if" and s[2][0] + s[2][-1][0] != "opvar"], p.question, 0, (), p.kind, p.steps) for p in rules]
    for p in gone:
        p.how = S.answers_of(p.question, p.story)
    show("the same, rules taken from memory", gone)
    facts = some("facts", ok=lambda p: p.what)
    show("a stored fact", facts), show("the same, another number in it", [changed(p) for p in facts])
    for n in (2, 4, 6, 8):
        for k in ("chain", "value", "columns"):
            show(f"{k}, {n} steps", [p for p in some(k, (n, n), lambda p: p.steps >= n - 1)], max(steps, 3 * n))


if __name__ == "__main__":
    main()
