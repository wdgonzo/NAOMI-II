"""Does it use what the dimensions mean? Two of them are exchanged; answers that hang on them must turn round.

  python scripts/check_swaps.py MODEL
Who came first and "before" <-> "after"; did not / maybe did and NOT <-> MAYBE; every / some and ALL <-> SOME. "Did A come before
B?" is no test: exchanged in story and question alike, the answer stays.
"""
import random
import sys

from naomi.mind import Mind
from naomi.reader import _sense_space
from puzzles import MAYBE, NO, make, text_of
from train_mind import Maker, score

TESTS = [("BEFORE", "AFTER", "order", lambda p, said: bool(p.what)),
         ("NOT", "MAYBE", "acts", lambda p, said: p.how in (NO, MAYBE) and any(w in said for w in ("did not", "never", "may have", "Maybe", "probably"))),
         ("ALL", "SOME", "rules", lambda p, said: any(w in said for w in ("Every ", "All ", "Some ")))]


def main(n=80):
    u = _sense_space()
    m, meta = Mind.load(sys.argv[1], u)
    mk, at, w = Maker(u), {u.axes[i]: i for i in m.own.tolist()}, m.point.weight.data
    run = (lambda items: score(m, items, mk.graph.points, meta["args"]["steps"], len(mk.graph.answers))["right"])
    for a, b, world, fits in TESTS:
        rng, items = random.Random(1), []
        while len(items) < n:
            p = make(rng, mk.words["train"], size=(1, 2), worlds=(1, 1), only=world)
            if fits(p, " ".join(text_of(s) for s in p.story)):
                items.append((p, mk.graph_of(p)))
        before, ij, ji = run(items), [at[a], at[b]], [at[b], at[a]]
        w[ij] = w[ji].clone()
        print(f"{a} <-> {b}: right {before}, exchanged {run(items)}", flush=True)
        w[ij] = w[ji].clone()


if __name__ == "__main__":
    main()
