"""What does the mind lean on? The same questions with something taken away that a mind which understands would need.

  python scripts/check_cheats.py runs/X/best.pt [--n 200]

  whole             as it is
  no story          only the question is left
  other story       the story of another puzzle
  words mean nothing    every word with a meaning of its own gets that of another, the same one everywhere; function words keep theirs
  function words mean nothing   the other way round
  no same-word link     nothing says that two words are the same word
And two answers that need no mind: the commonest answer to this form of question, and the word in the statement most like the question.
"""
from __future__ import annotations

import argparse
import copy
import random
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

import puzzles as P  # noqa: E402
from naomi.memory import words as ties  # noqa: E402
from naomi.mind import Batch, Grapher, Mind, answers_of  # noqa: E402
from naomi.reader import _sense_space  # noqa: E402
from naomi.tree import walk  # noqa: E402
from train_mind import USUAL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"), ap.add_argument("--n", type=int, default=200), ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    u = _sense_space()
    m, meta = Mind.load(a.model, u)
    m.eval()
    rng, W, R = random.Random(a.seed), P.Words("test"), P.ReadPuzzles("en")
    G = Grapher(u, answers_of("en"))
    items = []
    while len(items) < a.n:
        p = P.make(rng, W, **USUAL)
        items.append((p, [R(s) for s in p.story], R(p.question)))
    form = (lambda p: (p.kind, p.question.frame))
    T = P.Words("train")
    seen, common = defaultdict(Counter), Counter()
    for _ in range(6000):
        p = P.make(rng, T, **USUAL)
        seen[form(p)][p.how] += 1
        common[p.how] += 1

    def swapped(t, own, table):
        t = copy.deepcopy(t)
        for n, _d, _p in walk(t.root):
            def new(ss):
                return [table[s] if s in table and s.startswith("fn.") == own else s for s in ss]
            n.senses = new(n.senses)
            n.also = [(x[0], x[1], new(x[2]), *x[3:]) for x in n.also]
        return t

    def table(own):
        every = sorted({s for _p, st, q in items for t in (*st, q) for n, _d, _x in walk(t.root) for ss in (n.senses, *(x[2] for x in n.also)) for s in ss if s.startswith("fn.") == own})
        other = every[:]
        random.Random(1).shuffle(other)
        return dict(zip(every, other))
    word_table, fn_table = table(False), table(True)
    versions = {
        "whole": lambda p, s, q, k: (s, q),
        "no story": lambda p, s, q, k: ([], q),
        "other story": lambda p, s, q, k: (items[(k + 1) % len(items)][1], q),
        "words mean nothing": lambda p, s, q, k: ([swapped(t, False, word_table) for t in s], swapped(q, False, word_table)),
        "function words mean nothing": lambda p, s, q, k: ([swapped(t, True, fn_table) for t in s], swapped(q, True, fn_table)),
        "no same-word link": lambda p, s, q, k: (s, q),
    }
    args = meta["args"]
    asks = [bool(p.what) for p, _s, _q in items]
    for name, make in versions.items():
        ok, said = [], Counter()
        for lo in range(0, len(items), 16):
            gs = []
            for k in range(lo, min(lo + 16, len(items))):
                g = G(*make(*items[k], k))
                if name == "no same-word link":
                    g.ident = np.where(g.ident >= 0, np.arange(len(g.ident)), g.ident)
                gs.append(g)
            how, _q, what, _t = m.answers(m(Batch(gs, G.points), args["steps"], 4), believed=True)
            for i, g in enumerate(gs):
                p = items[lo + i][0]
                said[P.SHOWN[int(how[i])]] += 1
                ok.append(int(how[i]) == p.how and (not p.what or g.words[int(what[i].argmax())].lower() in {w.lower() for w in p.what}))
        print(f"{name:28s} right {np.mean(ok):.3f} | yes/no questions {np.mean([x for x, w in zip(ok, asks) if not w]):.3f} | asks for a word {np.mean([x for x, w in zip(ok, asks) if w]):.3f} | says {dict(said)}", flush=True)
    guess = [int(seen[form(p)].most_common(1)[0][0] if seen[form(p)] else common.most_common(1)[0][0]) for p, _s, _q in items]
    like, idf = [], Counter(w for _p, st, _q in items for t in st for w in ties(t))
    for p, st, q in items:
        best = max(st, key=lambda t: sum(1 / (1 + idf[w]) for w in ties(t) & ties(q)), default=None)
        left = [w for w in ties(best) - ties(q)] if best is not None else []
        like.append(bool(p.what) and any(w.lower() in {x.lower() for x in p.what} for w in left) / max(1, len(left)))
    print(f"without a mind: commonest answer to this form of question {np.mean([g == p.how and not p.what for g, (p, _s, _q) in zip(guess, items)][:]) / max(1e-9, 1 - np.mean(asks)):.3f} of yes/no questions;"
          f" a word of the likest statement {np.sum(like) / max(1, sum(asks)):.3f} of those that ask for a word | what is so: {dict(Counter(P.SHOWN[p.how] for p, _s, _q in items))}")


if __name__ == "__main__":
    main()
