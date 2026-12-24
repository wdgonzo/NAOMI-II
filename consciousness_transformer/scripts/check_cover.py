"""Is the right way to read a sentence among what the encoder offers? Not whether it comes first: choosing is the loop's work.

  python scripts/check_cover.py FILE.conllu ENCODER.pt [ENCODER2.pt]

Offers compared: its best tree, its six best trees, and for every word each head whose share is above a limit."""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi.reader import _sense_space  # noqa: E402
from naomi.trees import TreeEncoder  # noqa: E402
from train_trees import Item, batches, forward, load  # noqa: E402


def main():
    u = _sense_space()
    rows = load(["en:" + sys.argv[1]], 0, "")
    p, items, trees = [{} for _ in sys.argv[2:]], None, {}
    for e, path in enumerate(sys.argv[2:]):
        enc = TreeEncoder.load(path, u)
        its = [Item(r, enc.points, enc.sub_id) for r in rows]
        with torch.no_grad():
            for ids in batches(its, 1500):
                a = forward(enc.net, enc.points, len(enc.sub_id), [its[i] for i in ids], None, predicted=True)[2].exp().numpy()
                for k, i in enumerate(ids):
                    p[e][i] = a[k, :its[i].x.n, :its[i].x.n + 1]
        if e == 0:
            items = its
            for i, r in enumerate(rows):
                got = enc.readings(" ".join(w.token for w in r[1]), "en", words=r[1], surface=True)
                from naomi.tree import walk
                trees[i] = [{n.token_index: q.token_index + 1 if q is not None else 0 for n, _d, q in walk(g.tree.root)} for g in got]
    ns = np.array([len(it.dep) for it in items])

    def show(name, hit, offered):
        """``hit``: per sentence, for each word whether its marked head is offered; ``offered``: how many heads in all"""
        line = f"{name:24s} links {sum(h.sum() for h in hit) / ns.sum():.3f}  heads a word {sum(offered) / ns.sum():.2f}  whole sentence"
        for lo, hi in ((1, 999), (1, 8), (9, 15), (16, 25), (26, 999)):
            line += f"  {'all' if hi - lo > 990 else f'{lo}-{hi}' if hi < 999 else '26+'} {np.mean([h.all() for h, n in zip(hit, ns) if lo <= n <= hi]):.2f}"
        print(line, flush=True)
    for k in (1, 6):
        show(f"{k} best tree(s)", [np.array([any(t.get(int(d), -1) == h for t in trees[i][:k]) for d, h in zip(it.dep, it.head)]) for i, it in enumerate(items)],
             [sum(len({t.get(int(d), -1) for t in trees[i][:k]}) for d in it.dep) for i, it in enumerate(items)])
    ways = [("", p[0])] + ([("two encoders ", {i: (p[0][i] + p[1][i]) / 2 for i in p[0]})] if len(p) > 1 else [])
    for name, q in ways:
        for limit in (.2, .1, .05, .02, .01, .003):
            show(f"{name}above {limit}", [q[i][it.dep, it.head] >= limit for i, it in enumerate(items)], [(q[i][it.dep] >= limit).sum() for i, it in enumerate(items)])


if __name__ == "__main__":
    main()
