"""Does the form net read by the grammar table it is given? Then a language read with another's table should lose the more, the more the
two tables differ.

  python scripts/check_grammars.py FORM.pt SET.dev [--languages es x-german]          SET.dev: train_trees.py --cache"""
import argparse, pickle, sys, warnings
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi.reader import _sense_space  # noqa: E402
from naomi.trees import COUNTED, TreeEncoder, counted_name, counted_tables, grammar_table  # noqa: E402
from train_trees import Item, batches, forward  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("form"), ap.add_argument("set"), ap.add_argument("--languages", nargs="*", default=["es", "x-turkish", "x-welsh"])
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    enc, rows = TreeEncoder.load(a.form, _sense_space()), pickle.load(open(a.set, "rb"))
    tables = {x: grammar_table(x) for x in (COUNTED + n for n in counted_tables())}
    for lang in a.languages:
        got = []
        its = [Item(r, enc.points, enc.sub_id, True) for r in [r for r in rows if r[0] == lang][:a.n]]
        lang = counted_name(lang)
        used = np.zeros_like(tables[lang])              # how often this language uses each link of its table
        for it in its:
            tag = it.x.tag[it.gold]
            for d, h, r in zip(it.dep, it.head, it.rel):
                if h:
                    used[tag[h - 1], tag[d], int(d > h - 1), r] += 1
        for name, g in tables.items():
            right = n = 0
            for it in its:
                it.lang = g
            with torch.no_grad():
                for ids in batches(its, 1500):
                    arc = forward(enc.net, enc.points, len(enc.sub_id), [its[i] for i in ids], None, predicted=False)[2].numpy()
                    for k, i in enumerate(ids):
                        right, n = right + int((arc[k][its[i].dep].argmax(-1) == its[i].head).sum()), n + len(its[i].dep)
            got.append((float((used * (g > 0)).sum() / used.sum()), right / n, name))
        own = next(r for _s, r, m in got if m == lang)
        s, d = np.array([x for x, _r, m in got if m != lang]), np.array([own - r for _x, r, m in got if m != lang])
        print(f"{lang}: own table {own:.3f}; loss against how much of the language the other table lacks: correlation {np.corrcoef(1 - s, d)[0, 1]:.2f}")
        for x, r, m in sorted(got, key=lambda q: -q[1]):
            print(f"    {m:14s} allows {x:.2f} of its links   heads right {r:.3f}   lost {own - r:+.3f}")


if __name__ == "__main__":
    main()
