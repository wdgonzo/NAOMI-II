"""Does the net that sees the form only follow a grammar table put together from two languages, which it was never given? Sentences of people who mix two
languages, every word marked with its own: read with the one table, with the other, each word's own ("mixed"), and each word the wrong one ("swapped").
Parts of speech are given, so nothing but the tables differs.

  python scripts/check_mixed.py FILE.conllu FIRST=CODE SECOND=CODE [--n 300] [--encoder E]        FIRST: name of a counted grammar; CODE: as in "Lang=CODE\""""
from __future__ import annotations
import argparse, random, re, sys, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi import treebank as TB  # noqa: E402
from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space  # noqa: E402
from naomi.trees import COUNTED, OFFERED, TreeEncoder  # noqa: E402
from train_trees import one  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file"), ap.add_argument("languages", nargs=2), ap.add_argument("--n", type=int, default=300), ap.add_argument("--encoder", default=DEFAULT_ENCODER_CKPT)
    a = ap.parse_args()
    names, codes = zip(*(x.split("=") for x in a.languages))
    names, form = tuple(COUNTED + n for n in names), TreeEncoder.load(ROOT / a.encoder, _sense_space()).form
    marked = {}
    for block in Path(a.file).read_text(encoding="utf-8").split("\n\n"):        # the reader of treebanks leaves out what is not of the tree
        marked[re.search(r"sent_id = (.*)", block + "\nsent_id = ")[1].strip()] = {int(m[1]): m[2] for m in re.finditer(r"^(\d+)\t.*[|\t]Lang=(\w+)(?![\w&-])", block, re.M)}
    ss = [s for s in TB.read_conllu(a.file) if 2 <= len(s.toks) <= 60]
    random.Random(0).shuffle(ss)
    ways = {names[0]: lambda k: 0, names[1]: lambda k: 1, "mixed": lambda k: k, "swapped": lambda k: 1 - k}
    right, asked, whole, n, across = {w: [] for w in ways}, 0, {w: [] for w in ways}, 0, []
    for s in ss:
        r = one((names[:1][0], s))
        of = [marked[s.sent_id].get(t.id) for t in s.toks]
        if r is None or not r[2] or len({c for c in of if c in codes}) < 2:
            continue
        now, mine = codes.index(next(c for c in of if c in codes)), []
        for c in of:                            # a sign, a name or another language: as the word before
            now = codes.index(c) if c in codes else now
            mine.append(now)
        _l, words, links, *_ = r
        across += [h > 0 and mine[h - 1] != mine[i] for i, (h, _k) in links.items()]
        for w, f in ways.items():
            for k, x in zip(mine, words):
                for o in x.options:
                    o.of = f(k)
            share = form.shares(words, names)[1]
            right[w] += [int(share[i].sum(-1).argmax()) == h for i, (h, _k) in links.items()]
            whole[w].append(min(share[i, h, k if h else slice(None)].max() for i, (h, k) in links.items()) >= OFFERED)
        n += 1
        if n == a.n:
            break
    print(f"{Path(a.file).name}: {n} sentences, {len(across)} links, {np.mean(across):.3f} of them between two languages")
    for w in ways:
        r, x = np.array(right[w]), np.array(across)
        print(f"   {w:12s} heads {r.mean():.3f}, between languages {r[x].mean():.3f}, within one {r[~x].mean():.3f};   nothing missing {np.mean(whole[w]):.3f}")


if __name__ == "__main__":
    main()
