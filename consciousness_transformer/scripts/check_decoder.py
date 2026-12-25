"""What the decoder says, measured.

  python scripts/check_decoder.py words LANG FILE.conllu [--n 200]        is the right spelling among what a node can be called, and is it the first?
  python scripts/check_decoder.py round LANG FILE.conllu [--n 100]        text -> tree -> text -> tree: how much of the first tree is in the second?
  python scripts/check_decoder.py other FROM TO "sentence" ...            a sentence read in one language and said in the other
Each takes --model runs/decoder_X/best.pt; without one the network is untrained and says what the counts say. Only numbers are printed for treebank text."""
from __future__ import annotations

import argparse
import copy
import random
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

from naomi import treebank as TB  # noqa: E402
from naomi.decoder import Batch, Decoder  # noqa: E402
from naomi.reader import Reader, make_node  # noqa: E402
from naomi.tree import walk  # noqa: E402
from naomi.trees import TAG_ID  # noqa: E402
from naomi.types import REL_ROOT, Tree  # noqa: E402


def sentences(path, n, most=60):
    sents = [s for s in TB.read_conllu(path) if 2 <= len(s.toks) <= most]
    random.Random(0).shuffle(sents)
    return sents[:n]


def words(dec, lang, path, n):
    """Each word alone, without the sentence around it: what the files know, not what the network makes of the tree."""
    table, got = TB.load_table(), {}
    for s in sentences(path, n):
        for t in s.toks:
            tag = TB.tag_of(t, table)
            if tag not in TAG_ID or tag in ("PUNCT", "PROPN", "NUM", "SYM", "X"):
                continue
            node, w = make_node(REL_ROOT, t.form, 0, tag, None, [], lang, strict_pos=True), t.form.lower()
            for given, of in (("base form", lang), ("point", "")):
                (s1, _nodes) = dec.spoken(Tree(w, node), lang, of)
                f, b = s1.forms[0], Batch([s1])
                sc = (b.prior - dec.net.by_form[1].item() * b.off_by).numpy()[:len(f.words)] if len(f.words) > 1 else np.zeros(1)
                order = [f.words[i] for i in np.argsort(-sc, kind="stable")]
                kind = "open" if tag in ("NOUN", "VERB", "ADJ", "ADV", "INTJ") else "closed"
                got.setdefault((given, kind), []).append((w in order, w == order[0], len(order), w in order[:5]))
    for (given, kind), v in sorted(got.items()):
        v = np.array(v, dtype=float)
        print(f"{lang} {kind} words, {given} given: n {len(v)}  among the options {v[:, 0].mean():.3f}  first {v[:, 1].mean():.3f}  in the first five {v[:, 3].mean():.3f}  options a word {v[:, 2].mean():.1f}")


def parts(tree):
    """(what is said, how it hangs together), by base forms; what nobody said counts too."""
    ns = [(n.lemma, None if p is None else p.lemma, n.rel) for n, _d, p in walk(tree.root)]
    return Counter(n[0] for n in ns), Counter(ns)


def kept(a, b):
    return [sum((x & y).values()) / max(sum(x.values()), 1) for x, y in zip(parts(a), parts(b))]


def without_places(tree, rng):
    """The tree with nothing left of the order in which its words stood: neither their numbers nor the order in which they are listed."""
    t = copy.deepcopy(tree)
    ns = [n for n, _d, _p in walk(t.root)]
    new = dict(zip(range(len(ns)), rng.sample(range(len(ns)), len(ns))))
    at = {n.token_index: new[k] for k, n in enumerate(ns)}
    for n in ns:
        rng.shuffle(n.children)
        n.token_index, n.implied = at[n.token_index], None if n.implied is None else at.get(n.implied, -1)
    return t


def round_trip(say, lang, path, n):
    """``say``: tree -> text; it is not shown in which order the words stood. The same words in their own order, small and without points, are read again as well: what is lost there is not the decoder's."""
    rd, out, rng = Reader(lang=lang), [], random.Random(0)
    for s in sentences(path, n, 25):
        t = rd.read(s.text).tree
        if t is None:
            continue
        plain = " ".join(x.token for x in sorted((x for x, _d, _p in walk(t.root) if x.token_index is not None and x.implied is None), key=lambda x: x.token_index))
        text = say(without_places(t, rng))
        again, own = rd.read(text).tree, rd.read(plain).tree
        if own is None:
            continue
        out.append([*(kept(t, again) if again else (0, 0)), *kept(t, own), text == plain, again is not None and parts(again)[1] == parts(t)[1], parts(own)[1] == parts(t)[1]])
    v = np.array(out, dtype=float).mean(0)
    print(f"{lang}: {len(out)} sentences. Said by the decoder: nodes kept {v[0]:.3f}, links kept {v[1]:.3f}, whole tree {v[5]:.3f}, word for word the same {v[4]:.3f}. "
          f"The text itself, without points, helpers folded in: {v[2]:.3f}, {v[3]:.3f}, {v[6]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("words", "round", "other"))
    ap.add_argument("lang")
    ap.add_argument("rest", nargs="+")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--model", default="")
    a = ap.parse_args()
    dec = Decoder.load(a.model) if a.model else Decoder()
    if a.what == "words":
        words(dec, a.lang, a.rest[0], a.n)
    elif a.what == "round":
        round_trip(lambda t: dec.say(t, a.lang)[0].text, a.lang, a.rest[0], a.n)
    else:
        rd = Reader(lang=a.lang)
        for s in a.rest[1:]:
            t = rd.read(s).tree
            print(s, *(f"   {x.weight:.2f} {x.text}" for x in dec.say(t, a.rest[0], of=a.lang, k=a.k)), sep="\n")


if __name__ == "__main__":
    main()
