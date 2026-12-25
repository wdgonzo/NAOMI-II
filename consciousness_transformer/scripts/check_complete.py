"""The gate before the mind is trained: in how many sentences is NOTHING of the reading people marked missing from what is handed on? One word whose
place, relation or part of speech is not among the options, and the sentence counts as missed. What comes first is not asked.

  python scripts/check_complete.py LANG:FILE.conllu ... [--n 500] [--encoder E] [--show 20] [--types] [--handed] [--long]

--types: only the word lists, fast. --handed: also what is in the finished tree, after helper verbs were folded in and passives turned round.
--long: sentences of more than 60 words only. "Every word asked": sentences in which each word of the treebank is a word of ours too, so that
nothing is passed over in silence; the others count by the words that do line up, and "strict" counts them as missed."""
from __future__ import annotations
import argparse, random, sys, warnings
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi import treebank as TB  # noqa: E402
from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space  # noqa: E402
from naomi.tree import walk  # noqa: E402
from naomi.trees import OFFERED, RELATIONS, TAG_ID, TAGS, TreeEncoder  # noqa: E402
from train_trees import one  # noqa: E402

CUTS = (0.003, 0.001, 0.0003, 0.0001, 0.00003)


def kept(tree, links):
    """For each marked link whether the finished tree still has it; a helper verb that was folded in has its place with its verb."""
    at = {n.token_index: n for n, *_ in walk(tree.root) if n.token_index is not None and n.implied is None}
    have = {(i, h + 1, r) for i, h, r, _p in tree.open}
    for i, (h, r) in links.items():
        if i in at:
            yield (i, h, RELATIONS[r]) in have or h > 0 and h - 1 not in at and any(q[0] == i and q[2] == RELATIONS[r] for q in have)
        else:                               # folded: right if its verb was the marked one
            yield h - 1 in at and bool(at[h - 1].helpers) and RELATIONS[r] == "MODIFICATION"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+"), ap.add_argument("--n", type=int, default=500), ap.add_argument("--encoder", default=DEFAULT_ENCODER_CKPT)
    ap.add_argument("--show", type=int, default=0), ap.add_argument("--types", action="store_true")
    ap.add_argument("--handed", action="store_true"), ap.add_argument("--long", action="store_true")
    a = ap.parse_args()
    enc = None if a.types else TreeEncoder.load(a.encoder, _sense_space())
    for spec in a.files:
        lang, path = spec.split(":", 1)
        ss = [s for s in TB.read_conllu(path) if (60 < len(s.toks) if a.long else 2 <= len(s.toks) <= 60)]
        random.Random(0).shuffle(ss)
        rows, no_type, no_link, many, few, handed = [], Counter(), [], [], 0, []
        for s in ss[:a.n]:
            r = one((lang, s))
            if r is None or not r[2]:
                few += 1
                continue
            _l, words, links, tags, *_ = r
            bad = [i for i, t in tags.items() if words[i].is_node and t not in {TAG_ID[o.tag] for o in words[i].options}]
            for i in bad:
                no_type[(words[i].token, TAGS[tags[i]], "/".join(o.tag for o in words[i].options))] += 1
            many.append((np.mean([len(w.options) for w in words if w.is_node]), 0, 0))
            low = {c: True for c in CUTS}
            if enc is not None:
                _t, share = enc.shares(words, lang)
                q = {i: share[i, h, k if h else slice(None)].max() for i, (h, k) in links.items()}
                low = {c: min(q.values()) >= c for c in CUTS}
                many[-1] = (many[-1][0], np.mean([(share[i].max(-1) >= OFFERED).sum() for i in links]), np.mean([(share[i] >= OFFERED).sum() for i in links]))
                no_link += [(round(float(v), 5), words[i].token, "<-", words[links[i][0] - 1].token if links[i][0] else "ROOT", RELATIONS[links[i][1]], s.text)
                            for i, v in q.items() if v < OFFERED]
                if a.handed:
                    handed.append(all(kept(enc.readings(s.text, lang, k=1, words=words)[0].tree, links)))
            asked = sum(t.upos != "PUNCT" for t in s.toks) <= sum(TAGS[t] != "PUNCT" for t in tags.values())
            rows.append((not bad, low, asked))
        t = np.array([x for x, *_ in rows])
        print(f"{Path(path).name}: {len(rows)} sentences ({few} could not be lined up); parts of speech complete {t.mean():.3f}, {np.mean([m[0] for m in many]):.2f} a word; every word asked {np.mean([z for *_, z in rows]):.3f}")
        if enc is not None:
            print("   places and relations complete, from " + "  ".join(f"{c}: {np.mean([y[c] for _x, y, _z in rows]):.3f}" for c in CUTS)
                  + f";   ALL COMPLETE from {OFFERED}: {np.mean([x and y[OFFERED] for x, y, _z in rows]):.3f}   ({np.mean([m[1] for m in many]):.1f} places, {np.mean([m[2] for m in many]):.1f} with relations, a word); strict {sum(x and y[OFFERED] and z for x, y, z in rows) / (len(rows) + few):.3f}"
                  + (f"; places and relations in the finished tree {np.mean(handed):.3f}" if handed else ""), flush=True)
        if a.show:
            print("  ", *[f"{w} {t} ({o}) {n}" for (w, t, o), n in no_type.most_common(a.show)], sep="; ")
            random.Random(1).shuffle(no_link)
            print(*no_link[:a.show], sep="\n   ")


if __name__ == "__main__":
    main()
