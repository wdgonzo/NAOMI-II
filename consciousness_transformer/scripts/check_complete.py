"""The gate before the mind is trained: in how many sentences is NOTHING of the reading people marked missing from what is handed on? One word whose
place, relation or part of speech is not there, and the sentence counts as missed. What comes first is not asked.

  python scripts/check_complete.py LANG:FILE.conllu ... [LANG+LANG:FILE.conllu reads with several at once] [--n 500] [--encoder E] [--show 20] [--types] [--long]

It looks at the graph the mind gets (``mind.Grapher``), after helper verbs were folded in and passives turned round, not at what the encoder thinks
inside. --types: only the word lists, fast. --long: sentences of more than 60 words only. "Every word asked": sentences in which each word of the
treebank is a word of ours too, so that nothing is passed over in silence; the others count by the words that do line up, and "strict" counts them,
and sentences that could not be lined up, as missed."""
from __future__ import annotations
import argparse, random, sys, warnings
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi import treebank as TB  # noqa: E402
from naomi.mind import RELATIONS as SEEN, Grapher  # noqa: E402
from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space, languages  # noqa: E402
from naomi.tree import walk  # noqa: E402
from naomi.trees import OFFERED, REL_ROOT, RELATIONS, TAG_ID, TAGS, TreeEncoder  # noqa: E402
from naomi.types import KIND_NAME  # noqa: E402
from naomi.words import GIVEN  # noqa: E402
from train_trees import one  # noqa: E402

CUTS = (0.003, 0.001, 0.0003, 0.0001, OFFERED)


def handed_on(tree, grapher, words, links, tags, lang="en"):
    """-> ({word: weight that its marked place and relation have in the graph}, words whose marked part of speech is not there, (places, places with
    relations, meanings) a word)"""
    g = grapher([], tree)
    nodes = [n for n, *_ in walk(tree.root)]
    first = len(g.words) - len(nodes)
    at = {n.token_index: first + k for k, n in enumerate(nodes) if n.token_index is not None and n.implied is None}
    ways = {}
    for (k, h, r, _w), p in zip(g.edges.tolist(), g.weight.tolist()):
        ways.setdefault(k, {})[h, SEEN[r - 1]] = p
    many = np.bincount(g.whose, minlength=len(g.words))
    q, bad = {}, []
    for i, (h, r) in links.items():
        r = RELATIONS[r]
        if i not in at:             # a helper verb is in the form of its verb: right if that is the marked one
            up = at.get(h - 1)
            q[i] = float(up is not None and words[i].token in nodes[up - first].helpers and r == "MODIFICATION")
        elif h == 0:
            q[i] = ways[at[i]].get((-1, REL_ROOT), 0.0) or sum(p for (up, _r), p in ways[at[i]].items() if up >= 0 and nodes[up - first].implied is not None)
        elif h - 1 in at:
            q[i] = ways[at[i]].get((at[h - 1], r), 0.0)
        else:                       # it hangs on a helper that was folded in: now on its verb
            q[i] = max((p for (up, x), p in ways[at[i]].items() if up >= 0 and x == r and words[h - 1].token in nodes[up - first].helpers), default=0.0)
    for i, t in tags.items():
        if not words[i].is_node:
            continue
        o = next((o for o in words[i].options if o.tag == TAGS[t]), None)
        if o is None or i not in at:
            if o is None or TAGS[t] != "AUX":
                bad.append(i)
            continue
        n = nodes[at[i] - first]
        whole = many[at[i]] >= sum(len(x[2]) for x in n.also) + (0 if n.kind == KIND_NAME else len(n.senses))
        own, held = [] if n.kind == KIND_NAME else list(n.senses), GIVEN.held(o, words[i], languages(lang)[o.of])
        if not (whole and (TAGS[t] in (n.pos, n.originally) or held == own or any(held == list(x[2]) for x in n.also))):
            bad.append(i)
    return q, bad, (np.mean([len({h for h, _r in ways[k]}) for k in at.values()]), np.mean([len(ways[k]) for k in at.values()]), np.mean([many[k] for k in at.values()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+"), ap.add_argument("--n", type=int, default=500), ap.add_argument("--encoder", default=DEFAULT_ENCODER_CKPT)
    ap.add_argument("--show", type=int, default=0), ap.add_argument("--types", action="store_true"), ap.add_argument("--long", action="store_true")
    a = ap.parse_args()
    enc, grapher = (None, None) if a.types else (TreeEncoder.load(a.encoder, _sense_space()), Grapher(_sense_space(), []))
    for spec in a.files:
        lang, path = spec.split(":", 1)
        lang = tuple(lang.split("+")) if "+" in lang else lang
        ss = [s for s in TB.read_conllu(path) if (60 < len(s.toks) if a.long else 2 <= len(s.toks) <= 60)]
        random.Random(0).shuffle(ss)
        rows, no_type, no_link, many, few = [], Counter(), [], [], 0
        for s in ss[:a.n]:
            r = one((lang, s))
            if r is None or not r[2]:
                few += 1
                continue
            _l, words, links, tags, *_ = r
            low, size = {c: True for c in CUTS}, (0, 0, 0)
            if enc is None:
                bad = [i for i, t in tags.items() if words[i].is_node and t not in {TAG_ID[o.tag] for o in words[i].options}]
            else:
                q, bad, size = handed_on(enc.readings(s.text, lang, k=1, words=words)[0].tree, grapher, words, links, tags, lang)
                low = {c: min(q.values()) >= 0.9 * c for c in CUTS}         # (the weights of a word were made to sum to 1 after the cut)
                no_link += [(v, words[i].token, "<-", words[links[i][0] - 1].token if links[i][0] else "ROOT", RELATIONS[links[i][1]], s.text) for i, v in q.items() if not v]
                low[OFFERED] = all(q.values())
            for i in bad:
                no_type[(words[i].token, TAGS[tags[i]], "/".join(o.tag for o in words[i].options))] += 1
            many.append((np.mean([len(w.options) for w in words if w.is_node]), *size))
            rows.append((not bad, low, sum(t.upos != "PUNCT" for t in s.toks) <= sum(TAGS[t] != "PUNCT" for t in tags.values())))
        many = np.mean(many, 0)
        print(f"{spec.split(':')[0]} {Path(path).name}: {len(rows)} sentences ({few} could not be lined up); parts of speech complete {np.mean([x for x, *_ in rows]):.3f}, {many[0]:.2f} a word; "
              f"every word asked {np.mean([z for *_, z in rows]):.3f}")
        if enc is not None:
            print("   places and relations complete, from " + "  ".join(f"{c}: {np.mean([y[c] for _x, y, _z in rows]):.3f}" for c in CUTS)
                  + f";   ALL COMPLETE: {np.mean([x and y[OFFERED] for x, y, _z in rows]):.3f}, strict {sum(x and y[OFFERED] and z for x, y, z in rows) / (len(rows) + few):.3f}"
                  f"   ({many[1]:.1f} places, {many[2]:.1f} with relations, {many[3]:.1f} meanings, a word)", flush=True)
        if a.show:
            print("  ", *[f"{w} {t} ({o}) {n}" for (w, t, o), n in no_type.most_common(a.show)], sep="; ")
            random.Random(1).shuffle(no_link)
            print(*no_link[:a.show], sep="\n   ")


if __name__ == "__main__":
    main()
