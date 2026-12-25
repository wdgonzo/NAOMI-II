"""What reaches the mind, not what the encoder thinks inside: of all that a word may mean and be, and of all places it may hang, how much is
in the trees that are handed on? No question of what comes first: choosing is the mind's work.

  python scripts/check_delivered.py [--ud FILE.conllu] [--n 400] [--show]"""
from __future__ import annotations
import argparse, random, sys, warnings
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi import mind, treebank as TB  # noqa: E402
from naomi.memory import usual  # noqa: E402
from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space  # noqa: E402
from naomi.tree import walk  # noqa: E402
from naomi.trees import TAG_ID, TreeEncoder, words_of  # noqa: E402


def meanings(n):
    """The meanings of a word that the mind gets to see."""
    left = 1 - sum(p for p, *_ in n.also)
    all_ = [(left * p, s) for p, s in zip(usual(n.lemma, tuple(n.senses)), n.senses)] + [(q * p, s) for q, lem, ss, *_ in n.also if ss for p, s in zip(usual(lem, tuple(ss)), ss)]
    return [s for _p, s in sorted(all_, key=lambda x: -x[0])][:getattr(mind, "MEANINGS", None)]


def read(enc, text, words=None):
    words = words or words_of(text)
    t = enc.readings(text, words=words, surface=True)[0].tree
    return words, {n.token_index: n for n, *_ in walk(t.root) if n.token_index is not None}, {(i, h): p for i, h, _r, p in t.open}


def types(word, node):
    """Which of its parts of speech reach the mind: those whose meanings do."""
    got = set(meanings(node))
    return {o.tag for o in word.options if o.tag == (node.originally or node.pos) or (o.senses and got & set(o.senses))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ud"), ap.add_argument("--n", type=int, default=400), ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    enc = TreeEncoder.load(DEFAULT_ENCODER_CKPT, _sense_space())
    for name in ("all_ways.tsv", "all_ways_2.tsv"):
        c = {"where it hangs": [], "what it is": []}
        for line in (ROOT / "data" / "reading" / name).read_text(encoding="utf-8").splitlines():
            if line[:1] in "#":
                continue
            text, want = line.split("\t")
            kind = " = " in want
            words, at, links = read(enc, text)
            low = [w.token.lower() for w in words]
            word, ways = want.split(" = " if kind else ": ")
            i = low.index(word.lower())
            has = [v in types(words[i], at[i]) if i in at else False for v in ways.split()] if kind else [(i, low.index(v.lower())) in links for v in ways.split()]
            c["what it is" if kind else "where it hangs"].append(has)
            if a.show and not all(has):
                print("   not all:", text, want, has)
        for k, v in c.items():
            print(f"{name}: {k}: every way in {sum(map(all, v))} of {len(v)}, {sum(map(sum, v))} of {sum(map(len, v))} ways")
    if a.ud:
        ss = [s for s in TB.read_conllu(a.ud) if 2 <= len(s.toks) <= 60]
        random.Random(0).shuffle(ss)
        from train_trees import one
        tag, link, whole, places, kinds, sens, every = [], [], [], [], [], [], []
        for s in ss[:a.n]:
            r = one(("en", s))
            if r is None or not r[2]:
                continue
            words, at, links = read(enc, s.text, r[1])
            hit = [(d, h - 1) in links for d, (h, _r) in r[2].items()]
            link += hit
            whole.append(all(hit))
            places.append(len(links) / len(at))
            for i, n in at.items():
                known = {x for o in words[i].options for x in o.senses}
                if known:
                    got = set(meanings(n)) & known
                    sens.append(len(got)), every.append(len(known))
                    t = types(words[i], n)
                    kinds.append(len(t) / len(words[i].options))
                    if TAG_ID and r[3].get(i) in {TAG_ID[o.tag] for o in words[i].options}:
                        tag.append(r[3][i] in {TAG_ID[x] for x in t})
        print(f"{Path(a.ud).name}: marked link {np.mean(link):.3f}, all links of a sentence {np.mean(whole):.3f}, places a word {np.mean(places):.2f}; marked part of speech {np.mean(tag):.4f}, "
              f"of all parts of speech a word has {np.mean(kinds):.3f}; of all meanings a word has {sum(sens) / sum(every):.3f} ({np.mean(sens):.1f} of {np.mean(every):.1f} a word)")
    from nltk.corpus import semcor, wordnet
    from nltk.corpus.reader.wordnet import Lemma
    ids, _n, ok, rare, own = semcor.fileids(), 0, [], [], 0
    random.Random(1).shuffle(ids)
    for f in ids[:40]:
        for s in semcor.tagged_sents(f, tag="sem")[:max(1, a.n // 40)]:
            toks, gold = [], {}
            for c in s:
                ws = c.leaves() if hasattr(c, "leaves") else list(c)
                if len(ws) == 1 and hasattr(c, "label") and isinstance(c.label(), Lemma):
                    gold[len(toks)] = c.label()
                toks += ws
            if not 3 <= len(toks) <= 45:
                continue
            words, at, _l = read(enc, " ".join(toks))
            for m in SequenceMatcher(None, [t.lower() for t in toks], [w.token.lower() for w in words], autojunk=False).get_matching_blocks():
                for k in range(m.size):
                    if m.a + k in gold and m.b + k in at and (at[m.b + k].senses or at[m.b + k].also):
                        g, x = gold[m.a + k].synset().name(), at[m.b + k]
                        if any(q.startswith("fn.") for q in x.senses):          # our own language file says what it means, not the wordnet
                            own += 1
                            continue
                        hit = g in meanings(x)
                        ok.append(hit)
                        if gold[m.a + k].synset() not in wordnet.synsets(x.lemma)[:4]:
                            rare.append(hit)
    print(f"SemCor: the meaning people marked reaches the mind for {np.mean(ok):.4f} of {len(ok)} words; {np.mean(rare):.3f} of the {len(rare)} with a rarer meaning ({own} words of the language file left out)")


if __name__ == "__main__":
    main()
