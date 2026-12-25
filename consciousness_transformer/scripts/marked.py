"""Real documents in which people marked how each word is to be read: does the mind, with the whole paragraph in view, choose better than the
encoder's own first choice? And the same documents as something to learn choosing from. No question is asked.

  python scripts/marked.py --read test --out /tmp/marked.pkl en:GUM-test.conllu es:AnCora-test.conllu semcor:40       read once, slow
  python scripts/marked.py --check MODEL.pt /tmp/marked.pkl
  python scripts/marked.py --read train --only 0/2 --encoder HALF.pt --out ... en:GUM-train.conllu ...                 to train on: see below

Treebanks mark places, relations and parts of speech, SemCor (nltk) meanings. The text is not kept in this repository.

Only documents that the encoder was not trained on say anything, for of the others it is too sure. To train on: files that no encoder saw (the dev
parts, other treebanks), or an encoder trained without part K of N (train_trees.py --part K/N) that reads just that part (--only K/N).
SemCor is no fair ground for the first choice of a meaning: how common a meaning is was counted on that very text.
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import random
import sys
import time
import warnings
from collections import defaultdict
from difflib import SequenceMatcher
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

from naomi import treebank as TB  # noqa: E402
from naomi.tree import walk  # noqa: E402
from naomi.words import class_of  # noqa: E402

_ENC = None
SEMCOR = "semcor"
ROOM = 220                      # words of a paragraph in view at once


# --------------------------------------------------------------------------- reading
def kinds_of(node, options):
    """The parts of speech that each of the word's readings stands for: its own, then those of ``also``, in their order."""
    own = node.originally or node.pos           # "and" stands for what it joins in the finished tree
    left, out = [o for o in options if o.tag != own], [{own}]
    for _p, lemma, senses, *_form in node.also:
        if not senses or class_of(senses[0]):       # all that have no meaning are handed on as one; a meaning that is still open says of what class it is
            these = {o.tag for o in left if not o.senses and (not senses or o.tag == class_of(senses[0]))}
            left = [o for o in left if o.tag not in these]
            out.append(these)
            continue
        at = [i for i, o in enumerate(left) if o.lemma == lemma and list(o.senses) == list(senses)] or [i for i, o in enumerate(left) if list(o.senses) == list(senses)]
        assert at, (node.token, own, lemma, [(o.tag, o.lemma) for o in options])
        out.append({left.pop(at[0]).tag})
    out[0] |= {o.tag for o in left if list(o.senses) == list(node.senses)}        # one with the same meanings is not handed on twice
    return out


def read_document(job):
    """[(tree with all that is handed on, {word: {what was marked: it}}, {word: the parts of speech of its readings})]"""
    global _ENC
    lang, sents = job
    if _ENC is None:
        import torch
        from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space
        from naomi.trees import TreeEncoder
        torch.set_num_threads(1)
        _ENC = TreeEncoder.load(os.environ.get("NAOMI_ENCODER") or DEFAULT_ENCODER_CKPT, _sense_space())
    from naomi.trees import RELATIONS, TAGS, words_of
    from train_trees import one
    out = []
    for s in sents:
        gold = defaultdict(dict)
        if lang == SEMCOR:
            text, said = " ".join(t for t, _g in s), [t for t, _g in s]
            words = words_of(text, "en")
            for m in SequenceMatcher(None, [t.lower() for t in said], [w.token.lower() for w in words], autojunk=False).get_matching_blocks():
                for k in range(m.size):
                    if s[m.a + k][1]:
                        gold[m.b + k]["meaning"] = s[m.a + k][1]
        else:
            got = one((lang, s))
            if got is None:
                continue
            text, words = s.text, got[1]
            for i, (h, r) in got[2].items():
                gold[i]["place"], gold[i]["relation"] = h - 1, (h - 1, RELATIONS[r])
            for i, t in got[3].items():
                gold[i]["part of speech"] = TAGS[t]
        rs = _ENC.readings(text, "en" if lang == SEMCOR else lang) if len(words) <= 60 else []
        if rs:
            nodes = {n.token_index: n for n, _d, _p in walk(rs[0].tree.root) if n.token_index is not None and n.implied is None}
            out.append((rs[0].tree, dict(gold), {i: kinds_of(n, words[i].options) for i, n in nodes.items()}))
    return out


def documents(lang, path):
    """[(language, sentences of one document)]"""
    if lang == SEMCOR:
        from nltk.corpus import semcor
        from nltk.corpus.reader.wordnet import Lemma
        ids, docs = sorted(semcor.fileids()), []
        random.Random(1).shuffle(ids)
        lo, hi = map(int, path.split("-")) if "-" in path else (0, int(path))
        for f in ids[lo:hi]:
            doc = []
            for s in semcor.tagged_sents(f, tag="sem"):
                toks = []
                for c in s:
                    ws = c.leaves() if hasattr(c, "leaves") else list(c)
                    lemma = c.label() if len(ws) == 1 and hasattr(c, "label") else None
                    toks += [(w, lemma.synset().name() if isinstance(lemma, Lemma) else "") for w in ws]
                if 3 <= len(toks) <= 60:
                    doc.append(toks)
            docs.append((lang, doc))
        return docs
    from train_trees import document
    docs = defaultdict(list)
    for s in TB.read_conllu(path):
        if 2 <= len(s.toks) <= 60:
            docs[document(s.sent_id)].append(s)
    return [(lang, d) for d in docs.values()]


# --------------------------------------------------------------------------- graphs, with what was marked
def choices(grapher, g, s, tree, gold, kinds):
    """What there is to choose for every marked word of statement ``s``: [(what, its marked reading is among them, [(option, its place in the
    graph's lists)], the options that are right)]. Several entries of a list may be one option: a place with several relations."""
    nodes = {int(k): n for k, n in zip(np.flatnonzero(g.stmt == s), [n for n, _d, _p in walk(tree.root)])}
    number = {k: n.token_index for k, n in nodes.items() if n.implied is None}
    first = {}
    for w, h, r, _p in tree.open:
        first.setdefault(w, (h, r))         # the link that it has in the tree, as the sentence says it, before the tree was finished
    ways, rows = defaultdict(list), defaultdict(list)
    from naomi.mind import RELATIONS
    for e, (k, h, r, _w) in enumerate(g.edges.tolist()):
        if k in number:
            ways[k].append((e, first[number[k]] if not ways[k] and number[k] in first else (number.get(h, -1) if h >= 0 else -1, RELATIONS[r - 1] if r else "")))
    for i, k in enumerate(g.whose.tolist()):
        if k in number:
            rows[k].append(i)
    out = []
    for k, w in number.items():
        for what, right in gold.get(w, {}).items():
            if what in ("place", "relation"):
                opts = [(link[0] if what == "place" else link, e) for e, link in ways[k]]
                ok = {right}
            else:
                n, means = nodes[k], []
                named = [t for (p, _l, ss, *_f), t in zip(n.also, kinds[w][1:]) if p and not ss]
                for ss, t in [(n.senses if n.kind != "name" else [], kinds[w][0]), *((x[2], t) for x, t in zip(n.also, kinds[w][1:]) if x[2])]:
                    means += [(x, tuple(sorted(t))) for x in ss or [""]]
                means += [("", tuple(sorted(set().union(*named))))] * bool(named)
                if len(means) != len(rows[k]):
                    assert not rows[k], (n.lemma, len(means), len(rows[k]))           # one way only, and it means nothing
                    continue
                opts = [(m[what != "meaning"], i) for m, i in zip(means, rows[k])]
                ok = {right} if what == "meaning" else {o for o, _i in opts if right in o}
            out.append((what, opts, ok))
    return out


def graphs(docs, grapher, room: int = ROOM):
    """[(document, Graph, its choices)]: paragraphs, as many sentences as fit. ``right`` and ``meant`` are what to learn from."""
    for d, doc in enumerate(docs):
        part, size = [], 0
        for item in [*doc, None]:
            n = 0 if item is None else sum(1 for _ in walk(item[0].root))
            if part and (item is None or size + n > room):
                g = grapher([x[0] for x in part[:-1]], part[-1][0])
                g.asked[:] = 0
                all_ = [c for s, x in enumerate(part) for c in choices(grapher, g, s, *x)]
                g.right, g.meant = np.zeros(len(g.weight), dtype=np.float32), np.zeros(len(g.share), dtype=np.float32)
                for what, opts, ok in all_:
                    if what != "place":         # with its relation, where both are marked
                        for o, i in opts:
                            if o in ok:
                                (g.right if what == "relation" else g.meant)[i] = 1.0
                yield d, g, all_
                part, size = [], 0
            if item is not None and n <= room:
                part.append(item)
                size += n


# --------------------------------------------------------------------------- who chooses better
def best(opts, weight):
    total = defaultdict(float)
    for o, i in opts:
        total[o] += float(weight[i])
    o = max(total, key=total.get)
    return o, total[o]


def by_chance(n, k):
    """How often a fair coin would come down so unevenly: ``k`` of ``n`` (both sides)."""
    m = min(k, n - k)
    return min(1.0, 2 * sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)) for i in range(m + 1))) if n else 1.0


def compare(model, docs, steps: int = 0):
    """{what: [(document, how sure the encoder was, encoder right, mind right, they differ)]} for all marked words with the marked reading among several."""
    import torch
    from naomi.mind import Batch, Grapher, Mind, answers_of
    from naomi.reader import _sense_space
    u = _sense_space()
    m, meta = Mind.load(model, u)
    assert m.config["back"], "this mind was made without --back: it takes every place as the encoder gives it"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m.to(dev).eval()
    out, steps, back = defaultdict(list), steps or meta["args"]["steps"], []
    time_ = torch.tensor([[0.5, 1.0]])          # a mind with dials gets all the time there is
    for lang, ds in docs.items():
        grapher = Grapher(u, answers_of("en" if lang == SEMCOR else lang))
        items = list(graphs(ds, grapher))
        for d, g, all_ in items:                # one by one, so that none reads on because another has not finished
            b = Batch([g], grapher.points, dev, dials=time_)
            with torch.no_grad():
                o = m(b, steps, len(grapher.answers))
            back.append([float(x) for x in o.redone])
            way, mean = o.ways[-1].cpu().numpy(), o.means[-1].cpu().numpy()
            for what, opts, ok in all_:
                if len({x for x, _i in opts}) > 1 and any(x in ok for x, _i in opts):
                    links = what in ("place", "relation")
                    (a, sure), (z, _s) = best(opts, g.weight if links else g.share), best(opts, way if links else mean)
                    out[lang, what].append((d, sure, a in ok, z in ok, a != z))
    return out, back


def show(out, back):
    print(f"{len(back)} paragraphs; it went back to {sum(map(bool, back))} of them, and chose again by {np.mean([x for b in back for x in b] or [0]):.2f} on average")
    for (lang, what), rows in out.items():
        for name, at in (("all", rows), ("open: the encoder's first below .9", [x for x in rows if x[1] < 0.9])):
            if at:
                d, _s, a, z, differ = (np.array(x) for x in zip(*at))
                mind, enc = int((z & ~a).sum()), int((a & ~z).sum())
                each = [np.sign(z[d == k].mean() - a[d == k].mean()) for k in set(d.tolist())]
                print(f"{lang} {what}, {name}: {len(at)} words; encoder's first choice right {a.mean():.3f}, the mind's {z.mean():.3f}; they differ in {int(differ.sum())}: "
                      f"mind right {mind}, encoder right {enc}, neither {int(differ.sum()) - mind - enc} (by chance: {by_chance(mind + enc, mind):.3f}); "
                      f"documents where the mind is better {each.count(1)}, worse {each.count(-1)} of {len(each)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="LANG:FILE.conllu, or semcor:HOW MANY DOCUMENTS or semcor:FROM-TO; with --check the file that --read wrote")
    ap.add_argument("--read", default="", help="the name of the part: train, dev, test")
    ap.add_argument("--check", default="", help="a mind")
    ap.add_argument("--out", default="/tmp/marked.pkl", help="parts are added to it")
    ap.add_argument("--part", default="test", help="which part to check")
    ap.add_argument("--helpers", type=int, default=2)
    ap.add_argument("--documents", type=int, default=0, help="so many of each file, drawn at random")
    ap.add_argument("--encoder", default="", help="the encoder that reads")
    ap.add_argument("--only", default="", help="K/N: only the documents that this encoder was trained without (train_trees.py --part)")
    a = ap.parse_args()
    if a.check:
        docs = pickle.load(open(a.files[0], "rb"))[a.part]
        show(*compare(a.check, docs))
        return
    from train_trees import left_out
    os.environ["NAOMI_ENCODER"] = a.encoder
    got, t0 = pickle.load(open(a.out, "rb")) if Path(a.out).exists() else {}, time.time()
    with Pool(a.helpers) as pool:
        for f in a.files:
            lang, path = f.split(":", 1)
            jobs = [d for d in documents(lang, path) if lang == SEMCOR or not a.only or left_out(d[1][0].sent_id, a.only)]
            random.Random(0).shuffle(jobs)
            docs = [d for d in pool.imap(read_document, jobs[:a.documents or None]) if d]
            got.setdefault(a.read, {}).setdefault(lang, []).extend(docs)
            print(a.read, f, len(docs), "documents", sum(map(len, docs)), f"sentences {time.time() - t0:.0f}s", flush=True)
            pickle.dump(got, open(a.out, "wb"), protocol=5)          # file by file, so that nothing is lost


if __name__ == "__main__":
    main()
