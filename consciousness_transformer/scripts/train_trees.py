"""Train the tree encoder (naomi.trees) on trees made by people: Universal Dependencies, converted to the project's relations.

  python scripts/train_trees.py --train en:EWT_TRAIN.conllu en:GUM_TRAIN.conllu es:ANCORA_TRAIN.conllu \
                                --dev en:GUM_DEV.conllu es:ANCORA_DEV.conllu --out runs/trees_2026-12-22 --minutes 60
  --train en+es:FILE ...  reads the file with both languages at once, as a sentence is read when nobody says which it is in
  python scripts/train_trees.py --score runs/trees_2026-12-22/best.pt --dev es:TEST.conllu [--grammar en]

One network for all languages; it is never told which language a sentence is in. The language comes in through its files:
``lexicons/<lang>.json`` + counted forms (what a word can be), USVS (what it can mean), ``grammars/<lang>.json`` (what may attach
to what). The sentences themselves are licensed and stay out of the repository.
"""
from __future__ import annotations

import argparse
import ctypes
import copy
import re
import zlib
import json
import pickle
import random
import sys
import time
import warnings
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
warnings.filterwarnings("ignore")

from naomi import treebank as TB  # noqa: E402
from naomi.reader import _sense_space  # noqa: E402
from naomi.types import KIND_NAME, KIND_WORD  # noqa: E402
from naomi.trees import (COUNTED, HINTS, Option, Word, FORCES, IMPLIED_ID, RELATIONS, TAG_ID, Batch, Numbers, Points, counted_name, grammar_table, languages, _stays, TreeEncoder, TreeNet, numbers, words_of)  # noqa: E402

REL_ID = {r: i for i, r in enumerate(RELATIONS)}
_TABLE = TB.load_table()


def by_form(lang):
    """Whether it is a language that we have a counted grammar of and no words."""
    return languages(lang)[0].startswith(COUNTED)


def one(job):
    """(language, treebank sentence) -> (language, words, {word: (head, relation)}, {word: part of speech}) or None."""
    lang, s = job
    if by_form(lang):
        words, groups = words_as_marked(lang, s), [[t.id] for t in s.toks]
    else:
        words = words_of(s.text, lang)
        groups, _status = TB.align(s, [w.token for w in words])
    conv = TB.convert(s, _TABLE)
    if groups is None or not conv.well_formed:
        return None
    links = TB.project_links(conv, groups, [w.is_node for w in words])
    upos = {t.id: TB.tag_of(t, _TABLE) for t in s.toks}
    tags = {p: TAG_ID[upos[g[0]]] for p, g in enumerate(groups) if len(g) == 1 and upos[g[0]] in TAG_ID}
    word_at = {g[0]: p for p, g in enumerate(groups) if g}
    unsaid = {word_at[i]: IMPLIED_ID[k] for i, k in TB.implied_subjects(s).items() if i in word_at}
    return lang, words, {p: (k.head + 1, REL_ID.get(k.label, REL_ID["MODIFICATION"])) for p, k in links.items()}, tags, unsaid, [
        {word_at[i]: v for i, v in d.items() if i in word_at} for d in TB.how_it_is_said(s)]


_MAY_BE = {}            # language -> spelling -> the parts of speech it was marked as


def words_as_marked(lang, s):
    """The words of a language that we have no dictionary of, for the net that sees the form only: what people marked their form as, and
    every part of speech that this spelling was marked as elsewhere."""
    out = []
    for t in s.toks:
        tag = TB.tag_of(t, _TABLE)
        tags = [tag, *(x for x in _MAY_BE.get(lang, {}).get(t.form.lower(), ()) if x != tag)]
        f = dict(kv.split("=", 1) for kv in t.feats.split("|") if "=" in kv)
        is_ = {("person", f.get("Person", "") + {"Sing": "s", "Plur": "p"}.get(f.get("Number", ""), "")), ("gender", f.get("Gender")), ("case", f.get("Case")),
               ("form", {"Conv": "Ger"}.get(f.get("VerbForm"), f.get("VerbForm"))), ("mood", f.get("Mood")), ("tag", tag)}
        out.append(Word(t.form.lower(), [Option(x, [], t.form.lower(), [], KIND_NAME if x in ("PROPN", "NUM", "PUNCT") else KIND_WORD) for x in tags if x in TAG_ID],
                        np.array([float(h in is_) for h in HINTS], dtype=np.float32)))
    return out


_GRAMMAR = {}


def taught(job):
    """(language, sentence) -> the same as ``one``, with the language's grammar file as the teacher: its tree, if its rules place every
    word. For kinds of sentence the treebanks have few of (short questions). What the grammar knows goes into the weights this
    way; nothing asks it again when a sentence is read."""
    from naomi.encoder import supervision_from_tree
    from naomi.reader import Reader
    from naomi.tree import reading_confidence, token_nodes
    lang, text = job
    if lang not in _GRAMMAR:
        _GRAMMAR[lang] = Reader(lang=lang, use_encoder=False, parser_seconds=2.0)
    rd = _GRAMMAR[lang]
    tree = rd.read(text).tree
    words = words_of(text, lang)
    if tree is None or reading_confidence(tree) < 1.0 or [w.token for w in words] != rd.tokens_of(text)[0]:
        return None
    sv = supervision_from_tree(tree, len(words))
    if not all(s for s, w in zip(sv.sup, words) if w.is_node) or any(r not in REL_ID for r in sv.rel if r):
        return None
    if any(n.pos == "PART" and any(c.pos in ("VERB", "AUX") for c in n.children) for n in token_nodes(tree)):
        return None                     # "to buy": the treebanks hang the mark on the verb, the grammar file the verb on the mark
    tags = {n.token_index: TAG_ID[n.originally or n.pos] for n in token_nodes(tree) if (n.originally or n.pos) in TAG_ID}
    return lang, words, {i: (h, REL_ID[r]) for i, (h, r) in enumerate(zip(sv.head, sv.rel)) if r}, tags, {}, [{}, {}, {}]


def document(sent_id):
    """The document a sentence belongs to: its name without the number of the sentence ("-12", or "-s12" in the Spanish ones)."""
    return re.sub(r"-s?\d+$", "", sent_id)


def left_out(sent_id, part):
    """Whether a sentence's document is one of those kept back, ``part`` = "K/N"."""
    if not part:
        return False
    k, n = map(int, part.split("/"))
    return zlib.crc32(document(sent_id).encode()) % n == k


def in_parts(path):
    """The rows of a training set that was written part by part, so that not all of it has to be in memory at once."""
    with open(path, "rb") as f:
        while f.peek(1):
            yield from pickle.load(f)


def load(specs, limit, cache, teach=(), short=0, part="", others=0):
    if cache and Path(cache).exists():
        return pickle.load(open(cache, "rb"))
    jobs = []
    for sp in specs:
        lang, path = sp.split(":", 1)
        lang = tuple(lang.split("+")) if "+" in lang else lang          # "en+es": read with both
        got = [(lang, s) for s in TB.read_conllu(path) if 2 <= len(s.toks) <= 60]
        if by_form(lang):
            seen = {}
            for _l, s in got:
                for t in s.toks:
                    seen.setdefault(t.form.lower(), Counter())[TB.tag_of(t, _TABLE)] += 1
            _MAY_BE[lang] = {w: [x for x, n in c.most_common(3) if n >= 2 and n >= 0.05 * sum(c.values())] for w, c in seen.items() if len(c) > 1}
            got = [x for x in got if all(TB.tag_of(t, _TABLE) in TAG_ID for t in x[1].toks)]
        random.Random(0).shuffle(got)
        most = others if others and by_form(lang) else limit
        got = got[:most] if most else got
        got = [x for x in got if not left_out(x[1].sent_id, part)]
        jobs += got
        if short and not by_form(lang):              # and clauses of them as sentences of their own
            how, rng, new = TB.ways([s for _l, s in got]), random.Random(1), []
            for _ in range(20 * short):
                s = TB.shorter(rng.choice(got)[1], how, rng)
                if s is not None:
                    new.append((lang, s))
                    if len(new) == short:
                        break
            print(f"{Path(path).name}: {how}, {len(new)} short ones, as", *(s.text for _l, s in new[:6]), sep="\n    ", flush=True)
            jobs += new
            bits = [x for x in (TB.phrase(rng.choice(got)[1], rng) for _ in range(4 * short)) if x is not None][:short]
            print(f"and {len(bits)} phrases, as", *(x.text for x in bits[:6]), sep="\n    ", flush=True)
            jobs += [(lang, x) for x in bits]
    with Pool(2) as pool:
        rows = [r for r in pool.imap(one, jobs, chunksize=50) if r is not None]
    print(f"{len(rows)} of {len(jobs)} sentences lined up", dict(Counter(r[0] for r in rows)), flush=True)
    for sp in teach:
        lang, path = sp.split(":", 1)
        lines = [(lang, x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
        with Pool(2) as pool:
            new = [r for r in pool.imap(taught, lines, chunksize=20) if r is not None]
        print(f"the grammar placed every word in {len(new)} of {len(lines)} sentences of {Path(path).name}", flush=True)
        rows += new * 2
    if cache:
        pickle.dump(rows, open(cache, "wb"), protocol=4)
    return rows


class Item:
    def __init__(self, row, points, sub_id, plain=False):
        """``plain``: for the net that sees the form only, which goes by the counted grammar tables throughout"""
        self.lang, words, links, tags, unsaid, (force, passive, agent) = row
        if plain:
            self.lang = counted_name(self.lang)
        self.x = x = numbers(words, points, sub_id)
        first = {int(i): r for r, i in reversed(list(enumerate(x.word)))}
        self.gold = np.array([x.where.get((i, tags.get(i, -1)), first[i]) for i in range(x.n)])     # the reading people chose, if it is open to us
        self.tag = np.array([tags[i] if (i, tags.get(i, -1)) in x.where else -1 for i in range(x.n)])
        self.choice = np.array([(x.word == i).sum() > 1 for i in range(x.n)]) & (self.tag >= 0)
        self.dep = np.array([i for i in sorted(links) if x.node[i] and (links[i][0] == 0 or x.node[links[i][0] - 1])], dtype=np.int64)
        self.head = np.array([links[int(i)][0] for i in self.dep], dtype=np.int64)
        self.unsaid = np.array([unsaid.get(i, -1) for i in range(x.n)], dtype=np.int64)
        self.how = np.array([[FORCES.index(force[i]) if i in force else -1, int(passive.get(i, -1)), int(agent.get(i, -1))] for i in range(x.n)],
                            dtype=np.int64)
        self.rel = np.array([links[int(i)][1] if links[int(i)][0] else 0 for i in self.dep], dtype=np.int64)
        self.both, self.may = also_open(self), may_be_too(self) if plain else []


def table_of(it):
    """word -> the grammar table of the language that it is read in"""
    gs = [g if isinstance(g, np.ndarray) else grammar_table(g) for g in languages(it.lang)]
    return lambda i: gs[it.x.of[it.gold[i]]]


def also_open(it):
    """For every link, another head that the form allows as well though treebanks nearly always mark this one; else -1.

    1. "old men and women": a modifier of the outermost of several words joined by "and" may belong to them all.
    2. "Peter said that Anna left yesterday": what stands loose at the end of a clause within a clause may belong to the outer one, and
       the other way round. How often people mean it is one thing, whether it can be is another."""
    n = it.x.n
    up = {int(d): (int(h) - 1, int(r)) for d, h, r in zip(it.dep, it.head, it.rel)}
    tag = it.x.tag[it.gold]
    kids = {}
    for d, (h, _r) in up.items():
        kids.setdefault(h, []).append(d)
    last = {}

    def end(k):                             # the last word of all that hangs on k
        if k not in last:
            last[k] = k                     # (should the links run in a ring, they are gone round once)
            last[k] = max([k, *(end(c) for c in kids.get(k, ()))])
        return last[k]
    if kids.get(-1):
        end(kids[-1][0])
    g = table_of(it)
    out = np.full(len(it.dep), -1, dtype=np.int64)
    for k, (d, h, r) in enumerate(zip(it.dep.tolist(), it.head.tolist(), it.rel.tolist())):
        h -= 1
        if r not in LOOSE or h < 0:
            continue
        over, rel = up.get(h, (-1, 0))
        if rel == REL_ID["COORDINATION"] and over >= 0:
            of = [c for c in kids[over] if up[c][1] == rel]
            if len(of) > 1 and ((d < h and h == min(of)) or (d > h and h == max(of))):
                out[k] = over + 1
                continue
        if d < h or tag[h] != TAG_ID["VERB"] or tag[d] not in AT_THE_END or any(c > d for c in kids[h]):
            continue
        # the next verb above whose words end here too
        a = over
        while a >= 0 and end(a) == end(d) and not (tag[a] == TAG_ID["VERB"] and a < d):
            a = up.get(a, (-1, 0))[0]
        if a >= 0 and end(a) == end(d) and g(a)[tag[a], tag[d], 1].max() > 0:
            out[k] = a + 1
            continue
        # or the last verb below, just before it
        before = [c for c in kids[h] if h < c < d]
        b = max(before, default=-1)
        while b >= 0 and not (tag[b] == TAG_ID["VERB"] and b < d):
            b = max([c for c in kids.get(b, ()) if c > b], default=-1)
        if b >= 0 and end(b) < d and g(b)[tag[b], tag[d], 1].max() > 0:
            out[k] = b + 1
    return out


def may_be_too(it):
    """[(word, noun, verb, adjective or adverb)]: what else each word may be by its form. The grammar table must take it, as something usual, where the word
    hangs, and it must take one reading of each word that hangs on it: "I saw her duck", with "her" as a noun's or as somebody."""
    g = table_of(it)
    tag, x = it.x.tag[it.gold], it.x
    is_ = [[] for _ in range(x.n)]
    for w, t, of in zip(x.word.tolist(), x.tag.tolist(), x.of.tolist()):
        if of == x.of[it.gold[w]]:
            is_[w].append(t)
    kids, up = {}, {}
    for d, h in zip(it.dep.tolist(), it.head.tolist()):
        up[d] = h - 1
        kids.setdefault(h - 1, []).append(d)
    out = []
    for i in range(x.n):
        if not it.choice[i] or i not in up or tag[i] == TAG_ID["AUX"]:
            continue
        for t in is_[i]:
            if t != tag[i] and t in OPEN_CLASS and (up[i] < 0 or g(up[i])[tag[up[i]], t, int(i > up[i])].max() >= 1) and all(
                    max(g(i)[t, u, int(c > i)].max() for u in is_[c]) >= 1 for c in kids.get(i, ())):
                out.append((i, t))
    return out


OPEN_CLASS = {TAG_ID[t] for t in ("NOUN", "VERB", "ADJ", "ADV")}
AT_THE_END = {TAG_ID[t] for t in ("ADV", "ADP", "NOUN", "SCONJ")}
OPEN = 0.2                      # what the other head is taught to have, beside the marked one
LOOSE = {REL_ID[r] for r in ("DESCRIPTION", "MODIFICATION", "SPECIFICATION", "SUBORDINATION") if r in REL_ID}
FIXED = {REL_ID[r] for r in ("ROOT", "COORDINATION", "APPOSITION")}


class OtherOrder:
    """The same sentence in a language that does not exist: some kinds of dependents stand on the other side of their head, and
    the grammar table says so. With only a few real languages to learn from, a network remembers their word orders and ignores
    the grammar file (measured: Spanish read with the English file came out the same). Here only the table can tell.

    ``mixed``: in two languages that do not exist, each with its own table. A part of the sentence changes language as often as people do
    who mix two, and what stands around a word follows the language of that word."""

    def __init__(self, it, rng, mixed=False):
        x, luck = it.x, np.random.default_rng(rng.getrandbits(32))
        toss, shape = luck.random, (len(TAG_ID), len(RELATIONS))
        names, tag, gold = languages(it.lang), x.tag[it.gold], it.gold
        two = mixed and len(names) == 1
        of, kids = x.of[gold].copy(), {}
        for d, h, r in zip(it.dep, it.head, it.rel):
            kids.setdefault(int(h) - 1, []).append((int(d), bool(d > h - 1), r))
        if two:
            below = [(kids[-1][0][0], int(toss() < 0.5))]
            while below:
                i, of[i] = below.pop()
                below += [(d, of[i] if toss() < _stays() else 1 - of[i]) for d, _a, _r in kids.get(i, ())]
        flips, tables = [], []
        for name in names * (2 if two else 1):
            if mixed or not flips:
                flip = np.where(toss(shape) < 0.7, toss(shape[1]) < 0.5, toss(shape) < 0.5)     # most kinds go to one side with every word class
                flip[:, list(FIXED)] = False
            g = grammar_table(name)
            flips.append(flip), tables.append(np.where(flip[None, :, None, :], g[:, :, ::-1, :], g))
        kids = {h: [(d, after != bool(flips[of[h] if h >= 0 else 0][tag[d], r])) for d, after, r in ds] for h, ds in kids.items()}
        order = []

        def put(i):
            near = sorted(kids.get(i, ()), key=lambda c: abs(c[0] - i))
            for d, after in reversed(near):
                if not after:
                    put(d)
            order.append(i)
            for d, after in near:
                if after:
                    put(d)
        put(kids[-1][0][0])
        self.lang, at = tuple(tables), {old: new for new, old in enumerate(order)}
        rows = [r for old in order for r in np.flatnonzero(x.word == old)]
        new = {r: k for k, r in enumerate(rows)}
        rows = np.array(rows)
        word = np.array([at[int(x.word[r])] for r in rows])
        self.x = Numbers(len(order), np.ones(len(order), dtype=bool), word, x.tag[rows], x.first[rows], x.point[rows], x.name[rows],
                         [x.subs[r] for r in rows], {(int(w), int(t)): k for k, (w, t) in reversed(list(enumerate(zip(word, x.tag[rows]))))}, x.hints[np.array(order)],
                         x.of[rows], x.share[rows])
        old = np.array(order)
        self.unsaid, self.how = it.unsaid[old], it.how[old]
        self.how[:, 0] = -1             # the end marks are gone, and with them what tells a question
        self.gold, self.tag, self.choice = np.array([new[r] for r in it.gold[old]]), it.tag[old], it.choice[old]
        if two:
            self.in_both(of[old], luck)
        self.dep = np.array([at[int(d)] for d in it.dep])
        self.head = np.array([at[int(h) - 1] + 1 if h else 0 for h in it.head])
        self.rel = it.rel
        self.both, self.may = also_open(self), may_be_too(self)


    def in_both(self, of, luck):
        """Every word is given, beside all that it may be in its own language, what some other word may be, as the same spelling in the other
        language, and how likely it is of each: mostly right, sometimes not."""
        x = self.x
        sure = 1 / (1 + np.exp(-luck.normal(5.0, 3.0, x.n)))
        like = luck.integers(x.n, size=x.n)
        extra = [(i, r) for i in range(x.n) for r in np.flatnonzero(x.word == like[i])]
        i, r = np.array(extra).T
        rows = np.concatenate([np.arange(len(x.word)), r])
        word = np.concatenate([x.word, i])
        self.x = Numbers(x.n, x.node, word, x.tag[rows], x.first[rows], x.point[rows], x.name[rows], [x.subs[k] for k in rows], x.where,
                         (sure[:, None] * x.hints + (1 - sure[:, None]) * x.hints[like]).astype(np.float32), np.concatenate([of[x.word], 1 - of[i]]),
                         np.concatenate([sure[x.word], 1 - sure[i]]).clip(1e-9).astype(np.float32))
        self.choice = self.tag >= 0


def whole(it):
    """Every word has a head, and all of them hang together."""
    head = dict(zip(it.dep.tolist(), it.head.tolist()))
    if len(head) != it.x.node.sum() or list(head.values()).count(0) != 1:
        return False
    for i in head:
        seen = set()
        while i not in seen and head[i]:
            seen.add(i)
            i = head[i] - 1
        if head[i]:
            return False
    return True


def batches(items, size, rng=None):
    ids = sorted(range(len(items)), key=lambda i: (items[i].x.n, i if rng is None else rng.random()))
    out, cur = [], []
    for i in ids:
        if cur and (len(cur) + 1) * items[i].x.n > size:
            out.append(cur)
            cur = []
        cur.append(i)
    out.append(cur)
    if rng:
        rng.shuffle(out)
    return out


def forward(net, points, n_sub, its, grammar=None, predicted=False):
    bt = Batch([it.x for it in its], points, n_sub, [it.lang if grammar is None else grammar for it in its], not net.plain)
    dev = net.root.device
    to = (lambda xs: tuple(x.to(dev, non_blocking=True) for x in xs))
    lp = net.tags(to(bt.inputs()), bt.lens, bt.kinds().to(dev)).logsumexp(1)
    tb = torch.tensor([b for b, it in enumerate(its) for i in range(it.x.n) if it.choice[i]], dtype=torch.long)
    ti = torch.tensor([i for it in its for i in range(it.x.n) if it.choice[i]], dtype=torch.long)
    tg = torch.tensor([int(it.tag[i]) for it in its for i in range(it.x.n) if it.choice[i]], dtype=torch.long)
    if predicted:
        a = lp.argmax(-1).numpy()
        pick = [np.array([it.x.where.get((i, int(a[b, i])), it.gold[i]) for i in range(it.x.n)]) for b, it in enumerate(its)]
    else:
        pick = [it.gold for it in its]
    tb, ti, tg = to((tb, ti, tg))
    allowed, inp = bt.allowed(pick).to(dev), to(bt.inputs(pick))
    H, arc = net.arcs(inp, bt.lens, bt.node.to(dev), allowed)
    ub = torch.tensor([b for b, it in enumerate(its) for i in range(it.x.n) if it.unsaid[i] >= 0], dtype=torch.long)
    ui = torch.tensor([i for it in its for i in range(it.x.n) if it.unsaid[i] >= 0], dtype=torch.long)
    ub, ui = to((ub, ui))
    unsaid = (net.implied(H, inp, ub, ui), torch.tensor([int(v) for it in its for v in it.unsaid if v >= 0], dtype=torch.long, device=dev), ub)
    how = []
    for c in range(3):
        at = [(b, i, int(it.how[i, c])) for b, it in enumerate(its) for i in range(it.x.n) if it.how[i, c] >= 0]
        hb, hi, want = (torch.tensor(v, dtype=torch.long) for v in (zip(*at) if at else ((), (), ())))
        hb, hi, want = to((hb, hi, want))
        how.append((net.said(H, inp, hb, hi)[c], want))
    b = torch.tensor(np.concatenate([np.full(len(it.dep), k) for k, it in enumerate(its)]))
    d, h, r = (torch.from_numpy(np.concatenate([getattr(it, f) for it in its])) for f in ("dep", "head", "rel"))
    b, d, h, r = to((b, d, h, r))
    return lp[tb, ti], tg, arc, H, allowed, b, d, h, r, unsaid, how


def also_said(tl, tg, its):
    """What moves OPEN of the weight of a word's part of speech to the others that it may be."""
    row, at = {}, 0
    for b, it in enumerate(its):
        for i in range(it.x.n):
            if it.choice[i]:
                row[(b, i)] = at
                at += 1
    alt = [(row[(b, i)], t) for b, it in enumerate(its) for i, t in it.may]
    if not alt:
        return 0.0
    r, t = torch.tensor(alt, device=tl.device).T
    n = torch.zeros(len(tg), device=tl.device).index_add_(0, r, torch.ones(len(r), device=tl.device))
    return OPEN * (tl[r, tg[r]] - tl[r, t]).div(n[r]).sum() / len(tg)


def loss_of(net, points, n_sub, its):
    tl, tg, arc, H, allowed, b, d, h, r, (ul, ug, _b), how = forward(net, points, n_sub, its)
    lt = F.nll_loss(tl, tg) if len(tg) else 0.0
    if net.plain and len(tg):
        lt = lt + also_said(tl, tg, its)
    if len(how[0][1]):
        lt = lt + F.nll_loss(*how[0])
    for got, want in how[1:]:
        if len(want):
            lt = lt + F.binary_cross_entropy_with_logits(got, want.float())
    links = arc[b, d, h]
    if net.plain:                   # what else is open, though treebanks mark but one
        two = torch.from_numpy(np.concatenate([it.both for it in its])).to(d.device)
        links = torch.where(two >= 0, (1 - OPEN) * links + OPEN * arc[b, d, two.clamp(min=0)], links)
    return lt + (F.nll_loss(ul, ug) if len(ug) else 0.0) - links.mean() + F.nll_loss(net.rels(H, allowed, b, d, h), r)


@torch.no_grad()
def score(net, points, n_sub, items, grammar=None):
    """Share of words with the right head, and with the right head and relation, from raw text; the tagger's parts of speech
    are our own (predicted). Whole-tree search changes these numbers by little and is left to ``TreeEncoder``."""
    from collections import defaultdict
    from naomi.encoder import NEG, decode_heads
    net.eval()
    t = defaultdict(lambda: np.zeros(6))
    for ids in batches(items, 1500):
        its = [items[i] for i in ids]
        tl, tg, arc, H, allowed, b, d, h, r, (ul, ug, ub), how = forward(net, points, n_sub, its, grammar, predicted=True)
        A = arc.numpy()
        got = torch.zeros(len(its), arc.shape[1], dtype=torch.long)
        for k, it in enumerate(its):
            nodes = np.flatnonzero(it.x.node)
            slot = np.concatenate([[0], nodes + 1])
            W = np.full((len(slot), len(slot)), NEG)
            W[:, 1:] = A[k][np.ix_(nodes, slot)].T
            got[k, nodes] = torch.from_numpy(slot[decode_heads(W)[1:]].astype(np.int64))
        gh = got[b, d]
        rr = net.rels(H, allowed, b, d, gh).argmax(-1)
        bb = b.numpy()
        right, both = (gh == h).numpy(), ((gh == h) & (rr == r)).numpy()
        for k, it in enumerate(its):
            m = bb == k
            name = "+".join(languages(it.lang))
            t[name] += [m.sum(), right[m].sum(), both[m].sum(), 0, 0, bool(m.any() and right[m].all())]
            t[name + "_n"][0] += 1
        did, want = how[0][0].argmax(-1).numpy(), how[0][1].numpy()
        for f in range(len(FORCES)):
            t["force " + (FORCES[f] or "nothing")][:3] += [(want == f).sum(), ((want == f) & (did == f)).sum(), (did == f).sum()]
        for name, (got_, want_) in zip(("passive", "agent"), how[1:]):
            y, z = want_.numpy() == 1, (got_ > 0).numpy()
            t["force " + name][:3] += [y.sum(), (y & z).sum(), z.sum()]
        ug, up = ug.numpy(), ul.argmax(-1).numpy()
        t["unsaid"][:4] += [(ug > 0).sum(), ((ug > 0) & (up > 0)).sum(), ((ug > 0) & (up == ug)).sum(), ((ug == 0) & (up > 0)).sum()]
        ok = (tl.argmax(-1) == tg).numpy()
        t["all"][3:5] += [len(ok), ok.sum()]
    net.train()
    out = {k: {"head": round(v[1] / v[0], 4), "head_and_relation": round(v[2] / v[0], 4), "whole_tree": round(v[5] / t[k + "_n"][0], 4)}
           for k, v in t.items() if not k.endswith("_n") and k not in ("all", "unsaid") and not k.startswith("force ")}
    out["how_it_is_said"] = {k[6:]: {"found": round(v[1] / max(v[0], 1), 3), "right_when_said": round(v[1] / max(v[2], 1), 3), "n": int(v[0])}
                             for k, v in t.items() if k.startswith("force ")}
    u = t["unsaid"]
    out["implied_subjects"] = {"found": round(u[1] / max(u[0], 1), 3), "found_and_right_kind": round(u[2] / max(u[0], 1), 3),
                               "right_when_added": round(u[1] / max(u[1] + u[3], 1), 3)}
    out["tag_of_open_words"] = round(t["all"][4] / max(t["all"][3], 1), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--dev", nargs="*", default=[])
    ap.add_argument("--teach", nargs="*", default=[], help="LANG:FILE, one sentence a line: trees from the grammar file, where it places every word")
    ap.add_argument("--init", default="", help="go on from this checkpoint")
    ap.add_argument("--short", type=int, default=0, help="so many clauses of each file as short sentences of their own")
    ap.add_argument("--languages", nargs="*", default=[], help="only these of what is loaded")
    ap.add_argument("--others", type=int, default=0, help="at most this many sentences of each language that has a counted grammar")
    ap.add_argument("--limit", type=int, default=0, help="at most this many sentences per file")
    ap.add_argument("--dev-limit", type=int, default=0)
    ap.add_argument("--out", default="runs/trees")
    ap.add_argument("--cache", default="")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--other-orders", type=float, default=0.5, help="share of the sentences put into a made-up word order each time")
    ap.add_argument("--mixed", type=float, default=0.0, help="share of the made-up word orders that are of two languages in one sentence")
    ap.add_argument("--measure", type=float, default=3.0 if torch.cuda.is_available() else 0.0, help="minutes between two measurements on the dev files")
    ap.add_argument("--hidden", type=int, default=160)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--plain", action="store_true", help="a net that sees the form only, to tell what is possible (TreeNet)")
    ap.add_argument("--part", default="", help="K/N: leave out every N-th document from the K-th on; they can then be read as text it never saw (scripts/marked.py)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--score", default="")
    ap.add_argument("--grammar", default=None, help="score with the grammar file of another language")
    a = ap.parse_args()
    torch.manual_seed(0)
    usvs = _sense_space()
    dev = load(a.dev, a.dev_limit, a.cache and a.cache + ".dev")
    if a.score:
        enc = TreeEncoder.load(a.score, usvs)
        items = [Item(r, enc.points, enc.sub_id, enc.net.plain) for r in dev]
        print(json.dumps(score(enc.net, enc.points, len(enc.sub_id), items, a.grammar)))
        return
    parts = a.cache and Path(a.cache + ".parts")
    train = [] if parts and parts.exists() else load(a.train, a.limit, a.cache and a.cache + ".train", a.teach, a.short, a.part, a.others)
    if a.languages:
        train = [x for x in train if x[0] in a.languages]
    subs = Counter(s for _l, ws, *_ in (train or in_parts(parts)) for w in ws for o in w.options for s in o.subtypes)
    sub_id = {s: i for i, s in enumerate(sorted(s for s, n in subs.items() if n >= 20))}
    old = TreeEncoder.load(a.init, usvs) if a.init else None
    if old:
        sub_id = old.sub_id
    points = Points(usvs)
    t0, T = time.time(), []
    T += [Item(r, points, sub_id, a.plain) for r in ([] if train else in_parts(parts)) if not a.languages or r[0] in a.languages]
    random.Random(0).shuffle(train)
    while train:                            # one gives its place to the other: a small machine has not the room for both
        T.append(Item(train.pop(), points, sub_id, a.plain))
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    D = [Item(r, points, sub_id, a.plain) for r in dev]
    T = [it for it in T if len(it.dep)]
    del train, dev
    can = [whole(it) for it in T]
    print(f"{sum(can)} of {len(T)} sentences can be reordered", flush=True)
    config = old.meta.get("config", {}) if old else {"hidden": a.hidden, "layers": a.layers, "plain": a.plain}
    net = TreeNet(len(sub_id), len(usvs.axes), **config)
    with torch.no_grad():                       # an axis never met in training has no say
        seen = np.unique(np.concatenate(points.idx))
        off = torch.ones(len(usvs.axes), dtype=torch.bool)
        off[seen] = False
        net.meaning.weight[off] = 0.0
    if old:
        net.load_state_dict(old.net.state_dict())
    net.to(a.device)
    small, big = [p for n, p in net.named_parameters() if n != "meaning.weight"], [net.meaning.weight]
    opt = torch.optim.Adam(small, lr=a.lr, betas=(0.9, 0.95))
    opt2 = torch.optim.Adam(big, lr=a.lr / 2, betas=(0.9, 0.95))
    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(T)} training sentences, {sum(len(i.dep) for i in T)} words; {len(points.idx)} points, {len(seen)} axes in use; "
          f"parameters {sum(p.numel() for p in small) + len(seen) * net.meaning.weight.shape[1]}; ready in {time.time() - t0:.0f}s", flush=True)
    rng, best, t0, step = random.Random(0), 0.0, time.time(), 0
    net.train()
    measured = 0.0
    for ep in range(1, a.epochs + 1):
        bl, tot, stop = batches(T, a.batch, rng), 0.0, False
        for k, ids in enumerate(bl):
            step += 1
            left = max(1 - max((ep - 1 + k / len(bl)) / a.epochs, (time.time() - t0) / 60 / a.minutes), 0.0)
            for o, base in ((opt, a.lr), (opt2, a.lr / 2)):
                o.param_groups[0]["lr"] = base * min(1.0, step / 200) * max(left, 0.02)
            loss = loss_of(net, points, len(sub_id), [OtherOrder(T[i], rng, rng.random() < a.mixed) if can[i] and rng.random() < a.other_orders else T[i] for i in ids])
            opt.zero_grad()
            opt2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(small, 5.0)
            opt.step()
            opt2.step()
            tot += float(loss.detach())
            if left <= 0:
                stop = True
                break
        if not stop and ep < a.epochs and time.time() - measured < 60 * a.measure:
            continue                    # measuring is slow beside a GPU
        measured = time.time()
        there = copy.deepcopy(net).cpu()        # measured, and kept, from a copy
        s = score(there, points, len(sub_id), D)
        m = float(np.mean([v["head_and_relation"] for v in s.values() if isinstance(v, dict) and "head_and_relation" in v]))
        print(f"epoch {ep} {(time.time() - t0) / 60:.1f} min loss {tot / (k + 1):.3f} {json.dumps(s)}", flush=True)
        if m > best:
            best = m
            enc = TreeEncoder(there, sub_id, usvs, {"config": config, "dev": s, "args": vars(a), "epoch": ep})
            enc.save(out / "best.pt")
            net.train()
        if stop:
            break


if __name__ == "__main__":
    main()
