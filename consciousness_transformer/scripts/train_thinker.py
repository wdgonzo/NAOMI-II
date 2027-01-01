"""Train the mind that writes (naomi.thinker) on practice conversations (scripts/talks.py): it is shown a conversation and the tree of the right reply.

  python scripts/train_thinker.py --pack FILE --pairs 40000               reads everything and makes it numbers; no GPU
  python scripts/train_thinker.py --pack FILE --out runs/X --minutes 25   learns from it; the data lies on the GPU
  python scripts/train_thinker.py --talk runs/X/best.pt "Anna is in the cave." "Where is she?"

Kept apart: a quarter of all names, things and places (``new``), always asked in pairs that differ in one thing; both must be right."""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import random
import sys
import time
import warnings
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

from naomi.mind import REL_ID, RELATIONS  # noqa: E402
from naomi.thinker import AHEAD, ASKED, END, MEANT, NAMED, SECOND, STORED, TOLD, Batch, Space, Thinker  # noqa: E402
from naomi.trees import TAG_ID, TAGS  # noqa: E402

FOLDS = "DESCRIPTION"                           # what only says what a thing is like goes into one point with it
DEGREE = "SPECIFICATION"       # how "more" hangs on "taller"
FORCE = "MODIFICATION"          # how what a clause does (asks, orders) hangs on it
_READER = None


def read(text: str) -> list:
    """[Tree], one a sentence."""
    return [t for t, _other in read_both(text)]


LIKELY = 0.05                   # the other way to take a sentence is worth a look from here on. Of 338 sentences with words that are other words too the first was right in 293, and this one in 32 more (the ledger, 2027-01-01)


def another_word(a, b) -> bool:
    """Whether the tree ``b`` takes a word of ``a`` that means something of its own for another word, and not only hangs it elsewhere"""
    from naomi.tree import walk
    from naomi.types import KIND_NAME
    from naomi.reader import FN_PREFIX
    x, y = ({m.token_index: m for n, _d, _p in walk(t.root) for m in (n, *n.folded) if m.implied is None} for t in (a, b))
    own = (lambda n: n.kind == KIND_NAME or any(not s.startswith(FN_PREFIX) for s in n.senses))
    return any(i in y and n.pos != y[i].pos and n.senses != y[i].senses and own(y[i]) and (own(n) or y[i].kind == KIND_NAME) for i, n in x.items())


def read_both(text: str) -> list:
    """[(Tree, the next likeliest way to take the sentence or None)], one a sentence."""
    global _READER
    if _READER is None:
        from naomi.reader import Reader
        torch.set_num_threads(1)
        _READER = Reader()
    from nsm_ct.corpus_text import _split_raw_sentences
    got = [_READER.read(x) for x in _split_raw_sentences(text, "en")]
    _READER._cache.clear()
    out = [(r.tree, next((t for t, p in r.others or () if p >= LIKELY and another_word(r.tree, t)), None)) for r in got if r.tree is not None]
    for t, other in out:
        if other is not None:
            t.other, other.second = other, True
    return out


class Numbers:
    """Trees -> rows of points and links. ``names``: what is known of a name (data/names.json)."""

    def __init__(self):
        from naomi.reader import _sense_space
        self.usvs, self.points, self.at, self.names_only = _sense_space(), [{}], {}, [True]
        self.names = json.loads((ROOT / "data" / "names.json").read_text(encoding="utf-8"))["names"]
        from naomi.words import GIVEN
        self.known, self.below, self.often, self.opposites = {}, {}, GIVEN.of("en").in_text(), True

    def row(self, key, make) -> int:
        if key not in self.at:
            p = make()
            same = (key[0] == "name", tuple(sorted((a, round(v, 4)) for a, v in p.items())))       # two words for one meaning are one point
            if p and same not in self.at:
                self.at[same] = len(self.points)
                self.points.append(p), self.names_only.append(key[0] == "name")
            self.at[key] = self.at[same] if p else 0
        return self.at[key]

    def point(self, n) -> int:
        """The usual meaning of a word in its form. (Choosing among its meanings is not in this first small mind.)"""
        from naomi.memory import usual
        from naomi.types import KIND_NAME
        ax = self.usvs._axis_index
        if n.kind == KIND_NAME:
            return self.row(("name", n.lemma), lambda: {ax[d]: v for d, v in (self.names.get(n.lemma) or next((self.names[x] for x in n.lemma.split() if x in self.names), {})).items()})        # of "marie curie" what is known of "marie"
        best = n.senses[int(np.argmax(usual(n.lemma, tuple(n.senses))))] if n.senses else None

        def make():
            told = self.usvs.sparse(best) if best else None         # none: nobody has said yet what the word means
            p = {int(a): float(v) for a, v in zip(*told)} if told else {}
            for d, v in n.form.items():
                p[ax[d]] = p.get(ax[d], 0.0) + v
            return p
        return self.row((best, tuple(sorted(n.form.items()))), make)

    def mixed(self, n) -> int:
        """The point between all meanings that the word has as this part of speech, by how usual each is."""
        from naomi.memory import usual
        from naomi.types import KIND_NAME
        if n.kind == KIND_NAME or len(n.senses) < 2:
            return self.point(n)

        def make():
            p, ax = defaultdict(float), self.usvs._axis_index
            for q, s in zip(usual(n.lemma, tuple(n.senses)), n.senses):
                for a, v in zip(*(self.usvs.sparse(s) or ((), ()))):
                    p[int(a)] += q * float(v)
            for d, v in n.form.items():
                p[ax[d]] += v
            return dict(p)
        return self.row(("mix", n.lemma, tuple(n.senses), tuple(sorted(n.form.items()))), make)

    def narrower(self, n) -> list:
        """Meanings that a word's usual one holds within it and that people have a word for: to tiptoe is to go."""
        from nltk.corpus import wordnet as wn
        from naomi.blend import sayable
        from naomi.memory import usual
        best = n.senses[int(np.argmax(usual(n.lemma, tuple(n.senses))))]
        if best not in self.below:
            said = sayable("en").called
            self.below[best] = [] if best.startswith("fn.") else sorted(x for x in {h.name() for h in wn.synset(best).closure(lambda y: y.hyponyms())}
                                                                        if x in said and max(self.often.get(w, 0) for w, _t, _n in said[x]) > 0)
        return self.below[best]

    def told_otherwise(self, tree, rng, beside):
        """The same told with a narrower verb, or with a word beside it that changes nothing. Meaning is what makes it the same, so it is practised by meaning."""
        from naomi.reader import make_node
        from naomi.tree import copy_tree, walk
        t = copy_tree(tree)
        for n, _d, _p in list(walk(t.root)):
            if n.pos == "VERB" and n.senses and rng.random() < 0.35:
                k = self.narrower(n)
                if k:
                    n.senses = [rng.choice(k)]
        if t.root.pos == "VERB" and rng.random() < 0.2:
            t.root.children.append(make_node("SPECIFICATION", rng.choice(beside), 900, "ADV", None, [], "en", strict_pos=True))
        return t

    def fold(self, rows) -> int:
        def make():
            p = defaultdict(float)
            for r in rows:
                for a, v in self.points[r].items():
                    p[a] += v
            return dict(p)
        return rows[0] if len(rows) == 1 else self.row(tuple(sorted(rows)), make)

    def stored(self, sense: str) -> list:
        """What the wordnet has stored of a meaning, as statements like any other: [[(point, relation, what it hangs on)]]. "A bee is an insect, an animal, ...";
        "the opposite of hot is cold". Only what people have a usual word for."""
        from nltk.corpus import wordnet as wn
        from naomi.blend import sayable
        if sense not in self.known:
            said, s, one = sayable("en").called, wn.synset(sense), (lambda x: self.row((x, ()), lambda: {int(a): float(v) for a, v in zip(*(self.usvs.sparse(x) or ((), ())))}))
            seen, out = self.often, []
            usual = (lambda x: x in said and max(seen.get(w, 0) for w, _t, _n in said[x]) > 0)
            up = [x.name() for x in s.closure(lambda y: y.hypernyms()) if usual(x.name())]
            if up:
                out.append([(one("fn.en.is.1"), REL_ID["ROOT"], -1), (one(sense), REL_ID["SUBJECT"], 0), *((one(x), REL_ID["OBJECT"], 0) for x in up)])
            for x in {a.synset().name() for l in s.lemmas() for a in l.antonyms()} if self.opposites else ():
                if usual(x):
                    out.append([(one("fn.en.is.1"), REL_ID["ROOT"], -1), (one(x), REL_ID["OBJECT"], 0), (one("antonym.n.01"), REL_ID["SUBJECT"], 0), (one(sense), REL_ID["PREPOSITION"], 2)])
            self.known[sense] = out
        return self.known[sense]

    def talk(self, trees, reply=None) -> dict:
        """``trees``: what was said, the question last."""
        from naomi.tree import walk
        from naomi.types import KIND_NAME
        from naomi.words import is_open
        who, out = {}, defaultdict(list)
        single = (lambda n: n.kind == KIND_NAME or is_open(n.senses))
        from naomi.memory import usual
        told, asked = [], [n for n, _d, _p in walk(trees[-1].root) if n.kind != KIND_NAME and n.senses and not is_open(n.senses)]
        for n in asked:                         # what is stored of the words that are asked about comes to mind
            best = n.senses[int(np.argmax(usual(n.lemma, tuple(n.senses))))]
            if best.split(".")[1] in "nas" and not best.startswith("fn."):
                told += self.stored(best)
        for t, fact in enumerate(told):
            first = len(out["row"])
            for row, rel, up in fact:
                out["row"].append(row), out["mix"].append(row), out["who"].append(-1), out["rel"].append(rel), out["up"].append(first + up if up >= 0 else -1), out["turn"].append(t), out["source"].append(STORED)
        for t, tree in enumerate(trees, len(told)):
            at = {}
            for n, _d, p in walk(tree.root):
                at[id(n)] = len(out["row"])
                out["row"].append(self.point(n)), out["mix"].append(self.mixed(n))
                out["who"].append(who.setdefault(n.lemma, len(who)) if single(n) else -1)
                out["rel"].append(REL_ID.get(n.rel, 0)), out["up"].append(at[id(p)] if p is not None else -1)
                out["turn"].append(t), out["source"].append(ASKED if tree is trees[-1] else SECOND if tree.second else TOLD)
        if reply is not None:
            spoken_from = (lambda n: [n] if n.implied is None else [x for c in n.children for x in spoken_from(c)])        # "(I feel) hello": only what is said
            line, at = [(n, -1) for t in reply for n in spoken_from(t.root)], 0
            while at < len(line):               # what others hang on comes first
                n, up = line[at]
                rows, below = [self.point(n)], []
                for c in n.children:
                    if c.implied is not None and c.rel not in (FORCE, DEGREE):          # that it asks is part of what is said, and "more" of "taller"
                        continue
                    if c.rel == FOLDS and n.pos == "NOUN" and not c.children and not single(c) and not single(n):
                        rows.append(self.point(c))
                    else:
                        below.append(c)
                if single(n) and n.lemma not in who:
                    return None                 # somebody nobody spoke of
                out["say_kind"].append(NAMED if single(n) else MEANT)
                out["say_row"].append(rows[0] if single(n) else self.fold(rows)), out["say_who"].append(who[n.lemma] if single(n) else -1)
                out["say_rel"].append(REL_ID.get(n.rel, 0)), out["say_up"].append(up), out["say_tag"].append(TAG_ID.get(n.pos, TAG_ID["X"]))
                line += [(c, at) for c in below]
                at += 1
            for k, v in (("say_kind", END), ("say_row", 0), ("say_who", -1), ("say_rel", 0), ("say_up", -1), ("say_tag", 0)):
                out[k].append(v)
        return dict(out)


EMPTY = dict(row=0, mix=0, who=-1, rel=0, up=-1, turn=-1, source=0, say_kind=-1, say_row=0, say_who=-1, say_rel=0, say_up=-1, say_tag=0)


def together(talks, n=None, k=None) -> dict:
    n, k = n or max(len(t["row"]) for t in talks), k or max(len(t.get("say_kind", ())) for t in talks)
    return {f: np.array([list(t[f]) + [e] * ((k if f.startswith("say") else n) - len(t[f])) for t in talks], dtype=np.int16) for f, e in EMPTY.items() if f in talks[0]}


def make_pack(path: str, pairs: int, helpers: int) -> None:
    from worlds import Read, Worlds, text_of
    t0, sets = time.time(), {}
    for name, part, said, n, seed in (("train", "train", "train", pairs, 1), ("seen", "train", "train", 600, 2), ("new", "new", "train", 1100, 3), ("new phrasing", "new", "new", 1100, 4)):
        w, rng = Worlds(part, phrasing=said), random.Random(seed)
        sets[name] = [w.pair(rng) for _ in range(n)]
    full = (lambda t: " ".join(map(text_of, (*t.said, t.asked))))
    known = {full(t) for p in sets["train"] for t in p}
    sets["seen"] = [p for p in sets["seen"] if not any(full(t) in known for t in p)]
    todo = sorted({text_of(Read.shape(s)[0]) for ps in sets.values() for p in ps for t in p for s in (*t.said, t.asked, t.reply)})
    print(f"{ {k: len(v) for k, v in sets.items()} } pairs, {len(todo)} sentences to read", flush=True)
    kept = Path(path + ".read")                 # what was read once
    trees = pickle.load(gzip.open(kept, "rb")) if kept.exists() else {}
    more = [s for s in todo if s not in trees]
    with Pool(helpers) as pool:
        for k, (s, t) in enumerate(zip(more, pool.imap(read, more, chunksize=50)), 1):
            trees[s] = t
            if k % 3000 == 0 or k == len(more):
                with gzip.open(f"{kept}.new", "wb", compresslevel=1) as f:
                    pickle.dump(trees, f, protocol=5)
                Path(f"{kept}.new").replace(kept)               # whole or not at all
                print(f"{k} of {len(more)} read, {time.time() - t0:.0f}s", flush=True)
    from worlds import data
    num, out, reads, words, rng = Numbers(), {}, Read(trees), data(), random.Random(5)
    for name, ps in sets.items():
        out[name] = []
        for p in ps:
            seed, got = rng.random(), []
            for t in p:
                r, told = random.Random(seed), []           # told in the same other way in both of a pair
                for s in t.said:
                    told += [num.told_otherwise(x, r, words["beside"]) if s.key in words["narrower"] and name == "train" else x for x in reads(s)]
                got.append(num.talk([*told, *reads(t.asked)], reads(t.reply)))
            if all(got):
                out[name].append((p, got))
    # the points of single words first: only those are ever in view
    every = [t for v in out.values() for _p, g in v for t in g]
    single = sorted({r for t in every for k in ("row", "mix") for r in t[k]} | {0})
    order = single + sorted(set(range(len(num.points))) - set(single))
    new = np.empty(len(order), dtype=np.int64)
    new[order] = np.arange(len(order))
    for t in every:
        for k in ("row", "mix", "say_row"):
            t[k] = new[t[k]].tolist()
    df = np.bincount(num.usvs.sense_axis_idx, minlength=len(num.usvs.axes)).astype(np.float64)
    usual = np.log((len(num.usvs.sense_ids) + 1.0) / (df + 1.0)).astype(np.float32)
    by = defaultdict(list)                      # of about the same length together
    for _p, g in out["train"]:
        for t in g:
            by[-(-len(t["row"]) // 12) * 12, -(-len(t["say_kind"]) // 6) * 6].append(t)
    pack = {"train": {k: together(v, *k) for k, v in by.items()}, "points": [num.points[i] for i in order], "usual": usual, "meant": ~np.array(num.names_only)[order], "single": len(single),
            **{k: {"numbers": together([t for _p, g in out[k] for t in g]), "talks": [(t.kind, " ".join(map(text_of, t.said)), text_of(t.asked), text_of(t.reply)) for p, _g in out[k] for t in p]} for k in out if k != "train"}}
    with gzip.open(path, "wb", compresslevel=3) as f:
        pickle.dump(pack, f, protocol=4)
    print(f"{ {k: len(v) for k, v in out.items()} } pairs kept, {len(num.points)} points ({len(single)} single), longest {max(k[0] for k in by)} words; {time.time() - t0:.0f}s", flush=True)


def kinds_of(axes) -> tuple:
    """(kind of every dimension, which row stands for it, how many kinds have no rows of their own): a kind with few dimensions has a row for each, of the others it is only told how much there is."""
    names = [a.split(":")[0] if ":" in a else "" for a in axes]
    many = Counter(names)
    order = sorted(many, key=lambda k: (many[k] > FEW, k))
    small = [i for i, k in enumerate(names) if many[k] <= FEW]
    row, wide = {i: n for n, i in enumerate(small)}, [k for k in order if many[k] > FEW]
    return np.array([order.index(k) for k in names]), [row[i] if i in row else len(small) + wide.index(k) for i, k in enumerate(names)], len(wide)


FEW = 100                       # so many dimensions of one kind can each have a row


def with_sayings(pack: dict, least: int = 5) -> dict:
    """What replies say that nobody has said before ("yes", "I don't know") comes to mind from storage in every talk, as single nodes, counted from the practice."""
    met, points = Counter(), pack["points"]
    few = lambda a: pack["kind"][a] < pack["kinds"]
    for d in pack["train"].values():
        for kinds, says, rows in zip(d["say_kind"].tolist(), d["say_row"].tolist(), d["row"].tolist()):
            view = {a for r in set(rows) for a in points[r]}
            met.update(r for k, r in zip(kinds, says) if k == MEANT and any(not few(a) and a not in view for a in points[r]))
    return sayings_added(pack, [r for r, n in met.most_common() if n >= least])


def sayings_added(pack: dict, rows: list) -> dict:
    order = list(range(pack["single"])) + [r for r in rows if r >= pack["single"]]
    order += [r for r in range(pack["single"], len(pack["points"])) if r not in set(order)]
    new = np.empty(len(order), dtype=np.int16)
    new[order] = np.arange(len(order))
    pack["single"] += sum(r >= pack["single"] for r in rows)
    pack["points"], pack["meant"], said = [pack["points"][r] for r in order], pack["meant"][order], new[rows]
    for d in [*pack["train"].values(), *(pack[k]["numbers"] for k in ("seen", "new", "new phrasing") if k in pack)]:
        for k in ("row", "mix", "say_row"):
            d[k] = new[d[k]]
        n, S = len(d["row"]), len(rows)
        for k, v in (("row", said), ("mix", said), ("who", -1), ("rel", 0), ("up", -1), ("turn", np.arange(S) + FROM), ("source", STORED)):
            d[k] = np.concatenate([d[k], np.broadcast_to(np.asarray(v, dtype=np.int16), (n, S))], 1)
    pack["sayings"] = [pack["points"][r] for r in said]
    return pack


FROM = 500                      # the numbers of the sayings, beyond those of all sentences


def batch(d: dict, ids=slice(None)) -> Batch:
    return Batch(**{k: v[ids].long() for k, v in d.items() if k != "need"})


@torch.no_grad()
def score(net, d, space, steps, write=True, size=100):
    net.eval()
    n, right, sure = len(d["row"]), [], []
    for lo in range(0, n, size):
        _l, r, more = net.learn(batch(d, slice(lo, lo + size)), space, steps, write)
        right.append(r), sure.append(more["ready"] > 0)
    net.train()
    r, u = torch.cat(right), torch.cat(sure)
    return {"right": round(float(r.float().mean()), 3), "both": round(float((r[::2] & r[1::2]).float().mean()), 3), "knows": round(float((r == u).float().mean()), 3)}, r


@torch.no_grad()
def alone(net, d, space, budget=64, size=100):
    """As it is used: each talk is thought about until it says that it is ready. -> (right, steps taken, -1 if it never was)"""
    net.eval()
    rights, steps = [], []
    for lo in range(0, len(d["row"]), size):
        b = batch(d, slice(lo, lo + size))
        begun, m, B = net.begin(b, space), None, len(b.row)
        right, took = torch.zeros(B, dtype=torch.bool, device=b.row.device), torch.full((B,), -1, device=b.row.device)
        best, good, expected = torch.full((B,), -1e9, device=b.row.device), right.clone(), []
        for t in range(budget + 1):
            m = net.look(b, begun, m)
            now, later = net.sure(m).unbind(-1)
            up = (now > best) & (took < 0)
            if up.any():
                _e, r, _m = net.loss(net.reply(b, begun, m), b, space, begun)
                best, good = torch.where(up, now, best), torch.where(up, r, good)
            expected.append(later)
            done = ((now >= later) | ((now < expected[t - AHEAD]) if t >= AHEAD else False)) & (took < 0)
            right, took = torch.where(done, good, right), torch.where(done, t, took)
            if (took >= 0).all():
                break
            m = net.step(b, begun, m)
        rights.append(right), steps.append(took)
    return torch.cat(rights), torch.cat(steps)


def by_kind(r, talks):
    got = defaultdict(list)
    for x, t in zip(r.tolist(), talks):
        got[t[0]].append(x)
    return {k: round(sum(v) / len(v), 2) for k, v in sorted(got.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=""), ap.add_argument("--pairs", type=int, default=0, help="make FILE of so many pairs; nothing is trained"), ap.add_argument("--helpers", type=int, default=2)
    ap.add_argument("--out", default="runs/thinker"), ap.add_argument("--minutes", type=float, default=25), ap.add_argument("--updates", type=int, default=0, help="stop after so many")
    ap.add_argument("--width", type=int, default=128), ap.add_argument("--layers", type=int, default=3), ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--think", type=int, default=6, help="while learning it thinks for up to so many steps, a new number each time"), ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--whole", action="store_true", help="numbers of full size on the GPU too")
    ap.add_argument("--direct", action="store_true", help="no table that translates every dimension: they are compared as they are")
    ap.add_argument("--read", choices=("all", "own", "down"), default="all", help="what a word sees while what was said is read")
    ap.add_argument("--hands", type=int, default=1, help="nodes that it writes in one step")
    ap.add_argument("--no-write", action="store_true", help="control: it may not write its thoughts down")
    ap.add_argument("--every", type=float, default=2.0, help="minutes between readings"), ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"), ap.add_argument("--talk", nargs="*", default=[])
    a = ap.parse_args()
    if a.pairs:
        return make_pack(a.pack, a.pairs, a.helpers)
    if a.talk:
        return talk(a.talk[0], a.talk[1:])
    torch.manual_seed(0)
    dev, t0 = a.device, time.time()
    with gzip.open(a.pack, "rb") as f:
        pack = pickle.load(f)
    kind, rows, wide = np.array(pack["kind"]) if "kind" in pack else None, None, 0
    if a.direct:
        from naomi.reader import _sense_space
        kind, rows, wide = kinds_of(_sense_space().axes)
        pack.update(kind=kind, kinds=int(kind.max()) + 1 - wide)
        pack = with_sayings(pack)
        print(f"{len(pack['sayings'])} sayings; rows for {max(rows) + 1 - wide} dimensions of {len(kind)}", flush=True)
    space = Space.of(pack["points"], pack["usual"], pack["meant"], dev, pack["single"], kind if a.direct else None)
    to = (lambda d: {k: torch.from_numpy(v).to(dev) for k, v in d.items()})
    train, tests = {k: to(v) for k, v in pack["train"].items()}, {k: to(pack[k]["numbers"]) for k in ("seen", "new", "new phrasing") if k in pack}
    net = Thinker(len(pack["usual"]), len(TAGS), a.width, layers=a.layers, hands=a.hands, read=a.read, **(dict(rows=rows, kinds=int(kind.max()) + 1, wide=wide) if a.direct else {})).to(dev)
    met = torch.zeros(len(pack["usual"]), dtype=torch.bool, device=dev)
    for d in train.values():
        for k in ("row", "mix", "say_row"):
            met[space.at[torch.isin(space.row, d[k].unique().long())]] = True
    with torch.no_grad():
        if not a.direct:
            net.point[~met] = 0.0               # dimensions never met say nothing
    if dev != "cpu" and not a.whole:
        net.half = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    fp16 = torch.amp.GradScaler("cuda", enabled=dev != "cpu", init_scale=65536.0 if net.half == torch.float16 else 1.0, growth_interval=200 if net.half == torch.float16 else 10 ** 9)        # a batch that overflows is left out; soon after all is as before
    opt = torch.optim.AdamW([{"params": [p for n, p in net.named_parameters() if n not in ("point", "out")], "weight_decay": 0.01}, {"params": [net.point, net.out], "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    keys, rng = list(train), random.Random(0)
    weight = [len(train[k]["row"]) for k in keys]
    print(f"{sum(weight)} talks, {len(pack['points'])} points; thinking weights {sum(p.numel() for n, p in net.named_parameters() if n not in ('point', 'out'))}; ready after {time.time() - t0:.0f}s", flush=True)
    t0, last, n, best, worse, tot, since = time.time(), time.time(), 0, -1.0, 0, torch.zeros((), device=dev), 0
    odd, live = torch.zeros((), device=dev), [p.data for p in net.parameters()]
    calm = [p.clone() for p in live]

    def swap():
        for p, q in zip(live, calm):
            was = p.clone()
            p.copy_(q), q.copy_(was)
    while True:
        k = rng.choices(keys, weight)[0]
        d = train[k]
        size = max(8, min(a.batch, int(a.batch * (48 / k[0]) ** 2)))       # long ones fewer at once
        ids = torch.randint(len(d["row"]), (size,), device=dev)
        done = max((time.time() - t0) / 60 / a.minutes, n / a.updates if a.updates else 0)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, (n + 1) / 300) * max(0.03, 1 - done)
        few = min(rng.randint(0, a.think), rng.randint(0, 2 * a.think))         # none at all as well: it has to learn when that is too few
        loss, _r, _m = net.learn(batch(d, ids), space, few, not a.no_write, on=0 if a.no_write else rng.randint(1, AHEAD))
        opt.zero_grad(set_to_none=True)
        fp16.scale(loss).backward()
        fp16.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        fp16.step(opt), fp16.update()
        torch._foreach_lerp_(calm, live, max(1e-3, 1 / (n + 2)))              # their average over the last thousand updates or so: that is what is scored and kept
        n, since, tot, odd = n + 1, since + 1, tot + loss.detach().nan_to_num(0.0, 0.0, 0.0), odd + ~torch.isfinite(loss.detach())
        if done >= 1 or (time.time() - last) / 60 >= a.every:
            swap()
            s = {k: score(net, v, space, a.think, not a.no_write)[0] for k, v in tests.items()}
            print(f"update {n} {(time.time() - t0) / 60:.1f} min loss {float(tot) / since:.3f} left out {int(odd)} scale {fp16.get_scale():.0f} " + json.dumps(s), flush=True)
            tot, since, last = torch.zeros((), device=dev), 0, time.time()
            better = s["new"]["both"] + s.get("new phrasing", s["new"])["both"] + 0.1 * s["seen"]["both"]
            worse = 0 if better > best else worse + 1
            if better > best:
                best = better
                torch.save({"config": net.config, "state": {k: v.half().cpu() for k, v in net.state_dict().items()}, "args": vars(a), "score": s, "sayings": pack.get("sayings", [])}, out / "best.pt")
            swap()
            if done >= 1 or worse >= a.patience:
                break
    net.load_state_dict({k: v.float() for k, v in torch.load(out / "best.pt", map_location=dev, weights_only=False)["state"].items()})
    end = {}
    for name, d in tests.items():
        for how, kw in (("as it is", {}), ("nothing written", {"write": False})):
            s, r = score(net, d, space, a.think, **kw)
            end[f"{name}, {how}"] = {**s, "kinds": by_kind(r, pack[name]["talks"])}
        r, took = alone(net, d, space)
        end[f"{name}, by itself"] = {"right": round(float(r.float().mean()), 3), "both": round(float((r[::2] & r[1::2]).float().mean()), 3), "never ready": round(float((took < 0).float().mean()), 3),
                                     "steps": by_kind(took, pack[name]["talks"])}
        end[f"{name}, by steps"] = {t: score(net, d, space, t)[0]["both"] for t in (1, 2, 4, 8, 12)}
    print("end", json.dumps(end), f"{'time is up' if done >= 1 else 'no better any more'}", flush=True)
    (out / "score.json").write_text(json.dumps(end, indent=1))


def load(path) -> Thinker:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = Thinker(len(ck["state"]["point"]), **ck["config"])
    net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    return net.eval()


_DECODER = None


def spoken(nodes, net, b, points, usvs, called, heard=None) -> str:
    """What it made, as trees, said by the decoder. ``called``: the names, by the number that they have in the conversation."""
    from naomi.decoder import Decoder
    from naomi.types import KIND_NAME, KIND_WORD, REL_ROOT, Node, Tree
    global _DECODER
    if _DECODER is None:
        _DECODER = Decoder.load(str(ROOT / "runs" / "decoder_2026-12-25" / "best.pt"))
    made, tops = [], []
    for i, n in enumerate(nodes):
        rel, tag = RELATIONS[n["rel"] - 1] if n["rel"] else REL_ROOT, TAGS[n["tag"]]
        if n["kind"] == NAMED:
            w = called[int(b.who[0][n["who"]])]
            made.append(Node(rel, w, i, w, tag, KIND_NAME))
        else:
            made.append(Node(rel, "", i, "", tag, KIND_WORD, point={usvs.axes[a]: v for a, v in net.point_of(n, b, points).items()}))
        (made[n["up"]].children if n["up"] >= 0 else tops).append(made[-1])
    return ". ".join(_DECODER.say(Tree("", t), "en", heard=heard)[0].text for t in tops)


class Conversation:
    """Told things and asked things; what it says is made by the mind and said by the decoder."""

    def __init__(self, path, num: "Numbers" = None):
        self.net, self.num, self.trees = load(path), num or Numbers(), []
        df = np.bincount(self.num.usvs.sense_axis_idx, minlength=len(self.num.usvs.axes)).astype(np.float64)
        self.usual = np.log((len(self.num.usvs.sense_ids) + 1.0) / (df + 1.0)).astype(np.float32)

    def hear(self, text: str) -> None:
        self.trees += read(text)

    def heard(self) -> dict:
        """The words of this conversation by what they mean, the last one for each: it is said with them again."""
        from naomi.memory import usual
        from naomi.tree import walk
        return {(n.senses[int(np.argmax(usual(n.lemma, tuple(n.senses))))], n.pos): n.lemma for t in self.trees for n, _d, _p in walk(t.root) if n.senses and n.implied is None}

    def answer(self, budget: int = 1000):
        """(what it says, or None if time was up; steps; [(word that it said a node with, the words in view that this was made of)])"""
        from naomi.tree import walk
        from naomi.types import KIND_NAME
        from naomi.words import is_open
        if not self.trees:
            return None, 0, []
        t = self.num.talk(self.trees)
        names = list(dict.fromkeys(n.lemma for tr in self.trees for n, _d, _p in walk(tr.root) if n.kind == KIND_NAME or is_open(n.senses)))        # numbered as ``Numbers.talk`` does
        space = Space.of(self.num.points, self.usual, ~np.array(self.num.names_only))
        b = Batch(**{k: torch.from_numpy(v).long() for k, v in together([t]).items()})
        nodes, steps = self.net.answer(b, space, budget)
        if nodes is None:
            return None, steps, []
        words = [""] * (len(t["row"]) - sum(1 for tr in self.trees for _ in walk(tr.root))) + [n.token for tr in self.trees for n, _d, _p in walk(tr.root)]
        rests = [[words[i] or "(stored)" for i in n["of"].topk(min(3, len(words))).indices.tolist() if n["of"][i] > 0.3] if n["kind"] == MEANT else [words[n["who"]]] for n in nodes]
        return spoken(nodes, self.net, b, self.num.points, self.num.usvs, names, self.heard()), steps, rests


def talk(path, said):
    c = Conversation(path)
    for s in said:
        c.hear(s)
    text, steps, rests = c.answer()
    print(" ".join(said), "->", "(time was up)" if text is None else text, f"({steps} steps)", rests)


if __name__ == "__main__":
    main()
