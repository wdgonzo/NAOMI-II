"""Practice conversations (scripts/worlds.py) for the mind that builds a draft (naomi.builder): it has to say the whole reply, every word of it, each hanging on the right one.

  python scripts/replies.py --show 12                  conversations, the right reply and one way of building it
  python scripts/replies.py --pack FILE --pairs N      makes them numbers (as scripts/steps.py does for puzzles); nothing is trained

The way that is shown at first is always of one sort: take the question over as a draft, look at what was told, correct what is not so, take away what does not belong, put in what is missing, say it. It is worked out from the right
reply by comparing trees (``Way``); no word and no kind of question has a rule here. What nobody has said ("yes", "she", "know") has to come from storage: the words that the practice replies need beside those of the conversation, counted."""
from __future__ import annotations

import argparse
import gzip
import heapq
import pickle
import random
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from train_thinker import DEGREE, FORCE, FROM, Numbers, read, together
from naomi.builder import ADD, DONE, DOWN, DROP, FILL, JUMP, SAY, TAKE, TOP, UP, WORK
from naomi.mind import REL_ID
from naomi.thinker import ASKED, STORED

SOMEBODY = 10 ** 6                              # below this a number says who, from here on which point
SHORT = ("WORK", "SAY", "UP", "DOWN", "JUMP", "TAKE", "FILL", "DONE", "FAIL", "", "ADD", "DROP")


class Way:
    """One way of building ``want`` [(what it says, relation, what it hangs on)] from what is in memory. After it ``deeds`` is None if something in it is nowhere to be had."""

    def __init__(self, t: dict, want: list):
        self.says = [w if w >= 0 else SOMEBODY + r for w, r in zip(t["who"], t["row"])]
        self.rel, self.up, self.turn, self.source, self.want = t["rel"], t["up"], t["turn"], t["source"], want
        self.under, self.parts, self.where = defaultdict(list), defaultdict(list), defaultdict(list)
        for i, u in enumerate(self.up):
            self.under[u].append(i)
            self.where[self.says[i]].append(i)
        for i, (_s, _r, u) in enumerate(want):
            self.parts[u].append(i)
        self.asked = {i for i, s in enumerate(self.source) if s == ASKED}
        self.start = next(i for i in range(len(self.up)) if i in self.asked and self.up[i] < 0)
        self.alone = {i for i, n in enumerate(self.turn) if n >= FROM}              # single words from storage
        self.deeds, self.draft, self.hand = [], {0: [None, -1, TOP]}, -1
        self.near()
        try:
            self.go()
        except LookupError:
            self.deeds = None

    # ---- how to get there: along what hangs on what, and from one mention of something to another; through what is mentioned everywhere ("the") only if there is no other way
    def near(self):
        far, self.came = {i: 0 for i in self.asked}, {}
        todo = [(0, i) for i in self.asked]
        while todo:
            d, i = heapq.heappop(todo)
            if d > far[i]:
                continue
            steps = [(1, j) for j in self.under[i]] + ([(1, self.up[i])] if self.up[i] >= 0 else [])
            steps += [(1 + len(self.where[self.says[i]]), j) for j in self.where[self.says[i]] if j != i and j not in self.alone]
            for c, j in steps:
                if d + c < far.get(j, 1e9):
                    far[j], self.came[j] = d + c, i
                    heapq.heappush(todo, (d + c, j))
        self.far = far

    def walk(self, to: int):
        way = [to]
        while way[-1] in self.came and to not in self.alone:
            way.append(self.came[way[-1]])
        way = way[::-1]
        if len(way) == 1 or to in self.asked:
            return self.do(JUMP, to)
        i = max(k for k, x in enumerate(way) if x in self.asked)                    # begins at something that the question speaks of
        first = True
        for a, b in zip(way[i:], way[i + 1:]):
            linked = self.up[a] == b or self.up[b] == a
            if linked and first:
                self.do(JUMP, a)
            self.do(*((UP, -1) if self.up[a] == b else (DOWN, b) if self.up[b] == a else (JUMP, b)))
            first = False

    # ---- the draft, as naomi.builder.act does it
    def do(self, deed, to=-1):
        self.deeds.append((deed, to))
        if deed == WORK:
            self.hand = to
        elif deed in (JUMP, UP, DOWN):
            self.at = self.up[self.at] if deed == UP else to
        elif deed == ADD:
            new = self.free()
            self.draft[new] = [None, self.hand, to]
            self.hand = new
        elif deed in (FILL, TAKE, DROP):
            for i in self.hanging(self.hand)[deed != DROP:]:
                del self.draft[i]
            if deed != DROP:
                self.draft[self.hand][0] = self.at
            if deed == TAKE:
                place = {self.at: self.hand}
                rest = sorted(self.tree(self.at)[1:])
                for i in rest:
                    place[i] = self.free()
                    self.draft[place[i]] = [i, None, self.rel[i]]
                for i in rest:
                    self.draft[place[i]][1] = place[self.up[i]]
        if deed in (DONE, DROP):
            self.hand = -1
        if deed == WORK or deed == ADD and self.draft[self.hand][1] < 0:
            self.at = self.start

    def free(self):
        return next(i for i in range(len(self.draft) + 1) if i not in self.draft)

    def hanging(self, i):
        return [i, *(y for x in [k for k, v in self.draft.items() if v[1] == i] for y in self.hanging(x))]

    def tree(self, i):
        return [i, *(y for x in self.under[i] for y in self.tree(x))]

    def hold(self, piece):
        if self.hand != piece:
            if self.hand >= 0:
                self.do(DONE)
            self.do(WORK, piece)

    # ---- comparing trees
    def pairs(self, have: list, want: list):
        """``have`` [(key, says, relation)], ``want`` pieces of the reply -> what stays, what is put in the place of something, what goes, what is new"""
        have, want, stay, turn = list(have), list(want), [], []
        for out, same in ((stay, lambda h, w: h[1:] == self.want[w][:2]), (turn, lambda h, w: h[2] == self.want[w][1])):
            for h in list(have):
                w = next((w for w in want if same(h, w)), None)
                if w is not None:
                    out.append((h[0], w))
                    have.remove(h), want.remove(w)
        return stay, turn, [h[0] for h in have], want

    def new(self, w) -> int:
        """What it costs to put a piece of the reply together word by word."""
        return 4 + sum(self.new(x) for x in self.parts[w])

    def cost(self, i, w) -> int:
        """What it costs to make the tree at ``i`` say what the reply says at ``w``, the top being right."""
        stay, turn, gone, more = self.pairs([(j, self.says[j], self.rel[j]) for j in self.under[i]], self.parts[w])
        return sum(self.cost(*x) for x in stay) + sum(self.new(x) for _j, x in turn) + 2 * len(gone) + sum(self.new(x) for x in more)

    def build(self, w):
        """What is in hand becomes the reply's piece ``w``."""
        there = self.where[self.want[w][0]]
        if not there:
            raise LookupError
        fill = sum(self.new(x) for x in self.parts[w])
        c, _far, _turn, i = min((min(self.cost(i, w), fill), self.far.get(i, 1000), -self.turn[i], i) for i in there)
        self.walk(i)
        self.do(TAKE if self.cost(i, w) < fill or self.under[i] and c == 0 else FILL)
        self.mend(self.hand, w)

    def mend(self, piece, w, but=()):
        """What hangs below becomes right; the piece itself is."""
        mine = [(k, self.says[v[0]], v[2]) for k, v in sorted(self.draft.items()) if v[1] == piece and k not in but]
        stay, turn, gone, more = self.pairs(mine, [x for x in self.parts[w] if x not in but.values()] if but else self.parts[w])
        for k, x in stay:
            self.mend(k, x)
        for k, x in turn:
            self.hold(k)
            self.build(x)
        for k in gone:
            self.hold(k)
            self.do(DROP)
        for x in more:
            self.put(piece, x)

    def put(self, piece, x):
        self.hold(piece)
        self.do(ADD, self.want[x][1])
        self.build(x)

    def evidence(self):
        """The top of what was told that has most to do with the question and the reply, the later one of two; None if nothing has."""
        ask, tell, best = {self.says[i] for i in self.asked}, {s for s, _r, _u in self.want}, (0.0, -1, None)
        for i, u in enumerate(self.up):
            if u < 0 and i not in self.asked and i not in self.alone:
                keys = {self.says[j] for j in self.tree(i)}
                worth = sum((2 * (k in tell) + (k in ask)) / len(self.where[k]) ** 2 for k in keys if len(self.where[k]) > 1)
                best = max(best, (round(worth, 6), self.turn[i], i))
        return best[2]

    def go(self):
        tops = self.parts[-1]
        for x in ((WORK, 0), (TAKE,), (DONE,)):
            self.do(*x)
        seen, w, but = self.evidence(), tops[0], {}
        if seen is not None:                                    # it looks before it decides
            self.do(WORK, 0)
            self.do(JUMP, seen)
        if self.says[self.start] != self.want[w][0]:
            self.hold(0)
            self.build(w)
        else:
            stay = {x for _k, x in self.pairs([(j, self.says[j], self.rel[j]) for j in self.under[self.start]], self.parts[w])[0]}
            for x in self.parts[w]:                             # what follows from it and stands nowhere but in storage: yes, no
                if x not in stay and not self.parts[x] and self.where[self.want[x][0]] and set(self.where[self.want[x][0]]) <= self.alone and not any(self.rel[j] == self.want[x][1] for j in self.under[self.start] if j not in stay and self.says[j] not in {self.want[y][0] for y in self.parts[w]}):
                    self.put(0, x)
                    but[self.last(0)] = x
            self.mend(0, w, but)
        for w in tops[1:]:
            if self.hand >= 0:
                self.do(DONE)
            self.do(ADD, TOP)
            self.build(w)
        if self.hand >= 0:
            self.do(DONE)
        self.do(SAY)

    def last(self, piece):
        return max(k for k, v in self.draft.items() if v[1] == piece and k == self.hand)

    def told(self) -> list:
        """The draft as it stands, as a tree that can be compared."""
        def one(i):
            of, _u, rel = self.draft[i]
            return (self.says[of], rel, tuple(sorted(one(k) for k, v in self.draft.items() if v[1] == i)))
        return sorted(one(k) for k, v in self.draft.items() if v[1] < 0)

    def right(self) -> list:
        def one(i):
            return (*self.want[i][:2], tuple(sorted(one(x) for x in self.parts[i])))
        return sorted(one(x) for x in self.parts[-1])


class Replies:
    """Conversations -> numbers and the way to the reply. ``sayings``: what storage holds of words that nobody has said, [(point, the word)]"""

    def __init__(self, num: Numbers = None):
        self.num, self.sayings, self.filled = num or Numbers(), [], defaultdict(set)
        self.keep, self.met = False, {}                         # keep: the words themselves too, to say a draft aloud; met: a word of each point that a reply had

    def talk(self, trees, reply) -> dict:
        """What was said as numbers, ``words`` [the word of each node], ``want`` the reply [(what it says, relation, up)] and its words; None if it speaks of somebody whom nobody spoke of"""
        from naomi.tree import walk
        from naomi.types import KIND_NAME
        from naomi.words import is_open
        single = (lambda n: n.kind == KIND_NAME or is_open(n.senses))
        t, who = self.num.talk(trees), {}
        nodes = [n for tree in trees for n, _d, _p in walk(tree.root)]
        for n in nodes:
            if single(n):
                who.setdefault(n.lemma, len(who))
        for n, mix in zip(nodes, t["mix"][len(t["row"]) - len(nodes):]):
            if n.pos in ("NOUN", "ADJ") and n.senses and not single(n) and not n.senses[0].startswith("fn."):
                self.filled[n.pos].add(mix)                     # what can be exchanged to see whether meaning counts
        t["words"] = [""] * (len(t["row"]) - len(nodes)) + [(n.token or n.lemma) if n.implied is None else f"({n.implied})" for n in nodes]
        spoken = (lambda n: [n] if n.implied is None else [x for c in n.children for x in spoken(c)])
        want, line = [], [(n, -1) for r in reply for n in spoken(r.root)]
        t["say"] = []
        if self.keep:
            t["nodes"] = self.stored(t["row"][:len(t["row"]) - len(nodes)]) + nodes
        for n, up in line:                                      # grows as it goes: what others hang on comes first
            if single(n) and n.lemma not in who:
                return None
            at = len(want)
            want.append((who[n.lemma] if single(n) else SOMEBODY + self.num.point(n), TOP if up < 0 else REL_ID.get(n.rel, 0), up))
            t["say"].append((n.token or n.lemma) if n.implied is None else f"({n.implied})")
            if self.keep and want[-1][0] >= SOMEBODY:
                self.met.setdefault(want[-1][0] - SOMEBODY, n)
            line += [(c, at) for c in n.children if c.implied is None or c.rel in (FORCE, DEGREE)]
        t["want"] = want
        return t

    def stored(self, rows) -> list:
        """The words of what storage has told."""
        from naomi.blend import sayable
        from naomi.types import Node
        said, of, out = sayable("en").called, {r: k[0] for k, r in self.num.at.items() if len(k) == 2 and isinstance(k[0], str) and k[1] == ()}, []
        for r in rows:
            sense = of.get(r, "")
            word = max(said.get(sense) or [("", "X", 0)], key=lambda x: x[2])
            out.append(Node("", word[0], None, word[0], word[1], senses=[sense] if sense else []))
        return out

    def missing(self, t) -> list:
        have = {SOMEBODY + r for r in t["row"]}
        return [(s - SOMEBODY, w) for (s, _r, _u), w in zip(t["want"], t["say"]) if s >= SOMEBODY and s not in have]

    def finish(self, t) -> dict:
        """With what storage holds, and the way."""
        for i, (row, w) in enumerate(self.sayings):
            for k, v in (("row", row), ("mix", row), ("who", -1), ("rel", 0), ("up", -1), ("turn", FROM + i), ("source", STORED), ("words", w)):
                t[k].append(v)
            if self.keep:
                t["nodes"].append(self.met[row])
        way = Way(t, t["want"])
        if way.deeds is not None:
            assert way.told() == way.right(), (t["words"], t["say"])
        t["deeds"] = way.deeds
        return t


def shown(t) -> str:
    out = []
    for deed, to in t["deeds"]:
        out.append(SHORT[deed].lower() + (f" {t['words'][to]}" if deed in (JUMP, DOWN) else f" {to}" if deed in (WORK, ADD) else ""))
    return " > ".join(out)


def aloud(draft: dict, nodes: list, decoder) -> str:
    """What the decoder says for a draft {piece: (node of memory, what it hangs on, relation)}; ``nodes`` the words of memory."""
    from naomi.mind import RELATIONS
    from naomi.tree import Tree
    from dataclasses import replace
    made = {k: replace(nodes[of], rel=RELATIONS[rel - 1], children=[], folded=[], helpers=list(nodes[of].helpers)) for k, (of, _u, rel) in sorted(draft.items())}
    for k, (_of, up, _rel) in sorted(draft.items()):
        if up >= 0:
            made[up].children.append(made[k])
    return " ".join(decoder.say(Tree("", made[k]), "en")[0].text for k, v in sorted(draft.items()) if v[1] < 0)


def drawn_from(pairs: int, tests: int, seed: int = 1) -> dict:
    from worlds import Worlds, text_of
    full = (lambda t: " ".join(map(text_of, (*t.said, t.asked))))
    sets = {}
    for name, part, said, n, k in (("train", "train", "train", pairs, seed), ("new words", "new", "train", tests, seed + 1), ("new wording", "new", "new", tests, seed + 2)):
        w, rng = Worlds(part, phrasing=said), random.Random(k)
        sets[name] = [w.pair(rng) for _ in range(n)]
    known = {full(t) for p in sets["train"] for t in p}
    return {k: v if k == "train" else [p for p in v if not any(full(t) in known for t in p)] for k, v in sets.items()}


def trees_of(sets, kept: str = "", helpers: int = 2) -> dict:
    from worlds import Read, text_of
    todo = sorted({text_of(Read.shape(s)[0]) for ps in sets.values() for p in ps for t in p for s in (*t.said, t.asked, t.reply)})
    trees = pickle.load(gzip.open(kept, "rb")) if kept and Path(kept).exists() else {}
    more = [s for s in todo if s not in trees]
    print(f"{len(todo)} sentences, {len(more)} of them to read", flush=True)
    if more:
        with Pool(helpers) as pool:
            trees.update(zip(more, pool.imap(read, more, chunksize=20)))
        if kept:
            with gzip.open(kept, "wb", compresslevel=1) as f:
                pickle.dump(trees, f, protocol=5)
    return {s: trees[s] for s in todo}


def numbered(sets, trees, least: int = 5, keep: bool = False) -> tuple:
    """-> (Replies, {set: [(pair, [numbers of each])]}, how many of each set had to be left out or cannot be answered)"""
    from worlds import Read, data
    make, reads, words, rng, out, met = Replies(), Read(trees), data(), random.Random(5), {}, Counter()
    make.keep = keep
    for name, ps in sets.items():
        out[name] = []
        for p in ps:
            seed, got = rng.random(), []
            for t in p:
                r, told = random.Random(seed), []               # told in the same other way in both of a pair
                for s in t.said:
                    told += [make.num.told_otherwise(x, r, words["beside"]) if s.key in words["narrower"] and name == "train" else x for x in reads(s)]
                got.append(make.talk([*told, *reads(t.asked)], reads(t.reply)))
            if all(got):
                out[name].append((p, got))
                if name == "train":
                    for t in got:
                        met.update(make.missing(t))
    by = {}
    for (row, w), n in met.most_common():
        by.setdefault(row, [0, w])[0] += n
    make.sayings = [(row, w) for row, (n, w) in by.items() if n >= least]
    left = {}
    for name in out:
        for _p, got in out[name]:
            for t in got:
                make.finish(t)
        if name == "train":
            out[name] = [x for x in out[name] if all(t["deeds"] for t in x[1])]
        left[name] = (len(sets[name]) - len(out[name]), sum(not t["deeds"] for _p, got in out[name] for t in got))
    return make, out, left


def pack(path: str, pairs: int, tests: int, kept: str, plain: str, helpers: int, least: int = 5, beside: str = "") -> None:
    from worlds import text_of
    t0 = time.time()
    sets = drawn_from(pairs, tests)
    make, out, left = numbered(sets, trees_of(sets, kept, helpers), least)
    num = make.num
    print(f"{ {k: len(v) for k, v in out.items()} } pairs; pairs left out, and talks that need a word that is nowhere: {left}; {len(make.sayings)} words from storage: {[w for _r, w in make.sayings]}; {time.time() - t0:.0f}s", flush=True)
    used = sorted({0} | {r for v in out.values() for _p, got in v for t in got for k in ("row", "mix") for r in t[k]})          # only what is ever in view
    new = {r: i for i, r in enumerate(used)}
    num.points, num.names_only = [num.points[r] for r in used], [num.names_only[r] for r in used]
    num.at = {k: new[r] for k, r in num.at.items() if r in new}
    for v in out.values():
        for _p, got in v:
            for t in got:
                for k in ("row", "mix"):
                    t[k] = [new[r] for r in t[k]]

    def numbers(gs):
        d, most = together([{k: g[k] for k in ("row", "mix", "who", "rel", "up", "turn", "source")} for g in gs], None, 1), max(len(g["deeds"] or ()) for g in gs)
        return {**d, **{f: np.array([[x[i] for x in g["deeds"] or ()] + [-1] * (most - len(g["deeds"] or ())) for g in gs], dtype=np.int16) for i, f in enumerate(("deed", "to"))}}
    df = np.bincount(num.usvs.sense_axis_idx, minlength=len(num.usvs.axes)).astype(np.float64)
    flat = (lambda name: [g for _p, got in out[name] for g in got])
    kinds = sorted({t.kind for p, _g in out["train"] for t in p})
    done = {"whole": True, "points": num.points, "usual": np.log((len(num.usvs.sense_ids) + 1.0) / (df + 1.0)).astype(np.float32), "meant": ~np.array(num.names_only), "axes": list(num.usvs.axes), "kinds": kinds,
            "sayings": [w for _r, w in make.sayings], "train": numbers(flat("train")), "train kinds": [kinds.index(t.kind) for p, _g in out["train"] for t in p], "tests": {}}
    done["filled"] = {k: sorted(new[r] for r in v if r in new) for k, v in make.filled.items()}
    for name in out:
        if name != "train":
            done["tests"][name] = {"numbers": numbers(flat(name)), "talks": [(t.kind, 0, " ".join(map(text_of, t.said)), text_of(t.asked), text_of(t.reply)) for p, _g in out[name] for t in p], "words": [g["words"] for g in flat(name)]}
    if beside:                                              # what it could do before, to be practised on
        with gzip.open(beside, "rb") as f:
            done["beside"] = pickle.load(f)
    if plain:
        from steps import told_plainly
        done["plain"] = told_plainly(num, plain)
    with gzip.open(path, "wb", compresslevel=3) as f:
        pickle.dump(done, f, protocol=4)
    print(f"{len(num.points)} points, up to {done['train']['row'].shape[1]} nodes, {done['train']['deed'].shape[1]} deeds, {np.mean([(d >= 0).sum() for d in done['train']['deed']]):.1f} on average; {Path(path).stat().st_size / 1e6:.0f} MB; {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0), ap.add_argument("--aloud", action="store_true", help="and what the decoder says for the right draft"), ap.add_argument("--pack", default=""), ap.add_argument("--pairs", type=int, default=30000), ap.add_argument("--tests", type=int, default=700)
    ap.add_argument("--read", default="", help="FILE that keeps the trees of sentences once read"), ap.add_argument("--plain", default="", help="the readable space: every meaning number by number as well"), ap.add_argument("--helpers", type=int, default=2)
    ap.add_argument("--beside", default="", help="a pack of puzzles (scripts/steps.py) to go with it")
    a = ap.parse_args()
    if a.pack:
        return pack(a.pack, a.pairs, a.tests, a.read, a.plain, a.helpers, beside=a.beside)
    from worlds import text_of
    sets = {"train": drawn_from(a.show, 1)["train"]}
    make, out, left = numbered(sets, trees_of(sets, a.read, a.helpers), least=1, keep=a.aloud)
    if a.aloud:
        from naomi.decoder import Decoder
        from train_thinker import ROOT
        words = (lambda x: "".join(c for c in x.lower() if c.isalnum() or c in " '").split())         # commas and capitals are not in the tree
        dec, same, n = Decoder.load(str(ROOT / "runs" / "decoder_2026-12-25" / "best.pt")), 0, 0
        for p, got in out["train"]:
            for t, g in zip(p, got):
                said, right = aloud(Way(g, g["want"]).draft, g["nodes"], dec), text_of(t.reply)
                n, same = n + 1, same + (words(said) == words(right))
                if words(said) != words(right):
                    print(f"[{t.kind}] {text_of(t.asked)} -> {said}   (should be: {right})")
        return print(f"{same} of {n} right drafts are said word for word")
    for p, got in out["train"]:
        for t, g in zip(p, got):
            print(f"[{t.kind}]", " ".join(map(text_of, t.said)), "|", text_of(t.asked), "->", text_of(t.reply), "\n     ", shown(g))
    n = [len(g["deeds"]) for _p, got in out["train"] for g in got]
    print(f"left out {left}; deeds {np.mean(n):.1f} on average, {max(n)} at most")


if __name__ == "__main__":
    main()
