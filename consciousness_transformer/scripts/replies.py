"""Practice conversations (scripts/worlds.py) for the mind that writes meanings of its own (naomi.maker): it has to say the whole reply, every word of it, each hanging on the right one.

  python scripts/replies.py --show 12                  conversations, the right reply and one way of building it
  python scripts/replies.py --pack FILE --pairs N      makes them numbers (as scripts/steps.py does for puzzles); nothing is trained

The way that is shown at first is always of one sort: take the question over as a draft, look at what was told, correct what is not so, take away what does not belong, put in what is missing, say it. It is worked out from the right
reply by comparing trees (``Way``); no word and no kind of question has a rule here. What a piece is to say it writes as a point, whether somebody has said it before or not; there is no list of words to choose from. That it can is tried with
opposites: "What is the opposite of hot?", where nothing in view says "cold", with words that are in no practice reply."""
from __future__ import annotations

import argparse
import gc
import gzip
import heapq
import pickle
import random
import time
import zlib
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from train_thinker import DEGREE, FORCE, FROM, Numbers, otherwise, read, together
from naomi.builder import DONE, DOWN, JUMP, SAY, TAKE, UP, WORK
from naomi.maker import ADD, DROP, NAME, TOP, WRITE
from naomi.mind import REL_ID
from naomi.words_near import EVEN
from steps import KINDS
from naomi.thinker import ASKED

SOMEBODY = 10 ** 6                              # below this a number says who, from here on which point
SAME, HALF = 0.05, 0.25         # two points as near as this are one; and two forms ("said" is told of the past by .94 in one place and by 1 in another)
SHORT = ("WORK", "SAY", "UP", "DOWN", "JUMP", "TAKE", "WRITE", "DONE", "FAIL", "", "ADD", "DROP", "NAME")


class Way:
    """One way of building ``want`` [(what it says, relation, what it hangs on)] from what is in memory. After it ``deeds`` is None if it speaks of somebody whom nobody spoke of."""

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
            steps += [(1 + len(self.where[self.says[i]]), j) for j in self.where[self.says[i]] if j != i]
            for c, j in steps:
                if d + c < far.get(j, 1e9):
                    far[j], self.came[j] = d + c, i
                    heapq.heappush(todo, (d + c, j))
        self.far = far

    def walk(self, to: int):
        way = [to]
        while way[-1] in self.came:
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

    # ---- the draft {piece: [what it says, what it hangs on, as what]}, as naomi.maker.act does it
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
        elif deed in (TAKE, DROP):
            for i in self.hanging(self.hand)[deed != DROP:]:
                del self.draft[i]
        if deed in (TAKE, NAME, WRITE):
            self.draft[self.hand][0] = SOMEBODY + to if deed == WRITE else self.says[self.at]
            if deed == TAKE:
                place = {self.at: self.hand}
                rest = sorted(self.tree(self.at)[1:])
                for i in rest:
                    place[i] = self.free()
                    self.draft[place[i]] = [self.says[i], None, self.rel[i]]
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
        says = self.want[w][0]
        there = self.where[says]
        if not there:                                           # nobody has said it: it comes from the mind itself
            if says < SOMEBODY:
                raise LookupError
            self.do(WRITE, says - SOMEBODY)
            return self.mend(self.hand, w)
        fill = sum(self.new(x) for x in self.parts[w])
        c, _far, _turn, i = min((min(self.cost(i, w), fill), self.far.get(i, 1000), -self.turn[i], i) for i in there)
        self.walk(i)
        self.do(*((TAKE,) if self.cost(i, w) < fill or self.under[i] and c == 0 else (NAME,) if says < SOMEBODY else (WRITE, says - SOMEBODY)))
        self.mend(self.hand, w)

    def mend(self, piece, w, but=()):
        """What hangs below becomes right; the piece itself is."""
        mine = [(k, v[0], v[2]) for k, v in sorted(self.draft.items()) if v[1] == piece and k not in but]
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
        if self.seen is not None and self.at != self.seen and self.draft[piece][1] < 0 and self.want[x][0] >= SOMEBODY and not self.where[self.want[x][0]] and not self.parts[x]:
            self.do(JUMP, self.seen)                            # yes or no is said with what was told before its eyes
        self.do(ADD, self.want[x][1])
        self.build(x)

    def evidence(self):
        """The top of what was told that has most to do with the question and the reply, the later one of two; None if nothing has."""
        ask, tell, best = {self.says[i] for i in self.asked}, {s for s, _r, _u in self.want}, (0.0, -1, None)
        for i, u in enumerate(self.up):
            if u < 0 and i not in self.asked:
                keys = {self.says[j] for j in self.tree(i)}
                worth = sum((2 * (k in tell) + (k in ask)) / len(self.where[k]) ** 2 for k in keys if len(self.where[k]) > 1)
                best = max(best, (round(worth, 6), self.turn[i], i))
        return best[2]

    def go(self):
        tops = self.parts[-1]
        for x in ((WORK, 0), (TAKE,), (DONE,)):
            self.do(*x)
        seen, w, but = self.evidence(), tops[0], {}
        self.seen = seen
        if seen is not None:                                    # it looks before it decides
            self.do(WORK, 0)
            self.do(JUMP, seen)
        if self.says[self.start] != self.want[w][0]:
            self.seen = self.start                              # the draft is now what was told: it is held against the question
            self.hold(0)
            self.build(w)
        else:
            stay = {x for _k, x in self.pairs([(j, self.says[j], self.rel[j]) for j in self.under[self.start]], self.parts[w])[0]}
            for x in self.parts[w]:                             # what follows from it and nobody has said: yes, no
                if x not in stay and not self.parts[x] and self.want[x][0] >= SOMEBODY and not self.where[self.want[x][0]]:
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
            what, _u, rel = self.draft[i]
            return (what, rel, tuple(sorted(one(k) for k, v in self.draft.items() if v[1] == i)))
        return sorted(one(k) for k, v in self.draft.items() if v[1] < 0)

    def right(self) -> list:
        def one(i):
            return (*self.want[i][:2], tuple(sorted(one(x) for x in self.parts[i])))
        return sorted(one(x) for x in self.parts[-1])


class Replies:
    """Conversations -> numbers and the way to the reply."""

    def __init__(self, num: Numbers = None):
        self.num, self.filled = num or Numbers(), defaultdict(set)
        self.keep, self.met = False, {}                         # keep: the words themselves too, to say a draft aloud; met: a word of each point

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
                self.filled[n.pos].add((mix, self.num.point(n)))                     # what can be exchanged to see whether meaning counts
        t["slip"] = [0] * (len(t["row"]) - len(nodes)) + [getattr(n, "slip", 0) for n in nodes]
        t["words"] = [""] * (len(t["row"]) - len(nodes)) + [(n.token or n.lemma) if n.implied is None else f"({n.implied})" for n in nodes]
        spoken = (lambda n: [n] if n.implied is None else [x for c in n.children for x in spoken(c)])
        want, line = [], [(n, -1) for r in reply for n in spoken(r.root)]
        t["say"] = []
        if self.keep:
            t["nodes"] = self.stored(t["row"][:len(t["row"]) - len(nodes)]) + nodes
            for w, row, n in zip(t["who"], t["row"], t["nodes"]):
                self.met.setdefault(w if w >= 0 else SOMEBODY + row, n)
        for n, up in line:                                      # grows as it goes: what others hang on comes first
            if single(n) and n.lemma not in who:
                return None
            at = len(want)
            want.append((who[n.lemma] if single(n) else SOMEBODY + self.num.point(n), TOP if up < 0 else REL_ID.get(n.rel, 0), up))
            t["say"].append((n.token or n.lemma) if n.implied is None else f"({n.implied})")
            if self.keep:
                self.met[want[-1][0]] = n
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

    def finish(self, t) -> dict:
        """And the way."""
        way = Way(t, t["want"])
        if way.deeds is not None:
            assert way.told() == way.right(), (t["words"], t["say"])
        t["deeds"], t["draft"] = way.deeds, {k: (self.met.get(v[0]), *v[1:]) for k, v in way.draft.items()} if self.keep else None
        return t


def shown(t) -> str:
    out, names = [], {s - SOMEBODY: w for (s, _r, _u), w in zip(t["want"], t["say"])}
    for deed, to in t["deeds"]:
        out.append(SHORT[deed].lower() + (f" {t['words'][to]}" if deed in (JUMP, DOWN) else f" {to}" if deed in (WORK, ADD) else f" {names.get(to, to)}" if deed == WRITE else ""))
    return " > ".join(out)


def aloud(draft: dict, decoder) -> str:
    """What the decoder says for a draft {piece: (its word as a node, what it hangs on, relation)}."""
    from naomi.mind import RELATIONS
    from naomi.tree import Tree
    from dataclasses import replace
    made = {k: replace(n, rel=RELATIONS[rel - 1], children=[], folded=[], helpers=list(n.helpers)) for k, (n, _u, rel) in sorted(draft.items())}
    for k, (_n, up, _rel) in sorted(draft.items()):
        if up >= 0:
            made[up].children.append(made[k])
    return " ".join(decoder.say(Tree("", made[k]), "en")[0].text for k, v in sorted(draft.items()) if v[1] < 0)


def opposites() -> list:
    """[(word, its opposite)] of what things are like: words that people use, each with the meaning it usually has, opposed by the dictionary."""
    from nltk.corpus import wordnet as wn
    from naomi.memory import usual
    from naomi.reader import make_node
    from naomi.words import GIVEN
    often, out = GIVEN.of("en").in_text(), []

    def best(w):
        n = make_node("COMPLEMENT", w, 0, "ADJ", None, [], "en", strict_pos=True)
        return n.senses[int(np.argmax(usual(n.lemma, tuple(n.senses))))] if n.senses else ""
    for s in sorted(wn.all_synsets("a"), key=lambda x: x.name()):
        for l in s.lemmas():
            for a in l.antonyms():
                w, v = l.name(), a.name()
                if w < v and w.isalpha() and v.isalpha() and min(often.get(w, 0), often.get(v, 0)) >= 2 and best(w) == s.name() and best(v) == a.synset().name():
                    out.append((w, v))
    return sorted(set(out))


def of_opposites(pairs: int, tests: int, seed: int = 9) -> tuple:
    """-> (pairs of talks to practise on, pairs with words that are in no talk of the practice): the reply needs a word that nothing in view says"""
    from worlds import N, S, Talk, data
    d, r = data(), random.Random(seed)
    of_worlds, every = d["words"], opposites()
    kept = {w for k in ("opposite", "opposed", "made", "adj", "state", "same") for p in of_worlds.get(k, d.get(k, [])) for w in (p if isinstance(p, list) else [p])}
    mine = [p for p in every if not set(p) & kept]              # the words of the worlds have to do with other lists: they are practised on, never tested with
    r.shuffle(mine)
    test, words = mine[:len(mine) // 4], set()
    words = {w for p in test for w in p}
    train = [p for p in every if not set(p) & words and not (set(p) & {w for k in ("opposite", "opposed") for q in of_worlds[k][3::4] for w in q})]
    test = [p for p in test if not set(p) & {w for q in train for w in q}]
    asks, says = d["asked"]["opp"], d["reply"]["opp"][0]
    seen = [x for i, x in enumerate(asks) if len(asks) < 4 or i % 4 != 3]

    def talk(p, frame):
        j, i = p if r.random() < 0.5 else p[::-1]
        return Talk([], S(frame, (("j", N(j, "state")),), "opp"), S(says, tuple(sorted({"j": N(j, "state"), "i": N(i, "state")}.items())), "opp"), "opposite")

    def two(ps):
        f = r.choice(seen)
        return tuple(talk(p, f) for p in r.sample(ps, 2))
    return [two(train) for _ in range(pairs)], [two(test) for _ in range(tests)] if len(test) > 1 else [], (train, test)


def drawn_from(pairs: int, tests: int, seed: int = 1, wide: bool = False, only: tuple = ()) -> dict:
    from worlds import Worlds, text_of
    full = (lambda t: " ".join(map(text_of, (*t.said, t.asked))))
    sets = {}
    for name, part, said, n, k in (("train", "train", "train", pairs, seed), ("new words", "new", "train", tests, seed + 1), ("new wording", "new", "new", tests, seed + 2)):
        w, rng = Worlds(part, phrasing=said, wide=wide and name == "train", only=only), random.Random(k)
        sets[name] = [w.pair(rng) for _ in range(n)]
    if not only:
        more, sets["opposites nobody said"], _w = of_opposites(pairs // 25, min(tests, 150))
        sets["train"] = sets["train"] + more
    random.Random(seed).shuffle(sets["train"])
    known = {full(t) for p in sets["train"] for t in p}
    return {k: v if k == "train" else [p for p in v if not any(full(t) in known for t in p)] for k, v in sets.items()}


def trees_of(sets, kept: str = "", helpers: int = 2) -> dict:
    from worlds import Read, text_of
    every = [s for ps in sets.values() for p in ps for t in p for s in (*t.said, t.asked, t.reply)]
    todo = sorted({text_of(Read.shape(s)[0]) for s in every} | {text_of(s) for s in every if s.real})
    there = (lambda: pickle.load(gzip.open(kept, "rb")) if kept and Path(kept).exists() else {})
    trees = there()
    more = [s for s in todo if s not in trees]
    print(f"{len(todo)} sentences, {len(more)} of them to read", flush=True)
    if more:
        trees = None                                            # gigabytes, and every helper would get them too: one that is killed for lack of memory is waited for forever
        gc.collect()
        with Pool(helpers) as pool:
            new = dict(zip(more, pool.imap(read, more, chunksize=20)))
        trees = {**there(), **new}
        if kept:
            with gzip.open(kept + ".new", "wb", compresslevel=1) as f:
                pickle.dump(trees, f, protocol=5)
            Path(kept + ".new").replace(kept)
    return {s: trees[s] for s in todo}


PLAIN = 0.4                     # so many of the talks with words as they stand are practised though the reader took them rightly at once: it mostly does


def outline(trees) -> list:
    """What hangs on what, and how: two trees of one text with the same outline take it in the same way"""
    from naomi.tree import walk
    return [(n.token, n.kind, n.rel, n.implied is None, p.token if p else "") for t in trees for n, _d, p in walk(t.root)]


def spoken_words(tree) -> dict:
    """{the number of a word: the node that it is in}; helpers are in what they help"""
    from naomi.tree import walk
    return {m.token_index: (n, m) for n, _d, _p in walk(tree.root) for m in (n, *n.folded) if m.token_index is not None and m.implied is None}


class Ways:
    """Sentences as they are heard. ``real`` ones are read with their own words, and where the reader takes a word for the wrong word there is every other way to take it beside that; the right one has to be among them. Now and then there are such ways though nothing was wrong"""

    NEEDLESS = 12               # of so many sentences that were taken rightly one comes with other ways to take a word of it

    def __init__(self, reads, trees, stars=None):
        self.reads, self.trees, self.stars, self.asks = reads, trees, stars, set()        # ``asks``: what has to be known of other ways, as long as ``stars`` is none

    def other(self, text, at):
        if self.stars is None:
            self.asks.add((text, at))
            return []
        return self.stars[text, at]

    def __call__(self, s, needed) -> list:
        """-> [(Tree, whether it is needed: 1, -1)], what was said first; None if it was taken wrongly and no way to take it is right. ``needed``: what the talk says of the sentence"""
        from naomi.tree import copy_tree
        from worlds import Read, text_of
        shape, swap = Read.shape(s)
        right, text = self.reads(s), text_of(s if s.real else shape)
        first = [copy_tree(t) for t in self.trees[text]] if s.real else right
        if outline(first) != outline(right):
            if needed != 1 or len(first) != 1 or len(right) != 1:
                return [(t, needed) for t in right] if needed == -1 else None           # what is beside the point may be as it should be
            a, b = spoken_words(first[0]), spoken_words(right[0])
            for at in sorted(a):
                if at in b and (a[at][1].pos, a[at][1].kind) != (b[at][1].pos, b[at][1].kind):
                    ways = [copy_tree(t) for t in self.other(text, at)]
                    good = [outline([t]) == outline(right) for t in ways]
                    if any(good):
                        a[at][0].slip = 1
                        return [(first[0], 1), *((t, 1 if g and not any(good[:k]) else -1) for k, (t, g) in enumerate(zip(ways, good)))]
            return None
        h = zlib.crc32(text.encode())
        if needed == 1 and len(first) == 1 and h % self.NEEDLESS == 0:
            words = spoken_words(first[0])
            at = sorted(words)[h // self.NEEDLESS % len(words)]
            ways = self.other(text, at)
            words[at][0].slip = 2
            return [(first[0], 1), *((t, -1) for t in ([copy_tree(t) for t in ways] if s.real else self.reads.exchanged(ways, swap)))]
        return [(t, needed) for t in first]


def ways_of(sets, trees, kept: str = "", helpers: int = 2) -> dict:
    """{(text, the number of a word): [Tree]} wherever ``Ways`` asks for it"""
    from worlds import Read
    ask = Ways(Read(trees), trees)
    for ps in sets.values():
        for p in ps:
            for t in p:
                for s, n in zip((*t.said, t.asked), (*(t.needs or [0] * len(t.said)), 1)):
                    ask(s, n)
    have = pickle.load(gzip.open(kept, "rb")) if kept and Path(kept).exists() else {}
    more = sorted(ask.asks - set(have))
    print(f"{len(ask.asks)} words to take in other ways, {len(more)} of them to read", flush=True)
    if more:
        with Pool(helpers) as pool:
            have.update(zip(more, pool.imap(otherwise, more, chunksize=20)))
        if kept:
            with gzip.open(kept + ".new", "wb", compresslevel=1) as f:
                pickle.dump(have, f, protocol=5)
            Path(kept + ".new").replace(kept)
    return have


def numbered(sets, trees, keep: bool = False, stars: dict = None) -> tuple:
    """-> (Replies, {set: [(pair, [numbers of each])]}, how many of each set had to be left out or cannot be answered). ``stars``: what ``ways_of`` says; every sentence is then as it is heard, and may be taken wrongly at first"""
    from worlds import Read, data
    make, reads, words, rng, out = Replies(), Read(trees), data(), random.Random(5), {}
    make.keep, make.num.opposites = keep, False                 # storage does not tell the opposite of a word: where it lies says that
    hears = Ways(reads, trees, stars) if stars is not None else None
    for name, ps in sets.items():
        out[name] = []
        for p in ps:
            seed, got, slips = rng.random(), [], 0
            for t in p:
                r, told, need, asked = random.Random(seed), [], [], []     # told in the same other way in both of a pair
                for s, takes in zip(t.said, t.needs or [0] * len(t.said)):
                    before = len(told)
                    if hears is not None:
                        ways = hears(s, takes)
                        if ways is None:
                            break
                        told += [x for x, _n in ways]
                        need += [n for _x, n in ways]
                        slips += sum(x.second and n == 1 for x, n in ways)
                        continue
                    told += [make.num.told_otherwise(x, r, words["beside"]) if s.key in words["narrower"] and name == "train" else x for x in reads(s)]
                    need += [takes] * (len(told) - before)
                else:
                    if hears is None:
                        asked = reads(t.asked)
                    else:                                       # other ways to take the question are told as well, last of all
                        ways = hears(t.asked, 1) or []
                        asked = [x for x, _n in ways if not x.second]
                        told += [x for x, _n in ways if x.second]
                        need += [n for x, n in ways if x.second]
                        slips += sum(x.second and n == 1 for x, n in ways)
                if not asked:
                    got.append(None)
                    continue
                got.append(make.talk([*told, *asked], reads(t.reply)))
                if got[-1]:                                     # by nodes; what is stored comes before all that is told
                    stored = max(got[-1]["turn"]) + 1 - len(asked) - len(told)
                    got[-1]["need"] = [need[k - stored] if 0 <= k - stored < len(need) else 0 for k in got[-1]["turn"]]
            if all(got) and (slips or not any(s.real for t in p for s in (*t.said, t.asked)) or seed < PLAIN):
                out[name].append((p, got))
    left = {}
    for name in out:
        for _p, got in out[name]:
            for t in got:
                make.finish(t)
        if name == "train":
            out[name] = [x for x in out[name] if all(t["deeds"] for t in x[1])]
        left[name] = (len(sets[name]) - len(out[name]), sum(not t["deeds"] for _p, got in out[name] for t in got))
    return make, out, left


def pack(path: str, pairs: int, tests: int, kept: str, plain: str, helpers: int, beside: str = "", wide: bool = False, only: tuple = (), ways: str = "") -> None:
    """``ways``: sentences are as they are heard, and where a word is in doubt come the other ways to take it, which are kept in this file"""
    from worlds import text_of
    t0 = time.time()
    sets = drawn_from(pairs, tests, wide=wide, only=only)
    trees = trees_of(sets, kept, helpers)
    make, out, left = numbered(sets, trees, stars=ways_of(sets, trees, ways, helpers) if ways else None)
    num = make.num
    print(f"{ {k: len(v) for k, v in out.items()} } pairs; pairs left out, and talks about somebody nobody spoke of: {left}; {time.time() - t0:.0f}s", flush=True)
    said = {r for v in out.values() for _p, got in v for t in got for r in t["row"]} | {w - SOMEBODY for v in out.values() for _p, got in v for t in got for w, _r, _u in t["want"] if w >= SOMEBODY}
    used = sorted({0} | said | {r for v in out.values() for _p, got in v for t in got for r in t["mix"]})          # only what is ever in view or said
    new = {r: i for i, r in enumerate(used)}
    num.points, num.names_only = [num.points[r] for r in used], [num.names_only[r] for r in used]
    num.at = {k: new[r] for k, r in num.at.items() if r in new}
    for v in out.values():
        for _p, got in v:
            for t in got:
                for k in ("row", "mix"):
                    t[k] = [new[r] for r in t[k]]
                t["deeds"] = t["deeds"] and [(x, new[y] if x == WRITE else y) for x, y in t["deeds"]]

    def numbers(gs):
        d, most = together([{k: g[k] for k in ("row", "mix", "who", "rel", "up", "turn", "source")} for g in gs], None, 1), max(len(g["deeds"] or ()) for g in gs)
        d["need"] = np.array([g["need"] + [0] * (d["row"].shape[1] - len(g["need"])) for g in gs], dtype=np.int8)
        assert all(len(g["need"]) == len(g["row"]) for g in gs)
        if ways:
            d["slip"] = np.array([g["slip"] + [0] * (d["row"].shape[1] - len(g["slip"])) for g in gs], dtype=np.int8)
        return {**d, **{f: np.array([[x[i] for x in g["deeds"] or ()] + [-1] * (most - len(g["deeds"] or ())) for g in gs], dtype=np.int16) for i, f in enumerate(("deed", "to"))}}
    df = np.bincount(num.usvs.sense_axis_idx, minlength=len(num.usvs.axes)).astype(np.float64)
    flat = (lambda name: [g for _p, got in out[name] for g in got])
    kinds = sorted({t.kind for p, _g in out["train"] for t in p})
    done = {"whole": True, "points": num.points, "usual": np.log((len(num.usvs.sense_ids) + 1.0) / (df + 1.0)).astype(np.float32), "meant": ~np.array(num.names_only), "axes": list(num.usvs.axes), "kinds": kinds,
            "said": np.array(sorted(new[r] for r in said)), "train": numbers(flat("train")), "train kinds": [kinds.index(t.kind) for p, _g in out["train"] for t in p], "tests": {}}
    done["filled"] = {k: sorted((new[a], new[b]) for a, b in v if a in new and b in new) for k, v in make.filled.items()}
    for name in out:
        if name != "train":
            done["tests"][name] = {"numbers": numbers(flat(name)), "talks": [(t.kind, 0, " ".join(map(text_of, t.said)), text_of(t.asked), text_of(t.reply)) for p, _g in out[name] for t in p], "words": [g["words"] for g in flat(name)]}
    from steps import told_plainly
    done["plain"] = told_plainly(num, plain)
    if beside:                                              # what it could do before, to be practised on
        with gzip.open(beside, "rb") as f:
            done["beside"] = of_puzzles(pickle.load(f))
    with_words([done, *([done["beside"]] if beside else [])], plain)
    with gzip.open(path, "wb", compresslevel=3) as f:
        pickle.dump(done, f, protocol=4)
    print(f"{len(num.points)} points, up to {done['train']['row'].shape[1]} nodes, {done['train']['deed'].shape[1]} deeds, {np.mean([(d >= 0).sum() for d in done['train']['deed']]):.1f} on average; {Path(path).stat().st_size / 1e6:.0f} MB; {time.time() - t0:.0f}s", flush=True)


def with_words(packs: list, path: str) -> None:
    """And the words that a point can be said by: all that people have a word for, in the forms that the practice has (naomi.words_near); the same words for all ``packs``."""
    from naomi.blend import sayable
    from naomi.reader import _sense_space
    u, z = _sense_space(), np.load(path)
    basic = {i: n for n, i in enumerate(i for i, a in enumerate(u.axes) if ":" not in a)}
    K, at, called = len(basic), {str(s): i for i, s in enumerate(z["meanings"])}, sayable("en").called
    big = [s for s in sorted(called) if s in at]
    v = z["place"][[at[s] for s in big]].astype(np.float32)
    ours = np.concatenate([p["plain"]["place"][p["said"]] for p in packs]).astype(np.float32)          # these are words, whatever the dictionary has
    v = np.sign(v) * np.abs(v) ** 0.5 / EVEN
    own = [s for s in sorted(called) if s.startswith("fn.en.")]
    small = np.zeros((len(own), K), np.float32)
    for i, s in enumerate(own):
        for a, x in zip(*(u.sparse(s) or ((), ()))):
            if int(a) in basic:
                small[i, basic[int(a)]] = float(x)

    def apart(x, far=SAME) -> list:
        """One of each: what is no further apart than this is no other word but the same, rounded or in another form ("she", "her": the place in the sentence says which)."""
        kept = []
        for i in range(len(x)):
            if not kept or ((x[kept] - x[i]) ** 2).sum(1).min() > far ** 2:
                kept.append(i)
        return kept
    big, v = [s for s, some in zip(big, v.any(1)) if some], v[v.any(1)]
    v, first = np.unique(v.astype(np.float16), axis=0, return_index=True)
    is_small = ~ours[:, K:].any(1)
    rest = ours[~is_small][:, K:] / EVEN
    known, size = v.astype(np.float32).T, (v.astype(np.float32) ** 2).sum(1)
    far = np.array([x for y in np.array_split(rest, len(rest) // 200 + 1) for x in ((y ** 2).sum(1)[:, None] + size - 2 * y @ known).min(1)], dtype=np.float32)
    rest = rest[far > SAME ** 2]                                                          # the words of the practice that the dictionary does not have (somebody made them up, or they are said in several words)
    rest = np.unique(rest, axis=0)
    rest = rest[apart(rest)]
    forms_ = np.unique(np.concatenate([np.zeros((1, K), np.float32), ours[~is_small][:, :K]]), axis=0)
    small = np.concatenate([small, np.unique(ours[is_small][:, :K], axis=0)])
    one = apart(small)                                                                    # the words of the dictionary come first
    print(f"{len(v)} words by what they mean and {len(rest)} that only the practice has, {len(one)} small ones")
    words = {"big": np.concatenate([v, rest.astype(np.float16)]), "forms": forms_[apart(forms_, HALF)], "small": small[one],
             "senses": [big[i] for i in first] + [""] * len(rest), "small senses": [own[i] if i < len(own) else "" for i in one]}
    for p in packs:
        p["plain"].update(basic=K, kinds=K + int(z["qualities"]), words=words)          # one list, kept once
        for k in ("near", "within"):
            p["plain"].pop(k, None)


def of_puzzles(pack: dict) -> dict:
    """Puzzles (scripts/steps.py) for a mind that writes: "yes", "no" and "I don't know" do not lie ready any more, it says them itself, before what was asked."""
    said = set()

    def turned(d):
        d = {k: v.copy() for k, v in d.items() if k in ("row", "mix", "who", "rel", "up", "turn", "source", "deed", "to")}
        for i in range(len(d["row"])):
            at, out = int(np.flatnonzero((d["source"][i] == ASKED) & (d["up"][i] < 0) & (d["turn"][i] >= 0))[0]), []
            start = at
            for x, y in zip(d["deed"][i].tolist(), d["to"][i].tolist()):
                if x < 0:
                    break
                if x == WORK:
                    at = start
                at = int(d["up"][i, at]) if x == UP else y if x in (JUMP, DOWN) else at
                if x == WRITE:                                  # what was "fill" there
                    if d["turn"][i, at] >= FROM:                # yes, no or "I don't know": it was fetched, now it is put before what was asked
                        out[-1] = ADD, REL_ID["MODIFICATION"]
                    x, y = (NAME, -1) if d["who"][i, at] >= 0 else (WRITE, int(d["row"][i, at]))
                    if x == WRITE:
                        said.add(y)
                out.append((x, y))
            d["deed"][i], d["to"][i] = -1, -1
            for k, (x, y) in enumerate(out):
                d["deed"][i, k], d["to"][i, k] = x, y
        gone = d["turn"] >= FROM
        for k, e in (("row", 0), ("mix", 0), ("who", -1), ("rel", 0), ("up", -1), ("source", 0), ("turn", -1)):
            d[k][gone] = e
        return d
    out = {**{k: v for k, v in pack.items() if k not in ("points", "usual", "meant")}, "whole": True, "kinds": list(KINDS), "train": turned(pack["train"]),
           "tests": {k: {**t, "numbers": turned(t["numbers"])} for k, t in pack["tests"].items()}}
    said |= {int(x) for d in (out["train"], *(t["numbers"] for t in out["tests"].values())) for x in np.unique(d["row"])} - {0}
    out["said"] = np.array(sorted(said))
    out.pop("filled", None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0), ap.add_argument("--aloud", action="store_true", help="and what the decoder says for the right draft"), ap.add_argument("--pack", default=""), ap.add_argument("--pairs", type=int, default=30000), ap.add_argument("--tests", type=int, default=700)
    ap.add_argument("--read", default="", help="FILE that keeps the trees of sentences once read"), ap.add_argument("--plain", default="", help="the readable space: every meaning number by number as well"), ap.add_argument("--helpers", type=int, default=2)
    ap.add_argument("--beside", default="", help="a pack of puzzles (scripts/steps.py) to go with it"), ap.add_argument("--only", nargs="*", default=[], help="these kinds of talks and no others (scripts/worlds.py)"), ap.add_argument("--wide", action="store_true", help="practise with more words (data/talks/wide_en.json)")
    ap.add_argument("--ways", default="", help="sentences as they are heard, with other ways to take a word; FILE that keeps those")
    a = ap.parse_args()
    if a.pack:
        return pack(a.pack, a.pairs, a.tests, a.read, a.plain, a.helpers, beside=a.beside, wide=a.wide, only=tuple(a.only), ways=a.ways)
    from worlds import text_of
    sets = {"train": drawn_from(a.show, 1, only=tuple(a.only), wide=a.wide)["train"]}
    trees = trees_of(sets, a.read, a.helpers)
    make, out, left = numbered(sets, trees, keep=a.aloud, stars=ways_of(sets, trees, a.ways, a.helpers) if a.ways else None)
    if a.aloud:
        from naomi.decoder import Decoder
        from train_thinker import ROOT
        words = (lambda x: "".join(c for c in x.lower() if c.isalnum() or c in " '").split())         # commas and capitals are not in the tree
        dec, same, n = Decoder.load(str(ROOT / "runs" / "decoder_2026-12-25" / "best.pt")), 0, 0
        for p, got in out["train"]:
            for t, g in zip(p, got):
                said, right = aloud(g["draft"], dec), text_of(t.reply)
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
