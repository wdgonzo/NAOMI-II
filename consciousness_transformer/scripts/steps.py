"""Puzzles that take a known number of steps, to see whether a mind goes on step by step to more of them than it was trained on.

  python scripts/steps.py --show                  a few of them, with the right way through each
  python scripts/steps.py --pack FILE --pairs N   makes them numbers (as scripts/train_thinker.py does); nothing is trained

Seven kinds: who has it (a thing in a thing in a thing that somebody has, or nobody said who), changed (the same, but one of them was moved since), who is it (the doctor of the
baker of Anna), more (is Anna taller than Peter?); and three that go by what words mean: by kind (who has an animal, when it was a dog
that was told of), which one (the red ball or the blue one), how it is (is the soup cold, when it was told that it is hot: one step only). Trained on 1 to 3 steps, tried on 4 to 6, with words never met in training. Every story is equally long however many steps the
question takes, so that length gives nothing away. They come in pairs with different right answers that differ in the question alone, or in which of two sentences came first."""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import random
from functools import lru_cache
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from train_thinker import FROM, ROOT, Numbers, read, together
from naomi.builder import DONE, DOWN, FAIL, FILL, JUMP, SAY, TAKE, UP, WORK
from naomi.mind import REL_ID
from naomi.thinker import ASKED, END, MEANT, NAMED, STORED, TOLD
from naomi.trees import TAG_ID

EASY, HARD, LONG = (1, 2, 3), (4, 5, 6), (12, 15)          # steps in training, steps in the test, sentences in a story
D = json.loads((ROOT / "data" / "talks" / "steps_en.json").read_text(encoding="utf-8"))
WORDS = json.loads((ROOT / "data" / "talks" / "worlds_en.json").read_text(encoding="utf-8"))["words"]


class Frames:
    """Sentences read by the encoder once with stand-ins; every other word then takes the stand-in's place."""

    def __init__(self, num: Numbers):
        self.num, self.frames, self.words = num, {}, {}

    def read(self, frame: str, m: str = "", deep: int = 0) -> list:
        """[(point, mixed point, name or None, relation, what it hangs on, which slot)]"""
        from naomi.tree import walk
        from naomi.types import KIND_NAME
        from naomi.words import is_open
        key = frame, m, deep
        if key not in self.frames:
            stand = {k: v for k, v in D["stand"].items() if isinstance(v, str)}
            slot = {v.lower(): k for k, v in stand.items()} | {v: f"r{i}" for i, v in enumerate(D["stand"]["r"])}
            tree, = read(frame.format(m=m, **stand, r=D["stand"]["r"][0], **{f"r{i}": v for i, v in enumerate(D["stand"]["r"])}))
            at, out = {}, []
            for n, _d, p in walk(tree.root):
                at[id(n)] = len(out)
                s = slot.get(n.token.lower(), "first" if n.token_index == 0 else None) if n.implied is None else None
                out.append((n, self.num.point(n), self.num.mixed(n), n.lemma if n.kind == KIND_NAME or is_open(n.senses) else None, REL_ID.get(n.rel, 0), at[id(p)] if p is not None else -1, s))
            self.frames[key] = out
        return self.frames[key]

    def __call__(self, s: Tuple[str, dict]) -> list:
        from naomi.reader import make_node
        from naomi.types import KIND_NAME
        frame, fill = s
        out = []
        for n, row, mix, who, rel, up, slot in self.read(frame, fill.get("m", ""), sum(k[0] == "r" and len(k) > 1 for k in fill)):
            w = fill.get(slot, fill.get("r") if slot == "r0" else None)
            if w is not None:
                key = w, n.pos, n.rel
                if key not in self.words:
                    m = make_node(n.rel, w, n.token_index, n.pos, None, list(n.subtypes), "en", strict_pos=True)
                    self.words[key] = self.num.point(m), self.num.mixed(m), m.lemma if m.kind == KIND_NAME else None
                row, mix, who = self.words[key]
            out.append((row, mix, who, rel, up, slot))
        return out


def text_of(s) -> str:
    return s[0].format(**s[1], **({"r": s[1]["r0"]} if "r0" in s[1] and "r" not in s[1] else {}))


class Steps:
    """``part``: "train", or "new" for the quarter of the words that training never shows."""

    def __init__(self, part: str, rng: random.Random):
        cut = lambda *ks: [w for k in ks for i, w in enumerate(WORDS[k]) if (i % 4 == 3) == (part == "new")]
        self.r, self.things, self.people = rng, cut(*D["things"]), cut(*D["people"])
        self.relations, self.more = cut(*D["relations"]), cut(D["more words"])
        pairs = [tuple(p) for k in D["opposites"] for p in WORDS[k]]
        met = {w for i, p in enumerate(pairs) if i % 4 != 3 for w in p}
        pairs = [p for i, p in enumerate(pairs) if (i % 4 != 3 if part == "train" else not set(p) & met)]
        self.opposites = [p for p in dict.fromkeys(pairs) if common(*p) < -0.1]            # opposed is what USVS has as opposed
        kept = {w for i, w in enumerate(WORDS[D["like"]]) if i % 4 == 3} - met                              # words kept for the test: in no list of the training
        kept |= {w for i, p in enumerate(p for k in D["opposites"] for p in WORDS[k]) if i % 4 == 3 and not set(p) & met for w in p}
        self.like = [w for w in WORDS[D["like"]] if (w in kept) == (part == "new")]
        mine = [k for i, k in enumerate(D["kinds"]) if (i % 4 == 3) == (part == "new")]
        theirs = {w for k in (*D["things"], *D["people"]) for i, w in enumerate(WORDS[k]) if (i % 4 == 3) != (part == "new")} | {w for k in D["kinds"] if k not in mine for w in WORDS["kinds"][k]} | set(D["kinds"])
        self.kinds = {k: [w for w in WORDS["kinds"][k] if w not in theirs and kind_of(w, k)] for k in mine}

    # A sentence is (frame, what stands where). Beside the story comes the way through it: [(sentence, slot where one comes in, slot where one goes out)].
    def inside(self, x, y, c=None):
        return self.r.choice(D["which in" if c else "in"]), {"x": x, "y": y, **({"c": c} if c else {})}

    def has(self, A, x, c=None):
        return self.r.choice(D["which has" if c else "has"]), {"x": x, "A": A, **({"c": c} if c else {})}

    def pair(self, kind: str, k: int) -> List[dict]:
        r, n = self.r, self.r.randint(*LONG)
        self.t, self.p = iter(r.sample(self.things, len(self.things))), iter(r.sample(self.people, len(self.people)))
        return getattr(self, kind.replace(" ", "_"))(k, n)

    def chain(self, k: int, known: bool = True, first=None, c=None):
        """k sentences, one leading to the next. -> ([things], somebody or None, sentences). ``first``: the thing that it begins with, ``c``: what that is like"""
        x = [first or next(self.t)] + [next(self.t) for _ in range(k + (not known) - 1)]
        A = next(self.p) if known else None
        return x, A, [self.inside(a, b, None if i else c) for i, (a, b) in enumerate(zip(x, x[1:]))] + ([self.has(A, x[-1], c if k == 1 else None)] if known else [])

    def more_chains(self, told: list, n: int, inside=()):
        while len(told) < n:
            if inside and self.r.random() < 0.3:
                told.append(self.inside(next(self.t), self.r.choice(inside)))             # it is not alone in there
            else:
                told += self.chain(min(self.r.choice(EASY), n - len(told)), self.r.random() < 0.8)[2]

    @staticmethod
    def through(sentences) -> list:
        return [(s, "x", "y" if "y" in s[1] else "A") for s in sentences]

    def who_has_it(self, k, n):
        known = self.r.random() < 0.7
        (x, A, a), (y, B, b) = self.chain(k, known), self.chain(k)
        told = a + b
        self.more_chains(told, n, x[1:] + y[1:])
        self.r.shuffle(told)
        return [dict(told=told, asked=(D["who has"], {"x": z[0]}), answer=C or "unknown", way=self.through(s)) for z, C, s in ((x, A, a), (y, B, b))]

    def changed(self, k, n):
        (x, A, a), (y, B, b), j = self.chain(k), self.chain(k), self.r.randrange(k)
        other = (b[j][0], {**b[j][1], "x": x[j]})             # and once it was where the other chain goes on
        told = a[:j] + a[j + 1:] + b + [None, None]
        self.more_chains(told, n, x[j + 1:] + y[1:])
        self.r.shuffle(told)
        i, i2 = (i for i, s in enumerate(told) if s is None)
        out = []
        for late, rest, C in ((a[j], a[j + 1:], A), (other, b[j + 1:], B)):
            t = list(told)
            t[i], t[i2] = (other if late is a[j] else a[j]), late
            out.append(dict(told=t, asked=(D["who has"], {"x": x[0]}), answer=C, way=self.through(a[:j] + [late] + rest)))
        return out

    def who_is_it(self, k, n):
        rel, is_of = self.r.sample(self.relations, max(k, 4)), (lambda A, r, B: (self.r.choice(D["is of"]), {"A": A, "r": r, "B": B}))
        paths = [[next(self.p) for _ in range(k + 1)] for _ in range(2)]
        ways = [[is_of(b, rel[i], a) for i, (a, b) in enumerate(zip(p, p[1:]))] for p in paths]
        told, taken = ways[0] + ways[1], {(rel[i], a) for p in paths for i, a in enumerate(p[:-1])}
        while len(told) < n:                    # the same people have others too, of the same kinds
            r, a = self.r.choice(rel), self.r.choice(paths[0] + paths[1])
            if (r, a) not in taken:
                taken.add((r, a)), told.append(is_of(next(self.p), r, a))
        self.r.shuffle(told)
        a, b, c, d = D["who is"]
        asked = a + "".join(b.replace("{r}", "{r%d}" % i) for i in range(k)) + c + d
        return [dict(told=told, asked=(asked, {"A": p[0], **{f"r{i}": rel[k - 1 - i] for i in range(k)}}), answer=p[-1], way=[(s, "B", "A") for s in w]) for p, w in zip(paths, ways)]

    def more_than(self, k, n):
        m, above = self.r.choice(self.more), self.r.randint(0, 2)
        than = lambda A, B: (self.r.choice(D["more"]), {"A": A, "m": m, "B": B})
        p = [next(self.p) for _ in range(above + 2 * k + 1)]
        line = [than(a, b) for a, b in zip(p, p[1:])]
        told, a, b = list(line), p[above], p[above + k]
        while len(told) < n:
            q = [next(self.p) for _ in range(min(self.r.choice(EASY), n - len(told)) + 1)]
            told += [than(x, y) for x, y in zip(q, q[1:])]
        self.r.shuffle(told)
        return [dict(told=told, asked=(D["is more"], {"A": x, "m": m, "B": y}), answer=z, way=[(s, "A", "B") for s in w])
                for x, y, z, w in ((a, b, "yes", line[above:above + k]), (b, a, "no", line[above + k:]))]


    def by_kind(self, k, n):
        g, h = self.r.sample([(a, b) for a in self.kinds for b in self.kinds if a != b and any(not kind_of(w, b) for w in self.kinds[a]) and any(not kind_of(w, a) for w in self.kinds[b])], 1)[0]
        a, b = self.r.choice([w for w in self.kinds[g] if not kind_of(w, h)]), self.r.choice([w for w in self.kinds[h] if not kind_of(w, g)])
        self.t = iter([w for w in self.t if w not in (a, b) and not kind_of(w, g) and not kind_of(w, h)])          # nothing else in the story is one
        chains = [self.chain(k, first=a), self.chain(k, first=b)]
        told = chains[0][2] + chains[1][2]
        self.more_chains(told, n, [y for c in chains for y in c[0][1:]])
        self.r.shuffle(told)
        return [dict(told=told, asked=(D["who has"], {"x": z}), answer=A, way=self.through(s)) for z, (_x, A, s) in zip((g, h), chains)]

    def which_one(self, k, n):
        (c, d), x, y = self.r.sample(self.like, 2), next(self.t), next(self.t)
        one, two, three = self.chain(k, first=x, c=c), self.chain(k, first=x, c=d), self.chain(1, first=y, c=c)             # two of a sort, and something else that is like the one
        told = one[2] + two[2] + three[2]
        self.more_chains(told, max(n, len(told)), one[0][1:] + two[0][1:])
        self.r.shuffle(told)
        return [dict(told=told, asked=(D["who has which"], {"c": z, "x": x}), answer=A, way=self.through(s)) for z, (_x, A, s) in ((c, one), (d, two))]

    def how_it_is(self, k, n):
        (a, b), x = self.r.sample(self.r.choice(self.opposites), 2), next(self.t)
        is_ = (lambda x, s: (self.r.choice(D["how"]), {"x": x, "s": s}))
        told, others = [is_(x, a)], [p for p in self.opposites if all(abs(common(x, y)) < 0.1 for x in p for y in (a, b))]           # what has nothing in common with it is left open
        other = self.r.choice(self.r.choice(others))
        while len(told) < n:
            told += [is_(next(self.t), self.r.choice(self.r.choice(self.opposites)))] if self.r.random() < 0.5 else self.chain(min(self.r.choice(EASY), n - len(told)))[2]
        self.r.shuffle(told)
        way = [s for s in told if s[1].get("s") == a and s[1]["x"] == x]
        asks = self.r.sample([(a, "yes"), (b, "no"), (other, "unknown")], 2)
        return [dict(told=told, asked=(D["is how"], {"x": x, "s": s}), answer=z, way=[(way[0], "x", "s")]) for s, z in asks]


@lru_cache(maxsize=None)
def kind_of(word: str, kind: str) -> bool:
    """By the dictionary, and by the usual meaning of both."""
    from nltk.corpus import wordnet as wn
    from naomi.memory import usual
    def best(w):
        from naomi.reader import make_node
        m = make_node("SUBJECT", w, 0, "NOUN", None, [], "en", strict_pos=True)
        return m.senses[int(np.argmax(usual(m.lemma, tuple(m.senses))))] if m.senses else ""
    a, b = best(word), best(kind)
    return a.count(".") >= 2 and not a.startswith(("fn.", "new.")) and b in {h.name() for h in wn.synset(a).closure(lambda x: x.hypernyms())}


@lru_cache(maxsize=None)
def common(a: str, b: str) -> float:
    """How much two words have in common in USVS, from -1 (opposed) to 1 (the same): what is so and what cannot be so with it follows from where they lie."""
    from naomi.reader import make_node
    num = common.__dict__.setdefault("num", None) or Numbers()
    common.num = num
    if not hasattr(common, "usual"):
        df = np.bincount(num.usvs.sense_axis_idx, minlength=len(num.usvs.axes))
        common.usual = np.log((len(num.usvs.sense_ids) + 1.0) / (df + 1.0))
    p, q = ({k: v * common.usual[k] for k, v in num.points[num.point(make_node("COMPLEMENT", w, 0, "ADJ", None, [], "en", strict_pos=True))].items()} for w in (a, b))
    size = (lambda x: sum(v * v for v in x.values()) ** 0.5)
    return sum(v * q.get(k, 0.0) for k, v in p.items()) / max(1e-9, size(p) * size(q))


KINDS = ("who has it", "changed", "who is it", "more than", "by kind", "which one", "how it is")
MEANING = KINDS[4:]


class Told:
    """A puzzle as numbers, with the right way through it: where each of two places to stand is after every step."""

    def __init__(self, num: Numbers = None):
        self.num = num or Numbers()
        self.frames = Frames(self.num)
        self.says = {k: self.saying(v) for k, v in D["answers"].items()}

    def saying(self, text: str) -> int:
        from naomi.tree import walk
        tree, = read(text)
        said = [n for n, _d, _p in walk(tree.root) if n.implied is None and n.senses]
        return self.num.fold([self.num.point(n) for n in said])

    @staticmethod
    def path(up: list, a: int, b: int) -> list:
        """From a to b along what hangs on what, without a."""
        def tops(i):
            out = [i]
            while up[out[-1]] >= 0:
                out.append(up[out[-1]])
            return out
        A, B = tops(a), tops(b)
        meet = next(x for x in A if x in B)
        return A[1:A.index(meet) + 1] + B[:B.index(meet)][::-1]

    def deeds(self, t, slots, mind, up, root) -> list:
        """[(deed, to)] that make the right draft (naomi.builder): shown at first, never needed to answer."""
        asked, answer = id(t["asked"]), t["answer"]
        def go(a, b):
            out, at = [], a
            for x in self.path(up, a, b):
                out.append((UP, -1) if up[at] == x else (DOWN, x))
                at = x
            return out
        out = [(WORK, 0), (TAKE, -1), (DONE, -1)]
        who = slots[asked, "first"] - root or None              # "who", or nothing where the question is one of yes and no
        if (asked, "r0") in slots:                              # one piece of the question after the other, from within
            n = len(t["way"])
            for i, (s, a, b) in enumerate(t["way"]):
                piece = who if i == n - 1 else slots[asked, f"r{n - 1 - i}"] - root
                out += [(WORK, piece), (JUMP, slots[id(s), "r"]), *go(slots[id(s), "r"], slots[id(s), b]), (FILL, -1), (DONE, -1)]
            return out + [(SAY, -1)]
        walk = [d for s, a, b in t["way"] for d in ((JUMP, slots[id(s), a]), *go(slots[id(s), a], slots[id(s), b]))]
        if answer not in mind:
            return out + [(WORK, who), *walk, (FILL, -1), (DONE, -1), (SAY, -1)]
        if who is not None:                                     # nobody said who: it hands back, and then says so
            return out + [(WORK, who), *walk, (FAIL, -1), (WORK, 0), (JUMP, mind[answer]), (FILL, -1), (DONE, -1), (SAY, -1)]
        return out + [(WORK, 0), *walk, (JUMP, mind[answer]), (FILL, -1), (DONE, -1), (SAY, -1)]

    def __call__(self, t: dict) -> dict:
        out, who, slots = defaultdict(list), {}, {}
        for turn, s in enumerate([*t["told"], t["asked"]]):
            first = len(out["row"])
            for i, (row, mix, name, rel, up, slot) in enumerate(self.frames(s)):
                for k, v in (("row", row), ("mix", mix), ("who", who.setdefault(name, len(who)) if name else -1), ("rel", rel), ("up", first + up if up >= 0 else -1), ("turn", turn),
                             ("source", ASKED if s is t["asked"] else TOLD)):
                    out[k].append(v)
                if slot:
                    slots[id(s), "r" if slot == "r0" and "r" in s[1] else slot] = first + i
        root, mind = first, {}
        for i, (k, row) in enumerate(self.says.items()):
            mind[k] = len(out["row"])
            for f, v in (("row", row), ("mix", row), ("who", -1), ("rel", 0), ("up", -1), ("turn", FROM + i), ("source", STORED)):
                out[f].append(v)
        up, asked = out["up"], id(t["asked"])
        came = "x" if "x" in t["asked"][1] else "A"
        deeds = self.deeds(t, slots, mind, up, root)
        way = [root, *self.path(up, root, slots[asked, came])]
        side = list(way) if (asked, "r0") in slots else [root, *self.path(up, root, slots[asked, "B"])] if (asked, "B") in slots else []
        deep = len(t["way"])
        for i, (s, a, b) in enumerate(t["way"]):
            way += [slots[id(s), a], *self.path(up, slots[id(s), a], slots[id(s), b])]
            if (asked, "r0") in slots:          # while it goes through one sentence, the other place is at what is asked of it
                side += self.path(up, side[-1], slots[asked, f"r{deep - 1 - i}"])
                side += [side[-1]] * (len(way) - len(side))
        if t["asked"][1].get("x") != t["way"][0][0][1].get("x"):
            way = way[:1]                       # no link leads from "animal" to "dog": there is no way for one that only goes along links
            side = []
        if t["answer"] in mind:
            way.append(mind[t["answer"]])
            named, row, w = False, self.says[t["answer"]], -1
        else:
            end = slots[id(t["way"][-1][0]), t["way"][-1][2]]
            named, row, w = True, out["row"][end], who[t["answer"].lower() if t["answer"] not in who else t["answer"]]
            assert out["who"][end] == w
        side = (side + [side[-1]] * len(way))[:len(way)] if side else [-1] * len(way)
        out.update(way=way, side=side, deeds=deeds, slot=[0 if t["answer"] in mind else slots[asked, "first"] - root], say_kind=[NAMED if named else MEANT, END], say_row=[row, 0], say_who=[w, -1], say_rel=[REL_ID["ROOT"], 0], say_up=[-1, -1], say_tag=[TAG_ID["PROPN" if named else "X"], 0])
        return dict(out)


def cheats(ps) -> dict:
    """What can be had without going step by step: both of a pair right for one who says the name that comes last, first, nearest to what is asked about, or always the same."""
    got = defaultdict(list)
    for p in ps:
        for how in ("last name", "first name", "name nearest before", "name nearest after", "always yes", "always unknown"):
            ok = []
            for t in p:
                texts = [text_of(s) for s in t["told"]]
                names = [(i, w) for i, s in enumerate(t["told"]) for k, w in s[1].items() if k in "AB"]
                about = t["asked"][1].get("x", t["asked"][1].get("A"))
                at = max((i for i, s in enumerate(t["told"]) if about in s[1].values()), default=0)
                near = {"last name": names[-1:], "first name": names[:1], "name nearest before": [x for x in names if x[0] <= at and x[1] != about][-1:], "name nearest after": [x for x in names if x[0] >= at and x[1] != about][:1]}.get(how)
                ok.append((near[0][1] if near else "") == t["answer"] if near is not None else t["answer"] == how.split()[-1])
            got[how].append(all(ok))
    return {k: round(sum(v) / len(v), 3) for k, v in got.items()}


def make(pairs: int, tests: int, seed: int = 0) -> Dict[str, list]:
    out = {}
    for i, (name, part, ks, n) in enumerate((("train", "train", EASY, pairs), ("1 to 3 steps", "new", EASY, tests), ("4 to 6 steps", "new", HARD, tests))):
        rng = random.Random(seed + i)
        s = Steps(part, rng)
        out[name] = [(kind, k, s.pair(kind, k)) for j in range(n) for kind, k in [(KINDS[j % len(KINDS)], ks[j // len(KINDS) % len(ks)])] if not (kind == "how it is" and ks is HARD)]
    return out


def told_plainly(num: Numbers, path) -> dict:
    """Every point of the puzzles as the numbers of the readable space (scripts of USVS 5): the basic dimensions of the small words, then the qualities and broad kinds.
    -> {"dims": names, "place" [P, D], "near" [P, D], "within" [P, P]}"""
    from naomi.memory import usual
    z = np.load(path) if isinstance(path, str) else path        # or the same, read already; ``at``: which row each meaning is
    basic, at, u = [i for i, a in enumerate(num.usvs.axes) if ":" not in a], z["at"] if "at" in z else {str(s): i for i, s in enumerate(z["meanings"])}, num.usvs
    of, K, P = {a: n for n, a in enumerate(basic)}, len(basic), len(num.points)
    zp, zn, q = z["place"], z["near"], int(z["qualities"])
    D = K + zp.shape[1]
    place, near = np.zeros((P, D), np.float32), np.zeros((P, D), np.float32)
    def one(sense, share, p, n):
        if sense in at:
            v, w = zp[at[sense]].astype(np.float32), zn[at[sense]].astype(np.float32)
            p[K:] += share * v
            n[K:] += share * w / max(1e-6, float(np.linalg.norm(w)))
        else:
            for a, v in zip(*(u.sparse(sense) or ((), ()))):            # a small word, or one that somebody made up
                if int(a) in of:
                    p[of[int(a)]] += share * v
                    n[of[int(a)]] += share * v
    def form(f, p, n):
        for d, v in f:
            p[of[u._axis_index[d]]] += v
            n[of[u._axis_index[d]]] += 0.5 * v
    done = set()
    def fill(key):
        r = num.at[key]
        if r == 0 or r in done or key[0] == "same":
            return
        p, n = place[r], near[r]
        if key[0] == "name":
            form(num.names.get(key[1], {}).items(), p, n)
        elif key[0] == "mix":
            for w, s in zip(usual(key[1], key[2]), key[2]):
                one(s, float(w), p, n)
            form(key[3], p, n)
        elif all(isinstance(x, (int, np.integer)) for x in key):
            return
        elif isinstance(key[0], str) and isinstance(key[1], tuple):
            one(key[0], 1.0, p, n), form(key[1], p, n)
        else:
            return
        done.add(r)
    for key in list(num.at):
        if isinstance(key, tuple) and len(key) > 1:
            fill(key)
    for key, r in num.at.items():                                       # several words said as one ("I don't know")
        if r and r not in done and isinstance(key, tuple) and all(isinstance(x, (int, np.integer)) for x in key):
            place[r], near[r] = sum(place[x] for x in key), sum(near[x] for x in key)
            done.add(r)
    place[:, K:] = np.sign(place[:, K:]) * np.abs(place[:, K:]) ** 0.5   # so that one far place does not drown the rest
    near /= np.maximum(np.linalg.norm(near, axis=1, keepdims=True), 1e-6)
    k = np.maximum(place[:, K + q:], 0)
    within = np.stack([np.minimum(k, k[j]).sum(1) / max(1e-6, float(k[j].sum())) for j in range(P)], 1).astype(np.float32)
    left = [k for k, r in num.at.items() if r and r not in done]
    print(f"{D} numbers a meaning; {len(done)} of {P - 1} points told plainly" + (f"; not: {left[:5]}" if left else ""))
    return {"dims": [u.axes[a] for a in basic] + [str(x) for x in z["names"]], "place": place.astype(np.float16), "near": near.astype(np.float16), "within": within.astype(np.float16)}


def pack(path: str, pairs: int, tests: int, plain: str = "") -> None:
    told, sets = Told(), make(pairs, tests)
    done = {name: [(kind, k, p, [told(t) for t in p]) for kind, k, p in ps] for name, ps in sets.items()}
    num, wide = told.num, max(len(g["row"]) for ps in done.values() for *_x, got in ps for g in got)
    def numbers(gs):
        steps = max(len(g["way"]) for g in gs)
        d = together([{f: v for f, v in g.items() if f not in ("way", "side", "deeds", "slot")} for g in gs], wide, 2)
        most = max(len(g["deeds"]) for g in gs)
        return {**d, "slot": np.array([g["slot"][0] for g in gs], dtype=np.int16), **{f: np.array([g[f] + [-1] * (steps - len(g[f])) for g in gs], dtype=np.int16) for f in ("way", "side")},
                **{f: np.array([[x[i] for x in g["deeds"]] + [-1] * (most - len(g["deeds"])) for g in gs], dtype=np.int16) for i, f in enumerate(("deed", "to"))}}
    df = np.bincount(num.usvs.sense_axis_idx, minlength=len(num.usvs.axes)).astype(np.float64)
    out = {"points": num.points, "usual": np.log((len(num.usvs.sense_ids) + 1.0) / (df + 1.0)).astype(np.float32), "meant": ~np.array(num.names_only), "axes": list(num.usvs.axes),
           "filled": {pos: sorted({mix for (w, p, _rel), (_row, mix, name) in told.frames.words.items() if p == pos and name is None}) for pos in {p for _w, p, _rel in told.frames.words}},
           "train": numbers([g for *_x, got in done["train"] for g in got]), "train kinds": [KINDS.index(kind) for kind, _k, _p, got in done["train"] for _g in got], "tests": {}}
    for name, ps in done.items():
        if name != "train":
            out["tests"][name] = {"numbers": numbers([g for *_x, got in ps for g in got]), "talks": [(kind, k, " ".join(map(text_of, t["told"])), text_of(t["asked"]), t["answer"]) for kind, k, p, _g in ps for t in p]}
            print(name, "without thinking:", cheats([p for _k, _n, p, _g in ps]))
    if plain:
        out["plain"] = told_plainly(num, plain)
    with gzip.open(path, "wb", compresslevel=3) as f:
        pickle.dump(out, f, protocol=4)
    print(f"{ {k: len(v) for k, v in done.items()} } pairs, {len(num.points)} points, up to {wide} nodes, ways of up to {out['train']['way'].shape[1] - 1} steps in training and "
          f"{max(v['numbers']['way'].shape[1] for v in out['tests'].values()) - 1} in the test, {out['train']['deed'].shape[1]} and {max(v['numbers']['deed'].shape[1] for v in out['tests'].values())} deeds; sentences read: {len(told.frames.frames) + 3}; {Path(path).stat().st_size / 1e6:.0f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true"), ap.add_argument("--pack", default=""), ap.add_argument("--pairs", type=int, default=30000), ap.add_argument("--tests", type=int, default=720), ap.add_argument("--plain", default="", help="the readable space: every meaning number by number as well")
    a = ap.parse_args()
    if a.pack:
        return pack(a.pack, a.pairs, a.tests, a.plain)
    s, r = Steps("new", random.Random(1)), Counter()
    for kind in KINDS:
        for t in s.pair(kind, 2):
            print(f"[{kind}, 2 steps]", " ".join(map(text_of, t["told"])), "|", text_of(t["asked"]), "->", t["answer"], "| through:", " ".join(text_of(w[0]) for w in t["way"]))


if __name__ == "__main__":
    main()
