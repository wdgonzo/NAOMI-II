"""Puzzles that take a known number of steps, to see whether a mind goes on step by step to more of them than it was trained on.

  python scripts/steps.py --show                  a few of them, with the right way through each
  python scripts/steps.py --pack FILE --pairs N   makes them numbers (as scripts/train_thinker.py does); nothing is trained

Four kinds: who has it (a thing in a thing in a thing that somebody has, or nobody said who), changed (the same, but one of them was moved since), who is it (the doctor of the
baker of Anna), more (is Anna taller than Peter?). Trained on 1 to 3 steps, tried on 4 to 6, with words never met in training. Every story is equally long however many steps the
question takes, so that length gives nothing away. They come in pairs with different right answers that differ in the question alone, or in which of two sentences came first."""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from train_thinker import FROM, ROOT, Numbers, read, together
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
                s = slot.get(n.token.lower()) if n.implied is None else None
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

    # A sentence is (frame, what stands where). Beside the story comes the way through it: [(sentence, slot where one comes in, slot where one goes out)].
    def inside(self, x, y):
        return self.r.choice(D["in"]), {"x": x, "y": y}

    def has(self, A, x):
        return self.r.choice(D["has"]), {"x": x, "A": A}

    def pair(self, kind: str, k: int) -> List[dict]:
        r, n = self.r, self.r.randint(*LONG)
        self.t, self.p = iter(r.sample(self.things, len(self.things))), iter(r.sample(self.people, len(self.people)))
        return getattr(self, kind.replace(" ", "_"))(k, n)

    def chain(self, k: int, known: bool = True):
        """k sentences, one leading to the next. -> ([things], somebody or None, sentences)"""
        x = [next(self.t) for _ in range(k + (not known))]
        A = next(self.p) if known else None
        return x, A, [self.inside(a, b) for a, b in zip(x, x[1:])] + ([self.has(A, x[-1])] if known else [])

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


KINDS = ("who has it", "changed", "who is it", "more than")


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
        way = [root, *self.path(up, root, slots[asked, came])]
        side = list(way) if (asked, "r0") in slots else [root, *self.path(up, root, slots[asked, "B"])] if (asked, "B") in slots else []
        deep = len(t["way"])
        for i, (s, a, b) in enumerate(t["way"]):
            way += [slots[id(s), a], *self.path(up, slots[id(s), a], slots[id(s), b])]
            if (asked, "r0") in slots:          # while it goes through one sentence, the other place is at what is asked of it
                side += self.path(up, side[-1], slots[asked, f"r{deep - 1 - i}"])
                side += [side[-1]] * (len(way) - len(side))
        if t["answer"] in mind:
            way.append(mind[t["answer"]])
            named, row, w = False, self.says[t["answer"]], -1
        else:
            named, row, w = True, out["row"][way[-1]], who[t["answer"].lower() if t["answer"] not in who else t["answer"]]
            assert out["who"][way[-1]] == w
        side = (side + [side[-1]] * len(way))[:len(way)] if side else [-1] * len(way)
        out.update(way=way, side=side, say_kind=[NAMED if named else MEANT, END], say_row=[row, 0], say_who=[w, -1], say_rel=[REL_ID["ROOT"], 0], say_up=[-1, -1], say_tag=[TAG_ID["PROPN" if named else "X"], 0])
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
                at = max(i for i, s in enumerate(t["told"]) if about in s[1].values())
                near = {"last name": names[-1:], "first name": names[:1], "name nearest before": [x for x in names if x[0] <= at and x[1] != about][-1:], "name nearest after": [x for x in names if x[0] >= at and x[1] != about][:1]}.get(how)
                ok.append((near[0][1] if near else "") == t["answer"] if near is not None else t["answer"] == how.split()[-1])
            got[how].append(all(ok))
    return {k: round(sum(v) / len(v), 3) for k, v in got.items()}


def make(pairs: int, tests: int, seed: int = 0) -> Dict[str, list]:
    out = {}
    for i, (name, part, ks, n) in enumerate((("train", "train", EASY, pairs), ("1 to 3 steps", "new", EASY, tests), ("4 to 6 steps", "new", HARD, tests))):
        rng = random.Random(seed + i)
        s = Steps(part, rng)
        out[name] = [(kind, k, s.pair(kind, k)) for j in range(n) for kind, k in [(KINDS[j % len(KINDS)], ks[j // len(KINDS) % len(ks)])]]
    return out


def pack(path: str, pairs: int, tests: int) -> None:
    told, sets = Told(), make(pairs, tests)
    done = {name: [(kind, k, p, [told(t) for t in p]) for kind, k, p in ps] for name, ps in sets.items()}
    num, wide = told.num, max(len(g["row"]) for ps in done.values() for *_x, got in ps for g in got)
    def numbers(gs):
        steps = max(len(g["way"]) for g in gs)
        d = together([{f: v for f, v in g.items() if f not in ("way", "side")} for g in gs], wide, 2)
        return {**d, **{f: np.array([g[f] + [-1] * (steps - len(g[f])) for g in gs], dtype=np.int16) for f in ("way", "side")}}
    df = np.bincount(num.usvs.sense_axis_idx, minlength=len(num.usvs.axes)).astype(np.float64)
    out = {"points": num.points, "usual": np.log((len(num.usvs.sense_ids) + 1.0) / (df + 1.0)).astype(np.float32), "meant": ~np.array(num.names_only), "axes": list(num.usvs.axes),
           "train": numbers([g for *_x, got in done["train"] for g in got]), "tests": {}}
    for name, ps in done.items():
        if name != "train":
            out["tests"][name] = {"numbers": numbers([g for *_x, got in ps for g in got]), "talks": [(kind, k, " ".join(map(text_of, t["told"])), text_of(t["asked"]), t["answer"]) for kind, k, p, _g in ps for t in p]}
            print(name, "without thinking:", cheats([p for _k, _n, p, _g in ps]))
    with gzip.open(path, "wb", compresslevel=3) as f:
        pickle.dump(out, f, protocol=4)
    print(f"{ {k: len(v) for k, v in done.items()} } pairs, {len(num.points)} points, up to {wide} nodes, ways of up to {out['train']['way'].shape[1] - 1} steps in training and "
          f"{max(v['numbers']['way'].shape[1] for v in out['tests'].values()) - 1} in the test; sentences read: {len(told.frames.frames) + 3}; {Path(path).stat().st_size / 1e6:.0f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true"), ap.add_argument("--pack", default=""), ap.add_argument("--pairs", type=int, default=30000), ap.add_argument("--tests", type=int, default=720)
    a = ap.parse_args()
    if a.pack:
        return pack(a.pack, a.pairs, a.tests)
    s, r = Steps("new", random.Random(1)), Counter()
    for kind in KINDS:
        for t in s.pair(kind, 2):
            print(f"[{kind}, 2 steps]", " ".join(map(text_of, t["told"])), "|", text_of(t["asked"]), "->", t["answer"], "| through:", " ".join(text_of(w[0]) for w in t["way"]))


if __name__ == "__main__":
    main()
