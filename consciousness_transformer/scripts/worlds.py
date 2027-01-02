"""Practice conversations of ten kinds, in pairs: one thing is changed, and the right reply changes with it (data/talks/worlds_<lang>.json has every word).

What is taught is what follows from what was told; every participant is drawn at random, so what is likely says nothing. A sentence is a frame and what
fills it. The encoder reads each frame once for each kind of filler, with stand-ins, and the words are then exchanged in the tree (``Read``): so hundreds of
words cost no reading, and the trees keep the encoder's faults.

  python scripts/worlds.py --show 2            python scripts/worlds.py --count 3000"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]


@lru_cache(maxsize=None)
def data(lang: str = "en") -> dict:
    d, deep, ops = (json.loads((ROOT / "data" / "talks" / f"{x}_{lang}.json").read_text(encoding="utf-8")) for x in ("worlds", "deep", "ops"))
    for name, three in ops["persons"].items():                  # "(I/You/{A}) (am/are/is) {j}.": one frame for me, one for you, one for somebody else
        for k, frames in three.items():
            for i in range(3):
                ops[k][f"pe {name} {i}"] = [re.sub(r"\(([^()]*/[^()]*)\)", lambda m: m[1].split("/")[i], f) for f in frames]
    for more in (deep, ops):
        for k in ("said", "asked", "reply"):
            assert not d[k].keys() & more[k].keys()
            d[k].update(more[k])
    d["openers"]["not"] += [*ops["said"], *ops["asked"]]        # there are many kinds of them, and each opener would make every one a sentence more to read
    for k in ("pronouns", "stand"):
        d[k].update(ops[k])
    return {**d, "deep": deep, "ops": ops}


@dataclass(frozen=True)
class P:
    """Somebody."""
    word: str
    cat: str                    # she, he: names; fem, mal, people: "the queen"
    sex: str = ""


@dataclass(frozen=True)
class N:
    """A thing, a place, a kind, or a word for what something is like."""
    word: str
    cat: str
    like: str = ""              # "red" in "the red ball"


@dataclass(frozen=True)
class S:
    frame: str
    fill: Tuple[Tuple[str, object], ...]
    key: str = ""
    real: bool = False          # it is read as it stands, with its own words, too: they may be taken for other words


@dataclass
class Talk:
    said: List[S]
    asked: S
    reply: S
    kind: str
    needs: tuple = ()           # for each of ``said``: 1 it takes this to know the reply, -1 it does not, 0 nothing is known of that


@lru_cache(maxsize=None)
def many(w: str, lang: str = "en") -> str:
    from naomi.decoder import SAYS_ID, paradigms
    f = paradigms(lang).forms("NOUN", w)
    k = SAYS_ID["Number=Plur"]
    best = [(f.says[i][k] > 0.5, f.count[i], x) for i, x in enumerate(f.words)] if f else []
    return max(best)[2] if best and max(best)[0] else w


def text_of(s: S, lang: str = "en") -> str:
    d, fill = data(lang), dict(s.fill)

    def put(m):
        v, how = fill[m[1]], m[2] or ""
        if isinstance(v, P):
            if how in ("s", "o"):
                return d["pronouns"][v.sex][how == "o"]
            return v.word if v.cat in d["pronouns"] else f"{d['spelling']['the']} {v.word}"
        if isinstance(v, N):
            w = " ".join(x for x in (v.like, many(v.word, lang) if how in ("s", "S") else v.word) if x)
            if how in ("a", "A"):
                a = d["spelling"]["a"][w[0] in d["spelling"]["an"]]
                return f"{a.capitalize() if how == 'A' else a} {w}"
            return w[0].upper() + w[1:] if how == "S" else w
        return v
    t = re.sub(r"\{(\w)(?:\.(\w))?\}", put, s.frame)
    return re.sub(r"(^|[.!?] )(\w)", lambda m: m[1] + m[2].upper(), t)


class Read:
    """S -> Tree. ``frames``: what has to be read by the encoder, once."""

    def __init__(self, trees: Dict[str, object], lang: str = "en"):
        self.trees, self.lang = trees, lang

    @staticmethod
    def shape(s: S, lang: str = "en") -> Tuple[S, Dict[str, tuple]]:
        """(the sentence with stand-ins, {word that stands in: (the word itself, how it stands there)})"""
        stand, met, fill, swap, same = data(lang)["stand"], Counter(), {}, {}, {}
        for slot, v in s.fill:
            used = re.findall(r"\{%s(?:\.(\w))?\}" % slot, s.frame)
            if not used:
                continue
            if isinstance(v, (P, N)) and v in same and "s" not in used:       # the same thing twice has one that stands in for it
                fill[slot] = same[v]
            elif isinstance(v, (P, N)):
                c = stand[v.cat][met[v.cat]]
                met[v.cat] += 1
                if isinstance(v, P):
                    fill[slot] = P(c, v.cat, v.sex)
                else:
                    a = ""
                    if v.like:
                        a = stand["adj"][met["adj"]]
                        met["adj"] += 1
                        swap[a] = v.like
                    fill[slot] = N(c, v.cat, a)
                    if "s" in used:
                        swap[many(c, lang)] = many(v.word, lang)
                swap[c.lower()], same[v] = v.word.lower(), fill[slot]
            else:
                fill[slot] = v
        return S(s.frame, tuple(sorted(fill.items()))), swap

    def __call__(self, s: S) -> list:
        """[Tree], one for each sentence of the frame."""
        shape, swap = self.shape(s, self.lang)
        return self.exchanged(self.trees[text_of(shape, self.lang)], swap)

    def exchanged(self, trees, swap) -> list:
        """The same trees with the words of ``shape`` in them"""
        from naomi.reader import make_node
        from naomi.tree import copy_tree, walk
        out = []
        for t in trees:
            t = copy_tree(t)
            for n, _d, _p in walk(t.root):
                if n.implied is None and n.token in swap:
                    m = make_node(n.rel, swap[n.token], n.token_index, n.pos, None, list(n.subtypes), self.lang, strict_pos=True)
                    n.token, n.lemma, n.senses, n.kind, n.form, n.also = m.token, m.lemma, m.senses, m.kind, {**m.form, **{d: v for d, v in n.form.items() if n.helpers and d not in m.form}}, []
            out.append(t)
        return out


class Worlds:
    """``part``: "train", or "new" for the quarter of the words that training never shows."""

    def __init__(self, part: str = "train", lang: str = "en", phrasing: str = "train", wide: bool = False, only: tuple = ()):
        """``only``: these kinds of talks and no others.

        ``wide``: with the words of data/talks/wide_<lang>.json and the ways of saying things of ways_<lang>.json as well, which are for practice alone.

        ``phrasing``: "new" for the ways of saying things that training never shows, wherever there is one."""
        d = data(lang)
        self.d, self.lang, self.phrasing, self.new_words = d, lang, phrasing, part == "new"

        def cut(x):
            if isinstance(x, dict):
                return {k: cut(v) for k, v in x.items()}
            new = x[3::4] or x
            return new if part == "new" else [y for i, y in enumerate(x) if i % 4 != 3]
        self.w = cut({k: v for k, v in d["words"].items() if k not in ("number", "day", "color", "more", "verb", "doing", "job")})
        self.w.update({k: d["words"][k] for k in ("number", "day", "color", "more", "verb", "doing", "job")})
        self.ways = {}
        if wide:
            assert phrasing == "train"
            self.ways = json.loads((ROOT / "data" / "talks" / f"ways_{lang}.json").read_text(encoding="utf-8"))
            assert part == "train"
            more = json.loads((ROOT / "data" / "talks" / f"wide_{lang}.json").read_text(encoding="utf-8"))
            self.w.update({k: self.w[k] + v for k, v in more.items() if k in self.w})
        self.groups = [getattr(self, g) for g in ("told", "elsewhere", "pronouns", "time", "change", "two_facts", "nobody_said", "meaning", "known", "talk", "story")]
        self.groups = [getattr(self, g) for g in only] or self.groups

    # ---- drawing: nothing twice in one pair
    def start(self, rng):
        self.r, self.used, self.chosen = rng, set(), {}

    def one(self, xs, key=str):
        for _ in range(500 if xs else 0):
            x = self.r.choice(xs)
            if key(x) not in self.used:
                self.used.add(key(x))
                return x
        raise RuntimeError("out of words")

    def who(self, sex="", plain=0.3) -> P:
        sex = sex or self.r.choice(("she", "he"))
        cat = sex if self.r.random() > plain else {"she": "fem", "he": "mal"}[sex]
        return P(self.one(self.w[cat]), cat, sex)

    def thing(self, like=0.3) -> N:
        return N(self.one(self.w["things"] + self.w["animals"]), "thing", self.one(self.w["adj"]) if self.r.random() < like else "")

    def place(self, like=0.0) -> N:
        return N(self.one(self.w["places"]), "place", self.one(self.w["adj"]) if self.r.random() < like else "")

    def state(self) -> N:
        return N(self.one(self.w["state"]), "state")

    def kind(self) -> Tuple[N, N]:
        """(a kind, one of it)"""
        k = self.one(list(self.w["kinds"]))
        return N(k, "kind"), N(self.one(self.w["kinds"][k]), "kind")

    def _say(self, where, key, fill) -> S:
        frames = self.d[where][key]
        kept = frames[3::4]
        frames = kept if kept and self.phrasing == "new" else [x for i, x in enumerate(frames) if i % 4 != 3] + self.ways.get(where, {}).get(key, [])
        plain = bool(self.ways) and self.r.random() < 0.35      # among so many ways the plainest, which comes first and is how people talk, was hardly ever met
        k = self.chosen.setdefault((where, key), 0 if plain else self.r.randrange(len(frames)))         # said the same way in both of a pair
        frame, openers = frames[k], self.d["openers"].get(where)
        if openers and key not in self.d["openers"]["not"]:         # "By the way, ...": changes nothing
            openers = openers[3::4] if self.phrasing == "new" else [x for i, x in enumerate(openers) if i % 4 != 3]
            o = self.chosen.setdefault((where, key, "opener"), self.r.choice(openers) if self.r.random() < 0.1 else "")
            if o:
                frame = o + (frame if frame[:2] in ("I ", "I'") else frame[0].lower() + frame[1:])
        return S(frame, tuple(sorted(fill.items())), key)

    def s(self, key, **f):
        return self._say("said", key, f)

    def q(self, key, **f):
        return self._say("asked", key, f)

    def a(self, key, **f):
        out = self._say("reply", key, f)
        return replace(out, frame=out.frame.replace("{A.s}", "{A}")) if isinstance(f.get("A"), P) and f["A"].sex == "it" else out      # a thing is called by its name, in all talks alike

    # ---- the ten kinds; each gives two (said, asked, reply)
    def told(self):
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, x, y = self.who(), self.who(), self.thing(), self.thing()
        v, u, w = self.one(self.w["verb"], lambda t: t[0])
        f, turn = dict(v=v, u=u, w=w), r.randrange(9)
        if turn == 0:
            i, j = self.one(self.w["adj"]), self.one(self.w["adj"])
            p, z = N(x.word, "thing", i), N(x.word, "thing", j)
            return [([s("hasa", A=c, x=p), s("hasa", A=d, x=z)], q("whohas", x=p), a("has", A=c, x=p)) for c, d in ((A, B), (B, A))]
        if turn == 1:
            how = r.choice(("act", "pas"))
            return [([s(how, A=c, x=x, **f)], q("whodid", x=x, **f), a("did", A=c, x=x, **f)) for c in (A, B)]
        if turn == 2:
            how = r.choice(("act", "pas"))
            return [([s(how, A=A, x=z, **f)], q("whatdid", A=A, **f), a("sdid", A=A, x=z, **f)) for z in (x, y)]
        if turn == 3:
            return [([s("notact", A=A, x=x, **f)], q("did", A=A, x=x, **f), a("no did", A=A, x=x, **f)), ([s("act", A=A, x=x, **f)], q("did", A=A, x=x, **f), a("yes did", A=A, x=x, **f))]
        if turn == 4:
            how = r.choice(("to", "topas"))
            if r.random() < 0.5:
                return [([s(how, A=c, B=d, **f)], q("whowas", **f), a("was", B=d, **f)) for c, d in ((A, B), (B, A))]
            C = self.who()
            return [([s(how, A=c, B=C, **f)], q("whoto", B=C, **f), a("to", A=c, B=C, **f)) for c in (A, B)]
        if turn == 5:
            p, (n, _), (m, _) = self.place(), *r.sample(self.w["number"][1:], 2)
            return [([s("count", n=c, x=x, p=p, A=A)], q("howmany", x=x, p=p), a("count", n=c, x=x)) for c in (n, m)]
        if turn == 6:
            g, e = self.one(self.w["doing"], lambda t: t[0])
            two = [("whylose", "lost", dict(x=x)), ("whyfind", "found", dict(x=x)), ("whyis", "wasj", dict(j=self.state())), ("whylose", "lost", dict(x=y)), ("whyis", "wasj", dict(j=self.state()))]
            return [([s(k, A=A, d=g, **more)], q("why", A=A, e=e, d=g if turn == 6 else d), a(b, A=A, **more)) for k, b, more in r.sample(two, 2)]
        if turn == 7:
            return [([s("nobody", x=x, **f)], q("did", A=A, x=x, **f), a("no nobody", x=x, **f)), ([s("everybody", x=x, **f)], q("did", A=A, x=x, **f), a("yes all", x=x, **f))]
        v2 = self.one(self.w["verb"], lambda t: t[0])
        g = dict(v=v2[0], u=v2[1], w=v2[2])
        return [([s("act", A=c, x=x, **f), S(self.d["said"]["act"][0], tuple(sorted(dict(A=d, x=y, **g).items())))], q("whatdid", A=c, **f), a("sdid", A=c, x=x, **f)) if c is A else
                ([s("act", A=c, x=x, **f), S(self.d["said"]["act"][0], tuple(sorted(dict(A=d, x=x, **f).items())))][:1] + [s("act", A=d, x=y, **f)], q("whatdid", A=A, **f), a("sdid", A=A, x=y, **f)) for c, d in ((A, B), (B, A))]

    def elsewhere(self):
        s, q, a, r = self.s, self.q, self.a, self.r
        A, x, y, p, z = self.who(), self.thing(), self.thing(), self.place(0.2), self.place(0.2)
        turn = r.randrange(7)
        if turn < 2:
            how = r.choice(("in", "go"))
            return [([s(how, A=A, p=c)], q("in", A=A, p=p), a("yes in" if c is p else "no in", A=A, p=c)) for c in (z, p)]
        if turn == 2:
            return [([s("live", A=A, p=c)], q("live", A=A, p=p), a("yes live" if c is p else "no live", A=A, p=c)) for c in (z, p)]
        if turn == 3:
            i, j = r.sample(self.d["where"], 2)
            return [([s("xat", x=x, r=c, y=y)], q("xat", x=x, r=i, y=y), a("yes xat" if c is i else "no xat", x=x, r=c, y=y)) for c in (j, i)]
        if turn == 4:
            i, j = (N(c, "adj") for c in r.sample(self.w["color"], 2))
            x = N(x.word, "thing")
            return [([s("color", x=x, c=c)], q("color", x=x, c=i), a("yes xis" if c is i else "no xis", x=x, j=c)) for c in (j, i)]
        if turn == 5:
            e, (i, j) = r.choice(self.d["events"]), r.sample(self.w["day"], 2)
            return [([s("event", e=e, D=c)], q("event", e=e, D=i), a("yes event" if c is i else "no event", e=e, D=c)) for c in (j, i)]
        i, j = self.opposite()
        x = N(x.word, "thing")
        return [([s("xis", x=x, j=c)], q("xis", x=x, j=i), a("yes xis" if c is i else "no xis", x=x, j=c)) for c in (j, i)]

    def opposite(self):
        pair = list(self.one(self.w["opposite"], lambda t: t[0]))
        self.r.shuffle(pair)
        return tuple(N(w, "state") for w in pair)

    def pronouns(self):
        s, q, a, r = self.s, self.q, self.a, self.r
        A = self.who()
        B, x, y, p, z = self.who("he" if A.sex == "she" else "she"), self.thing(), self.thing(), self.place(), self.place()
        pro, turn = (lambda t: S(t.frame.replace("{A}", "{A.s}"), t.fill)), r.randrange(9)
        if turn == 0:
            return [([s("in", A=A, p=c)], pro(q("in", A=A, p=p)), a("yes in" if c is p else "no in", A=A, p=c)) for c in (p, z)]
        if turn == 1:
            return [([s("in" if r.random() < 0 else "go", A=A, p=c)], pro(q("where", A=A)), a("in", A=A, p=c)) for c in (p, z)]
        if turn == 2:
            v, u, w = self.one(self.w["verb"], lambda t: t[0])
            f = dict(v=v, u=u, w=w)
            return [([s("act", A=A, x=c, **f)], pro(q("whatdid", A=A, **f)), a("sdid", A=A, x=c, **f)) for c in (x, y)]
        if turn == 3:
            C = self.who(B.sex)
            return [([s("find", A=A, x=x), S(self.d["said"]["give"][0].replace("{A}", "{A.s}"), tuple(sorted(dict(A=A, B=c, x=x).items())), "give")], q("whohas", x=x), a("has", A=c, x=x)) for c in (B, C)]
        if turn == 4:
            j, how = self.state(), r.choice(("calls", "meets"))
            return [([s(how, A=A, B=B, C=c, j=j)], q("whowasj", j=j), a("nwasj", A=c, j=j)) for c in (A, B)]
        if turn == 5:
            return [([s("hasa", A=A, x=c)], pro(q("hasa", A=A, x=x)), a("yes hasa", A=A, x=x) if c is x else a("? hasa", A=A, y=c)) for c in (x, y)]
        if turn == 6:
            return [([s("hasa", A=A, x=c)], pro(q("whathas", A=A)), a("hasa", A=A, x=c)) for c in (x, y)]
        if turn == 7:
            C, j = self.who(A.sex), self.state()
            return [([s("both", A=A, B=B, p=p, j=j)], q("wasj", A=B, j=j), a("yes were", j=j)), ([s("go", A=A, p=p), pro(s("was", A=A, j=j)), s("go", A=B, p=z)], q("wasj", A=B, j=j), a("? j", A=A, j=j))]
        C = self.who(A.sex)
        return [([s("in", A=A, p=p), s("in", A=C, p=z)], pro(q("where", A=A)), a("that", A=A, B=C)), ([s("in", A=A, p=p), s("in", A=B, p=z)], pro(q("where", A=A)), a("in", A=A, p=p))]

    def time(self):
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, x, y = self.who(), self.who(), self.thing(), self.thing()
        d, e = self.one(self.w["doing"], lambda t: t[0])
        turn = r.randrange(8)

        def order(first, then):                 # said either way round
            return s("bef", A=first, B=then, d=d, w=d) if way else s("aft", A=then, B=first, d=d)
        way = r.random() < 0.5
        if turn < 3:
            how = r.choice(("didbef", "didaft"))
            return [([order(f, t)], q(how, A=A, B=B, e=e, d=d), a("yes bef" if (f is A) == (how == "didbef") else "no bef", A=f, B=t, d=d)) for f, t in ((A, B), (B, A))]
        if turn == 3:
            how = r.choice(("first", "last"))
            return [([order(f, t)], q(how, d=d, e=e), a(how, A=f if how == "first" else t, d=d)) for f, t in ((A, B), (B, A))]
        if turn == 4:
            v, w = self.one(self.w["verb"], lambda t: t[0]), self.one(self.w["verb"], lambda t: t[0])
            how = r.choice(("lastdid", "firstdid"))
            out = []
            for (g, m), (h, n) in (((v, x), (w, y)), ((w, y), (v, x))):
                k, z = (h, n) if how == "lastdid" else (g, m)
                out.append(([s("act", A=A, x=m, v=g[0]), s("thenact", A=A, x=n, v=h[0])], q(how, A=A), a("sdid", A=A, x=z, v=k[0])))
            return out
        if turn == 5:
            i, j = (N(c, "people") for c in r.sample(self.w["job"], 2))
            return [([s("wasjob", A=A, k=c, l=g)], q("job", A=A), a("job", A=A, k=g)) for c, g in ((i, j), (j, i))]
        if turn == 6:
            return [([s("will", A=A, B=B)], q("visited", A=A, B=B), a("no visited", A=A, B=B)), ([s("did_", A=A, B=B)], q("visited", A=A, B=B), a("yes visited", A=A, B=B))]
        C, how = self.who(), r.choice(("first", "last"))
        return [([order(f, t), order(t, C)] if way else [order(t, C), order(f, t)], q(how, d=d, e=e), a(how, A=f if how == "first" else C, d=d)) if how == "first" else
                ([order(C, f), order(f, t)], q(how, d=d, e=e), a(how, A=t, d=d)) for f, t in ((A, B), (B, A))]

    def change(self):
        s, q, a, r = self.s, self.q, self.a, self.r
        A = self.who()
        B, C, x, y, p, z = self.who(), self.who(), self.thing(), self.thing(), self.place(), self.place()
        turn = r.randrange(9)
        if turn < 2:
            how = r.choice(("where", "in"))
            out = []
            for c, g in ((p, z), (z, p)):
                out.append(([s("in" if turn else "go", A=A, p=c), s("then", A=A, p=g)], q("where", A=A) if how == "where" else q("in", A=A, p=p), a("in", A=A, p=g) if how == "where" else a("yes in" if g is p else "no in", A=A, p=g)))
            return out
        if turn == 2:
            return [([s("give", A=A, B=c, x=x), S(self.d["said"]["give"][0], tuple(sorted(dict(A=c, B=g, x=x).items())))], q("whohas", x=x), a("has", A=g, x=x)) for c, g in ((B, C), (C, B))]
        if turn == 3:
            k = S(self.d["said"]["lose"][0].replace("{A}", "{A.s}"), (("A", A), ("x", x)))
            g = S(self.d["said"]["find"][0].replace("{A}", "{A.s}"), (("A", A), ("x", x)))
            return [([s("has", A=A, x=x), k], q("has", A=A, x=x), a("no lost", A=A, x=x)), ([s("lose", A=A, x=x), g], q("has", A=A, x=x), a("yes has", A=A, x=x))]
        if turn == 4:
            m = r.choice([m for m in self.d["make"] if m[3]])
            i, j, x = N(m[0], "state"), N(m[1], "state"), N(x.word, "thing")
            ask = r.choice((i, j))
            return [([s("xwas", x=x, j=was), s("make", A=A, m=done, x=x)], q("xis", x=x, j=ask), a("yes xis" if now is ask else "no xis", x=x, j=now)) for was, done, now in ((i, m[2], j), (j, m[3], i))]
        if turn == 5:
            i, j = (N(c, "adj") for c in r.sample(self.w["color"], 2))
            x = N(x.word, "thing")
            return [([s("wascolor", x=x, c=c), s("paint", A=A, x=x, c=g)], q("whatcolor", x=x), a("xis", x=x, j=g)) for c, g in ((i, j), (j, i))]
        if turn == 6:
            i, j = self.state(), self.state()
            return [([s("wasthen", A=A, j=c), s("isnow", A=A, j=g)], q("is", A=A, j=i), a("yes is" if g is i else "no is", A=A, j=g)) for c, g in ((i, j), (j, i))]
        if turn == 7:
            return [([s("put", A=A, x=x, y=y), s("takes", A=A, y=y, p=c)], q("wherex", x=x), a("xinp", x=x, p=c)) for c in (p, z)]
        return [([s("find", A=A, x=x), S(self.d["said"]["give"][0].replace("{A}", "{A.s}"), tuple(sorted(dict(A=A, B=B, x=x).items())))], q("has", A=A, x=x), a("no has", B=B, x=x)), ([s("find", A=A, x=x), S(self.d["said"]["give"][0].replace("{A}", "{A.s}"), tuple(sorted(dict(A=A, B=B, x=y).items())))], q("has", A=A, x=x), a("yes has", A=A, x=x))]

    def two_facts(self):
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, C, x, y, p, z = self.who(), self.who(), self.who(), self.thing(), self.thing(), self.place(), self.place()
        turn = r.randrange(12)
        k = N(self.one(self.w["made_up"]), "made") if r.random() < 0.4 else N(self.one(self.w["people"]), "people")
        if turn < 3:
            j, l = self.state(), N(self.one(self.w["people"]), "people")
            two = r.sample([("every", k, a("yes is", A=A, j=j)), ("no", k, a("no isnot", A=A, j=j)), ("some", k, a("? all", k=k, j=j)), ("every", l, a("?"))], 2)
            return [(self.mixed([s(how, k=g, j=j), s("isa", A=A, k=k)]), q("is", A=A, j=j), out) for how, g, out in two]
        if turn == 3:
            i, j = self.state(), self.state()
            return [([s("ifj", A=A, j=j, i=i), s("is", A=A, j=j)], q("is", A=A, j=i), a("yes is", A=A, j=i)), ([s("ifj", A=A, j=j, i=i), s("isnot", A=A, j=j)], q("is", A=A, j=i), a("?"))]
        if turn == 4:
            return [(self.mixed([s("xin", x=x, y=y, A=A), s("yin", y=y, p=c)]), q("xin", x=x, p=p), a("yes xinp" if c is p else "no xinp", x=x, p=c)) for c in (p, z)]
        if turn == 5:
            c = r.choice(self.w["more"])
            return [(self.mixed([s("more", A=f, B=B, c=c), S(self.d["said"]["more"][0], tuple(sorted(dict(A=B, B=t, c=c).items())))]), q("more", A=A, B=C, c=c), a("yes more" if f is A else "no more", A=f, B=t, c=c)) for f, t in ((A, C), (C, A))]
        if turn == 6:
            return [(self.mixed([s("only", k=k, p=p), s(how, A=A, k=k)]), q("enter", A=A, p=p), a(b, A=A, k=k)) for how, b in (("isa", "yes enter"), ("nota", "no enter"))]
        if turn == 7:
            v, u, w = self.one(self.w["verb"], lambda t: t[0])
            f = dict(v=v, u=u, w=w)
            return [([s("either", A=A, B=B, x=x, **f), s("notact", A=c, x=x, **f)], q("whodid", x=x, **f), a("did", A=g, x=x, **f)) for c, g in ((A, B), (B, A))]
        if turn == 8:
            return [(self.mixed([s("goes", A=A, B=B), S(self.d["said"]["go"][0], tuple(sorted(dict(A=B, p=c).items())))]), q("wherego", A=A), a("went", A=A, p=c)) for c in (p, z)]
        if turn > 9:                            # if one thing is so, another is
            (j, h), (i, _g) = self.opposite(), self.opposite()
            return [([s("xif", x=x, j=j, y=y, i=i), s("xis", x=x, j=c)], q("xis", x=y, j=i), a("yes xis", x=y, j=i) if c is j else a("?")) for c in (j, h)]
        A, B = self.who("he", 0), self.who("she", 0)
        C = self.who("", 0)
        return [(self.mixed([s(how, A=A, B=B), s("mother", B=B, C=C)]), q("kin", A=A, C=C), a(b, A=A, C=C)) for how, b in (("father", "grandfather"), ("brother", "uncle"))]

    def plainly(self):
        """What was asked is what was told that it is not; and two things or two people in one place. Not among the kinds that are drawn from unless it is asked for (``only``): the exams stay what they were"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, C, x, y, z, p, o = self.who(), self.who(), self.who(), self.thing(), self.thing(), self.thing(), self.place(0.2), self.place(0.2)
        turn = r.randrange(16)
        if turn < 2:
            j = self.state()
            return [([s("isnot", A=A, j=j)], q("is", A=A, j=j), a("no isnot", A=A, j=j)), ([s("is", A=A, j=j)], q("is", A=A, j=j), a("yes is", A=A, j=j))]
        if turn == 2:
            return [([s("nothave", A=A, x=x)], q("hasa", A=A, x=x), a("no hasnot", A=A, x=x)), ([s("hasa", A=A, x=x)], q("hasa", A=A, x=x), a("yes hasa", A=A, x=x))]
        if turn == 3:
            return [([s("notin", A=A, p=p)], q("in", A=A, p=p), a("no innot", A=A, p=p)), ([s("in", A=A, p=p)], q("in", A=A, p=p), a("yes in", A=A, p=p))]
        if turn == 4:
            return [([s("hastwo", A=A, x=x, y=c)], q("whathas", A=A), a("hastwo", A=A, x=x, y=c)) for c in (y, z)]
        if turn == 5:
            return [([s("hastwo", A=A, x=x, y=y)], q("hasa", A=A, x=y), a("yes hasa", A=A, x=y)), ([s("hasa", A=A, x=x)], q("hasa", A=A, x=y), a("? hasa", A=A, y=x))]
        if turn == 6:
            return [([s("twoin", A=A, B=B, p=p)], q("whoin", p=p), a("twoin", A=A, B=B, p=p)), ([s("in", A=A, p=p), s("in", A=B, p=o)], q("whoin", p=p), a("nin", A=A, p=p))]
        if turn == 7:
            return [([s("twoin", A=A, B=B, p=p), s("in", A=C, p=o)], q("in", A=B, p=p), a("yes in", A=B, p=p)), ([s("twoin", A=A, B=C, p=p), s("in", A=B, p=o)], q("in", A=B, p=p), a("no in", A=B, p=o))]
        if turn == 8:
            v, u, w = self.one(self.w["verb"], lambda t: t[0])
            return [([s("acttwo", A=A, x=x, y=c, v=v)], q("whatdid", A=A, v=v, u=u, w=w), a("sdidtwo", A=A, x=x, y=c, v=v)) for c in (y, z)]
        if turn > 10:
            x, y = (N(self.one([w for w in self.w["things"] + self.w["animals"] if w not in self.d["never_many"]]), "thing") for _ in range(2))
        if turn == 11:                          # that he likes dogs says nothing of cats
            return [([s("likes", A=A, x=c)], q("likes", A=A, x=x), a("yes likes", A=A, x=x) if c is x else a("? likes", A=A, x=y)) for c in (x, y)]
        if turn == 12:
            return [([s("likes", A=A, x=c)], q("whatlikes", A=A), a("likes", A=A, x=c)) for c in (x, y)] if r.random() < 0.5 else [([s("likes", A=c, x=x), s("likes", A=d, x=y)], q("wholikes", x=x), a("nlikes", A=c, x=x)) for c, d in ((A, B), (B, A))]
        if turn == 13:
            return [([s("notlikes", A=A, x=x)], q("likes", A=A, x=x), a("no notlikes", A=A, x=x)), ([s("likes", A=A, x=x)], q("likes", A=A, x=x), a("yes likes", A=A, x=x))]
        if turn == 14:
            return [([s("live", A=A, p=c)], q("wherelive", A=A), a("lives", A=A, p=c)) for c in (p, o)]
        if turn == 15:
            on = r.choice([w for w in self.d["where"] if " " not in w])
            return [([s("liveson", A=A, p=c, r=on)], q("wherelive", A=A), a("liveson", A=A, p=c, r=on)) for c in (p, o)]
        k, m = (N(self.one(self.w["people"]), "people") for _ in range(2))
        if turn == 9:
            return [([s("isa", A=A, k=c)], q("whatishe", A=A), a("isa", A=A, k=c)) for c in (k, m)]
        return [([s("isa", A=A, k=c)], q("isa", A=A, k=k), a("yes isa" if c is k else "no isa", A=A, k=c)) for c in (k, m)]

    def reasons(self):
        """Why somebody is where he is: from what people go there for, and that he is there; or nobody said. Drawn only if asked for (``only``)"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, p, o = self.who(), self.who(), self.place(), self.place()
        x, y = (N(self.one([w for w in self.w["things"] + self.w["animals"] if w not in self.d["never_many"]]), "thing") for _ in range(2))
        (_v, u, _w), (_g, h, _k) = self.one(self.w["verb"], lambda t: t[0]), self.one(self.w["verb"], lambda t: t[0])
        turn, how, buy = r.randrange(12), r.choice(("in", "go")), "buy"
        if turn > 8:                            # "for chips": what they do with them is not said
            there, ask = s(how, A=A, p=p), q("whyin", A=A, p=p) if r.random() < 0.7 else q("whythere", A=A)
            if turn == 11:
                return [([s("goesforx", p=c, x=x), there], q("whyin", A=A, p=p), a("wantsx", A=A, x=x) if c is p else a("?")) for c in (p, o)]
            return [(self.mixed([s("goesforx", p=p, x=c), there]), ask, a("wantsx", A=A, x=c)) for c in (x, y)]
        other = lambda *f: S(self.d["said"]["goesfor"][0], tuple(sorted(dict(zip("pux", f)).items())), "goesfor")
        if turn < 2:
            ask = q("whyin", A=A, p=p) if r.random() < 0.6 else q("whythere", A=A)
            return [(self.mixed([s("goesfor", p=p, u=u, x=c), s(how, A=A, p=p)]), ask, a("wants", A=A, u=u, x=c)) for c in (x, y)]
        if turn < 4:                            # one is known of each place: which is it?
            one, two = s("goesfor", p=p, u=u, x=x), other(o, h, y)
            return [([*self.mixed([one, two]), there], q("whyin", A=A, p=c), a("wants", A=A, u=g, x=z), [which, there]) for c, g, z, which in ((p, u, x, one), (o, h, y, two)) for there in [s(how, A=A, p=c)]]
        if turn == 4:
            there = s(how, A=A, p=p)
            return [([why, there], q("whyin", A=A, p=p), a("wants", A=A, u=u, x=x) if c is p else a("?"), [why, there] if c is p else [there]) for c in (p, o) for why in [s("goesfor", p=c, u=u, x=x)]]
        if turn == 5:                           # that he is there is no reason why
            ask = q("whythere", A=A) if r.random() < 0.5 else q("whyin", A=A, p=p)
            return [([*([s("goesfor", p=p, u=u, x=x)] if known else []), s(how, A=A, p=p)], ask, a("wants", A=A, u=u, x=x) if known else a("?")) for known in (True, False)]
        if turn < 8:                            # "that" is all that was said before
            return [([*([s(how, A=A, p=p)] if first else []), s("sells", p=p, x=c), s("thatwhy"), *([] if first else [s(how, A=A, p=p)])], q("whyin", A=A, p=p), a("wants", A=A, u=buy, x=c)) for first in (self.r.random() < 0.5,) for c in (x, y)]
        all_ = [s("sells", p=p, x=x), s("thatwhy"), s(how, A=A, p=p), s("in", A=B, p=o)]
        return [(all_, q("whyin", A=c, p=g), a("wants", A=c, u=buy, x=x) if c is A else a("?"), all_[:3] if c is A else all_[3:]) for c, g in ((A, p), (B, o))]

    def everyday(self):
        """Small things that people say and ask all the time, where one may be taken for the other: two who have the same kind of thing, two who are each like something, what something is called. Drawn only if asked for (``only``)"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, C, p = self.who(), self.who(), self.who(), self.place()
        x, y = (N(self.one([w for w in self.w["things"] + self.w["animals"] if w not in self.d["never_many"]]), "thing") for _ in range(2))
        again = lambda f, z: S(f.frame, tuple(sorted({**dict(f.fill), **z}.items())), f.key)         # said in the same way of somebody else
        turn, like = r.randrange(12), (lambda w: N(x.word, "thing", w.word))
        if turn < 3:                            # his is blue and hers is red
            c, e = (N(w, "adj") for w in (r.sample(self.w["color"], 2) if turn == 2 or r.random() < 0.6 else [z.word for z in self.opposite()]))          # what is green may be round as well
            one = s("hasa", A=A, x=like(c))
            two = again(one, dict(A=B, x=like(e))) if r.random() < 0.6 else s("ofisj", A=B, x=x, j=e)
            if turn == 2:
                return [([one, two], q("ofisj", A=who, x=x, j=c), a("yes ofisj" if who is A else "no ofisj", A=who, x=x, j=w), [which]) for who, w, which in ((A, c, one), (B, e, two))]
            return [([one, two], q("colorof", A=who, x=x), a("ofisj", A=who, x=x, j=w), [which]) for who, w, which in ((A, c, one), (B, e, two))] if c.word in self.w["color"] and e.word in self.w["color"] else \
                [([one, two], q("ofisj", A=B, x=x, j=w), a("yes ofisj" if w is e else "no ofisj", A=B, x=x, j=e), [two]) for w in (c, e)]
        if turn < 5:                            # who of them?
            i, j = self.state(), self.state()
            one = s("isj", A=A, j=i)
            two = again(one, dict(A=B, j=j))
            return [([one, two], q("whoisj", j=w), a("nisj", A=who, j=w), [which]) for who, w, which in ((A, i, one), (B, j, two))]
        if turn == 5:                           # of two things that were said of it one is asked about
            (g, h), c = self.opposite(), N(self.one(self.w["adj"]), "adj")
            one = s("xis", x=x, j=c)
            return [(self.mixed([one, two]), q("xis", x=x, j=g), a("yes xis" if e is g else "no xis", x=x, j=e), [two]) for e in (g, h) for two in [S(self.d["said"]["xis"][0], tuple(sorted(dict(x=x, j=e).items())), "xis")]]
        if turn == 6:
            c, e = (N(w, "adj") for w in r.sample(self.w["color"], 2))
            beside = [s("fav", A=A, j=N(self.one(self.w["color"]), "adj"))] if r.random() < 0.3 else []
            return [([l, *beside], q("myfav"), a("myfav", j=w), [l]) for w in (c, e) for l in [s("lovej", j=w)]]
        if turn < 9:                            # for milk, which is not many
            m, n = (N(self.one(self.d["never_many"]), "thing") for _ in range(2))
            there, ask = s(r.choice(("in", "go")), A=A, p=p), q("whyin", A=A, p=p) if r.random() < 0.7 else q("whythere", A=A)
            return [(self.mixed([f, there]), ask, a("wantsm", A=A, x=w), [f, there]) for w in (m, n) for f in [s("goesform", p=p, x=w)]]
        if turn < 11:
            x = N(self.one(self.w["animals"]), "thing")
            has = [s("hasa", A=C, x=x)] if r.random() < 0.6 else []
            return [([*has, f], q("nameof", x=x), a("called", x=x, B=n), [f]) for n in (self.who("", 0), self.who("", 0)) for f in [s("called", x=x, B=n)]]
        one = s("give", A=A, B=B, x=x)
        return [([f], q("whohas", x=x), a("has", A=g, x=x), [f]) for f, g in ((one, B), (again(one, dict(A=B, B=A)), A))]

    def gathered(self):
        """What a thing is like was said here and there: the thing with all of it on it was never said, and is put together. Drawn only if asked for (``only``)"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, x, y = self.who(), self.thing(0), self.thing(0)
        i, j, l, m = (N(self.one(self.w["adj"]), "adj") for _ in range(4))
        turn, out = r.randrange(4), []
        later = lambda c, z=x: S(self.d["said"]["xis"][0], tuple(sorted(dict(x=z, j=c).items())), "xis")
        known, first = r.random() < 0.5, r.random() < 0.5
        beside = [later(m, y)] if r.random() < 0.5 else []       # of another thing something is said too
        at = r.random()
        for c in (j, l):
            one, two, has = s("xis", x=x, j=i), later(c), s("has", A=A, x=x)
            all_ = [one, two] if turn < 2 else [one, has, two] if turn == 2 and first else [has, one, two] if turn == 2 else [has, two]
            need = list(all_)
            all_ = [*([s("isthere", x=x)] if known else []), *all_]
            k = int(at * (len(all_) + 1))
            all_[k:k] = beside
            out.append((all_, q("xlike", x=x) if turn < 2 else q("whichhas", A=A, x=x), a("xisboth", x=x, i=i, j=c) if turn < 2 else a("hasboth", A=A, x=x, i=i, j=c) if turn == 2 else a("hasthat", A=A, x=x, j=c), need))
        return out

    def concluded(self):
        """What a thing is like was not said at all, and is worked out from what was done with it and by whom. Who can do what is drawn anew each time: it can only be taken from what was told. Drawn only if asked for (``only``)"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, C, x = self.who(), self.who(), self.who(), self.thing(0)
        k, m = (N(self.one(self.w["people"]), "people") for _ in range(2))
        j, l, c = (N(self.one(self.w["adj"]), "adj") for _ in range(3))
        v, u, w = self.one(self.w["verb"], lambda t: t[0])
        f, turn, by_kind = dict(v=v, u=u, w=w), r.randrange(8), r.random() < 0.5
        rule = lambda g: [s("onlycan", j=g, k=k, **f), s("isa", A=A, k=k)] if by_kind else [s("onlyhe", j=g, A=A, **f)]
        act = s("act", A=A, x=x, **f)
        if turn < 3:
            return [(known, q("xlike", x=x), a("xis", x=x, j=g), known) for g in (j, l) for known in [self.mixed([*rule(g), act])]]
        if turn == 3:                           # somebody else did it, of whom nothing is known
            other = S(act.frame, tuple(sorted({**dict(act.fill), "A": B}.items())), act.key)
            return [(known, q("xis", x=x, j=j), b, known if d is act else [d]) for d, b in ((act, a("yes xis", x=x, j=j)), (other, a("?"))) for known in [self.mixed([*rule(j), d])]]
        if turn == 4:
            (g, h) = self.opposite()
            return [(known, q("xis", x=x, j=g), a("yes xis" if e is g else "no xis", x=x, j=e), known) for e in (g, h) for known in [self.mixed([*rule(e), act])]]
        if turn == 5:                           # that he did not do it tells nothing
            return [(known, q("xis", x=x, j=j), b, known if d is act else [d]) for d, b in ((act, a("yes xis", x=x, j=j)), (s("notact", A=A, x=x, **f), a("?"))) for known in [self.mixed([*rule(j), d])]]
        if turn == 6:                           # what was said of it and what follows, both on the one thing
            return [(known, q("xlike", x=x), a("xisboth", x=x, i=c, j=g), known) for g in (j, l) for known in [[s("xis", x=x, j=c), *self.mixed([*rule(g), act])]]]
        return [(known, q("whichhas", A=C, x=x), a("hasthat", A=C, x=x, j=g), known) for g in (j, l) for known in [[s("has", A=C, x=x), *self.mixed([*rule(g), act])]]]

    def chains(self):
        """What takes several steps, each written down: a thought is a sentence of its own, "Well, ...", said before the reply and read like any other. Drawn only if asked for (``only``)"""
        s, q, a, r = self.s, self.q, self.a, self.r

        def after(thoughts, last):
            """[(frame, what goes in)], the reply -> one reply, each with letters of its own"""
            fill, out = dict(last.fill), []
            free = iter(sorted(set("abcdefghijklmnopqrstuvwxyzBCDEFGHJKLMNOPQRSTUVWXYZ") - set(fill)))
            for frame, what in thoughts:
                to = {k: next(free) for k in what}
                out.append("Well, " + re.sub(r"\{(\w)", lambda m: "{" + to[m[1]], frame))
                fill.update({to[k]: v for k, v in what.items()})
            return S(" ".join([*out, last.frame]), tuple(sorted(fill.items())), last.key)
        turn, A = r.randrange(7), self.who()
        if turn < 3:                            # the key is in the box, the box in the bag, the bag in the garden
            n, p, o = r.choice((3, 3, 4)), self.place(), self.place()
            t = [N(self.thing(0).word, "thing") for _ in range(n)]
            inside, order = [s("xin", x=x, y=y, A=A) for x, y in zip(t, t[1:])], r.sample(range(n), n) if r.random() < 0.5 else list(range(n))
            ask, thoughts = r.random() < 0.5, [("the {x} is in the {y}.", dict(x=t[0], y=y)) for y in t[2:]]
            return [([[*inside, s("yin", y=t[-1], p=c)][i] for i in order], q("wherex", x=t[0]) if ask else q("xin", x=t[0], p=p), after(thoughts, a("xinp", x=t[0], p=c) if ask else a("yes xinp" if c is p else "no xinp", x=t[0], p=c))) for c in (p, o)]
        if turn < 5:                            # taller than one who is taller than one who is taller
            n, c = r.choice((4, 4, 5)), r.choice(self.w["more"])
            people = [A, *(self.who() for _ in range(n - 1))]
            order = r.sample(range(n - 1), n - 1) if r.random() < 0.5 else list(range(n - 1))
            out = []
            for line in (people, people[::-1]):
                told = [s("more", A=x, B=y, c=c) for x, y in zip(line, line[1:])]
                out.append(([told[i] for i in order], q("more", A=people[0], B=people[-1], c=c), after([("{A} is {c} than {B}.", dict(A=line[0], B=y, c=c)) for y in line[2:-1]], a("yes more" if line is people else "no more", A=line[0], B=line[-1], c=c))))
            return out
        k, l = (N(self.one(self.w["people"]), "people") for _ in range(2))      # bakers are happy, whoever is happy is rich
        j, g = self.state(), self.state()
        order = r.sample(range(3), 3)
        return [([[s("isa", A=A, k=c), s("every", k=k, j=j), s("whois", j=j, k=g)][i] for i in order], q("is", A=A, j=g), after([("{A.s} is {j}.", dict(A=A, j=j))], a("yes is", A=A, j=g)) if c is k else a("?")) for c in (k, l)]

    def library(self):
        """A page of facts about a few people who have two names each, as it lies in storage: one is asked about, or two that go together. Drawn only if asked for (``only``)"""
        s, q, a, r = self.s, self.q, self.a, self.r
        last = self.d["surnames"][3::4] if self.new_words else [x for i, x in enumerate(self.d["surnames"]) if i % 4 != 3]
        people = []
        for _ in range(r.randint(3, 5)):
            p = self.who("", 0.0)
            people.append(P(f"{p.word} {self.one(last)}", p.cat, p.sex))
        pages = [self.facts(p) for p in people]
        kinds = list(pages[0])
        told = [(i, k) for i in range(len(people)) for k in r.sample(kinds, r.randint(2, 4))]
        r.shuffle(told)
        said = {x: pages[x[0]][x[1]][0] for x in told}
        A, turn = people[0], r.randrange(6)
        mine = [k for i, k in told if i == 0]
        if turn < 2:                            # two things about the same one
            return [(list(said.values()), pages[0][k][1], pages[0][k][2], [said[0, k]]) for k in mine[:2]]
        if turn == 2:                           # the same of two people
            k = mine[0]
            i = r.randrange(1, len(people))
            said.setdefault((i, k), pages[i][k][0])
            return [(list(said.values()), pages[j][k][1], pages[j][k][2], [said[j, k]]) for j in (0, i)]
        if turn == 3:                           # it is there, or all but it
            k = mine[0]
            rest = [v for x, v in said.items() if x != (0, k)]
            return [(list(said.values()), pages[0][k][1], pages[0][k][2], [said[0, k]]), (rest, pages[0][k][1], a("?"), [])]
        c, d = (N(self.one(self.w["people"]), "people") for _ in range(2))      # what holds of all bakers holds of him, if he is one
        j = self.state()
        rule = s("every", k=c, j=j)
        out = []
        for is_ in (c, d):
            here = {x: v for x, v in said.items() if x != (0, "isa") and x != (0, "is")}
            what = s("isa", A=A, k=is_)
            line = [*here.values()]
            line.insert(len(line) // 2, rule), line.insert(len(line) // 3, what)
            out.append((line, q("is", A=A, j=j), a("yes is", A=A, j=j) if is_ is c else a("?"), [rule, what]))
        return out

    def facts(self, w) -> dict:
        """what can be said of somebody: kind -> (how it is told, what is asked, the reply)"""
        s, q, a, r = self.s, self.q, self.a, self.r
        p, x, j, k = self.place(), self.thing(0.2), self.state(), N(self.one(self.w["people"]), "people")
        y = N(self.one([t for t in self.w["things"] + self.w["animals"] if t not in self.d["never_many"]]), "thing")
        v, u, d = self.one(self.w["verb"], lambda t: t[0])
        z = self.thing(0)
        return {"in": (s(r.choice(("in", "go")), A=w, p=p), q("where", A=w), a("in", A=w, p=p)), "has": (s("hasa", A=w, x=x), q("whathas", A=w), a("hasa", A=w, x=x)),
                "isa": (s("isa", A=w, k=k), q("whatishe", A=w), a("isa", A=w, k=k)), "likes": (s("likes", A=w, x=y), q("whatlikes", A=w), a("likes", A=w, x=y)),
                "is": (s("is", A=w, j=j), q("is", A=w, j=j), a("yes is", A=w, j=j)), "act": (s("act", A=w, x=z, v=v, u=u, w=d), q("whatdid", A=w, v=v, u=u, w=d), a("sdid", A=w, x=z, v=v, u=u, w=d))}

    def crowded(self):
        """Many things about the same few people, and one of them is asked about. So that somebody is spoken of in a sentence does not say that it is the one. Drawn only if asked for (``only``)"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B = self.who(), self.who()

        his, hers = self.facts(A), self.facts(B)
        about = r.sample(list(his), r.randint(2, 4))
        other = r.sample(list(hers), r.randint(0, 2))
        told = [his[k][0] for k in about] + [hers[k][0] for k in other]
        r.shuffle(told)
        turn = r.randrange(4)
        if turn < 2:                            # two questions about the same talk
            return [(told, his[k][1], his[k][2], [his[k][0]]) for k in about[:2]]
        if turn == 2 and other:                 # the same of two people
            k = other[0]
            told = [*told, *([his[k][0]] if k not in about else [])]
            return [(told, x[k][1], x[k][2], [x[k][0]]) for x in (his, hers)]
        k = about[0]                            # it was said, or all else was
        rest = [x for x in told if x is not his[k][0]]
        return [(told, his[k][1], his[k][2], [his[k][0]]), (rest, his[k][1], a("?"), [])]

    def owned(self):
        """Whose thing is how: "the king's lamp"; what is so of all green lamps; and all that was said of one thing. Drawn only if asked for (``only``)"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B = self.who(), self.who()
        x = N(self.one([w for w in self.w["things"] + self.w["animals"] if w not in self.d["never_many"]]), "thing")
        (c, e), (i, j) = (N(w, "adj") for w in r.sample(self.w["color"], 2)), self.opposite()
        turn, like = r.randrange(11), (lambda w: N(x.word, "thing", w.word))
        if turn == 9:
            return [([s("myfav", j=w), *([s("fav", A=A, j=e)] if both else [])], q("myfav"), a("myfav", j=w)) for both in [r.random() < 0.5] for w in (c, N(next(k for k in self.w["color"] if k not in (c.word, e.word)), "adj"))]
        if turn == 10:
            one, two = s("fav", A=A, j=c), s("fav", A=B, j=e)
            return [([one, two], q("fav", A=who), a("fav", A=who, j=w), [which]) for who, w, which in ((A, c, one), (B, e, two))]
        if turn == 0:
            return [([s("hasa", A=A, x=like(w))], q("colorof", A=A, x=x), a("ofisj", A=A, x=x, j=w)) for w in (c, e)]
        if turn == 1:
            return [([s("hasa", A=A, x=like(w))], q("ofisj", A=A, x=x, j=c), a("yes ofisj" if w is c else "no ofisj", A=A, x=x, j=w)) for w in (c, e)]
        if turn == 2:
            one, two = s("ofisj", A=A, x=x, j=c), s("ofisj", A=B, x=x, j=e)
            return [([one, two], q("colorof", A=who, x=x), a("ofisj", A=who, x=x, j=w), [which]) for who, w, which in ((A, c, one), (B, e, two))]
        if turn == 3:
            return [([s("ofisj", A=A, x=x, j=w)], q("ofisj", A=A, x=x, j=i), a("yes ofisj" if w is i else "no ofisj", A=A, x=x, j=w)) for w in (i, j)]
        if turn < 6:                            # what holds of green ones holds of his, if that is green
            return [(self.mixed([s("allare", x=like(c), j=i), s("hasa", A=A, x=like(w))]), q("ofisj", A=A, x=x, j=i), a("yes ofisj", A=A, x=x, j=i) if w is c else a("?")) for w in (c, e)]
        if turn == 6:
            return [([s("xis", x=x, j=c), s("xis", x=x, j=w)], q("whatabout", x=x), a("xisboth", x=x, i=c, j=w)) for w in (i, j)]
        g, h, l = self.state(), self.state(), self.state()          # both are so, and only one was asked about; or nobody said
        one, two = s("is", A=A, j=g), s("whois", j=g, k=h)
        ask = r.choice((g, h))
        return [([one, two], q("is", A=A, j=ask), a("yes is", A=A, j=ask), [one] if ask is g else [one, two]), ([one_, two_], q("is", A=A, j=ask), a("?") if ask is h else a("yes is", A=A, j=g), [one_, two_] if ask is h else [one_])] if ask is h and (one_ := s("is", A=A, j=l)) and (two_ := two) else \
            [([one, two], q("is", A=A, j=g), a("yes is", A=A, j=g), [one]), ([s("isnot", A=A, j=g), two], q("is", A=A, j=g), a("no isnot", A=A, j=g), None)]

    # ---- more in one sentence, and more than one way to take it (data/talks/deep_<lang>.json). Each is drawn only if asked for (``only``)
    def part(self, xs) -> list:
        """What practice may use of a list, or what is kept back"""
        return (xs[3::4] or xs) if self.new_words else [x for i, x in enumerate(xs) if i % 4 != 3]

    def way(self, xs, key) -> str:
        """One way to say something; the same in both of a pair"""
        kept = xs[3::4]
        xs = kept if kept and self.phrasing == "new" else [x for i, x in enumerate(xs) if i % 4 != 3]
        return xs[self.chosen.setdefault(("way", key), self.r.randrange(len(xs)))]

    def joined(self, A, facts, B=None) -> S:
        """One sentence that tells all of ``facts`` [(what, {letter: what goes in})] of ``A``; with ``B`` the last is of them"""
        deep, r = self.d["deep"], self.r
        frame, fill, free = self.way(deep["joined"]["other" if B else str(len(facts))], "joined"), dict(A=A), iter("abcdefghijklmnopqrstuyCDEFGHIJKLMNOPQRSTUVWXYZ")
        if B:
            fill["B"] = B
        for i, (k, what) in enumerate(facts):
            to = {x: next(free) for x in what}
            frame = frame.replace(f"#{i}", re.sub(r"\{(\w)", lambda m: "{" + to[m[1]], self.way(deep["told"][k], ("told", i, k))))
            fill.update({to[x]: v for x, v in what.items()})
        return S(frame, tuple(sorted(fill.items())), "joined")

    def told_of(self, k) -> dict:
        """What goes into something that can be told of anybody"""
        w = self.w
        if k in ("has", "likes"):
            return {"has": "x", "likes": "w"}[k] and {("x" if k == "has" else "w"): N(self.one([x for x in w["things"] + w["animals"] if x not in self.d["never_many"]]), "thing", self.one(w["adj"]) if k == "has" and self.r.random() < 0.4 else "")}
        if k in ("live", "go"):
            return {"p" if k == "live" else "q": self.place()}
        if k == "act":
            v, u, done = self.one(w["verb"], lambda t: t[0])
            return dict(v=v, z=self.thing(0.3)), dict(v=v, u=u, w=done)
        return dict(j=self.state())

    def asks_for(self, A, k, what, other, verb) -> tuple:
        """(question, reply) that take ``what`` was told of ``A``; ``other``: what it is in the other of the pair, the first of them being asked about"""
        q, a = self.q, self.a
        if k == "has":
            return q("whathas", A=A), a("hasa", A=A, x=what["x"])
        if k == "live":
            return q("wherelive", A=A), a("lives", A=A, p=what["p"])
        if k == "go":
            return q("wherego", A=A), a("went", A=A, p=what["q"])
        if k == "act":
            return q("whatact", A=A, **verb), a("sdid", A=A, x=what["z"], **verb)
        if k == "likes":
            return q("whatlikes", A=A), a("likes", A=A, x=what["w"])
        return q("isj", A=A, j=other[0]["j"]), a("yes is", A=A, j=what["j"]) if what is other[0] else a("?")

    def long(self):
        """Much is told in one sentence, and one thing of it is asked about: of two or three that are told of one, of one of two people, of a thing that is this and that, or what follows from a part of it"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, turn = self.who(), self.who(), r.randrange(11)
        if turn < 6:
            ks, two = r.sample(list(self.d["deep"]["told"]), 2 if turn == 5 else r.choice((2, 3, 3))), turn == 5
            facts, verb, both = [], {}, []
            for k in ks:
                x = self.told_of(k)
                x, verb = x if k == "act" else (x, verb)
                facts.append((k, x))
            i = 0 if two else r.randrange(len(ks))
            k, one = facts[i]
            y = self.told_of(k)
            y = {**y[0], "v": one["v"]} if k == "act" else y
            beside = [self.joined(B if not two else A, [(m, x if m != "act" else x[0]) for m in r.sample(list(self.d["deep"]["told"]), 2) for x in [self.told_of(m)]])] if r.random() < 0.5 and not two else []
            self.chosen = {c: v for c, v in self.chosen.items() if c[0] != "way"}
            for what in (one, y):
                all_ = [*facts[:i], (k, what), *facts[i + 1:]]
                it = self.joined(A, all_, B if two else None)
                both.append((self.mixed([*beside, it]), *self.asks_for(A, k, what, (one, y), verb), [it]))
            return both
        x = self.thing(0)
        i, j, l = (N(self.one(self.w["adj"]), "adj") for _ in range(3))
        if turn == 6:                           # the dog is brown and very loud
            has = s("has", A=A, x=x)
            return [(said, q("whichhas", A=A, x=x), a("hasboth", A=A, x=x, i=i, j=c), said) for c in (j, l) for said in [self.mixed([has, s("isand", x=x, i=i, j=c)])]]
        if turn == 7:
            k = r.random() < 0.5
            return [([it], q("whichhas", A=A, x=x), a("hasboth", A=A, x=x, i=i, j=c), [it]) if k else ([it], q("xlike", x=x), a("xisboth", x=x, i=i, j=c), [it]) for c in (j, l) for it in [s("hasthat" if k else "isand", x=x, i=i, j=c, **({"A": A} if k else {}))]]
        if turn == 10:                          # down the road is not in it
            y = self.place() if r.random() < 0.5 else self.thing(0.3)
            return [([it], q("wherex", x=x), a("xat", x=x, r=c, y=y), [it]) for c in r.sample(self.part(self.d["deep"]["along"]), 2) for it in [s("along", x=x, r=c, y=y)]]
        v, u, w = self.one(self.w["verb"], lambda t: t[0])
        f, x = dict(v=v, u=u, w=w), self.thing(0.5)
        if turn == 8:                           # lifted with a finger: then it is light
            t, o = (N(self.one(self.part(self.d["deep"]["tools"])), "thing") for _ in range(2))
            rule = s("onlywith", j=j, f=t, **f)
            return [(said, q("xis", x=x, j=j), a("yes xis", x=x, j=j) if c is t else a("?"), said if c is t else [act]) for c in (t, o) for act in [s("actwith", A=A, x=x, f=c, **f)] for said in [self.mixed([rule, act])]]
        rest = [(m, self.told_of(m)) for m in r.sample(["has", "live", "go", "is", "likes"], r.choice((1, 2)))]          # what follows from it is in the middle of something else
        at = r.randint(0, len(rest))
        act = self.joined(A, [*rest[:at], ("act", dict(v=v, z=x)), *rest[at:]])
        return [(said, q("xlike", x=x), a("xis", x=x, j=c), said) for c in (j, l) for said in [self.mixed([s("onlyhe", j=c, A=A, **f), act])]]

    def sensed(self):
        """Words that are other words as well: who is called Will, and whoever is kind. Each is read as it stands, and may be taken wrongly; then the other way to take it is the one to go to"""
        q, a, r, deep = self.q, self.a, self.r, self.d["deep"]
        s = lambda key, **f: replace(self.s(key, **f), real=True)

        def name(sex):
            return P(self.one(self.part(deep["names"][sex])), sex, sex)
        if r.random() < 0.55:                   # any other talk, with its words as they stand
            return [(said_, replace(asked, real=True), reply, [x for x, y in zip(said_, was) if any(y is z for z in these[0])] if these and these[0] is not None else None)
                    for was, asked, reply, *these in r.choice((self.told, self.everyday, self.owned, self.gathered, self.two_facts, self.change))() for said_ in [[replace(x, real=True) for x in was]]]
        sex, turn = r.choice(("she", "he")), r.randrange(8)
        A, B, x, y, p, z = name(sex), name(r.choice(("she", "he"))), self.thing(), self.thing(), self.place(), self.place()
        if turn < 2:
            return [([s("myname", A=c)], q("myname"), a("name", A=c)) for c in (A, B)]
        if turn == 2:
            return [([s("has", A=c, x=x)], q("whohas", x=x), a("has", A=c, x=x)) for c in (A, B)]
        if turn == 3:
            return [([s("in", A=A, p=c)], replace(q("where", A=A), real=True), a("in", A=A, p=c)) for c in (p, z)]
        if turn == 4:
            v, u, w = self.one(self.w["verb"], lambda t: t[0])
            return [([s("act", A=c, x=x, v=v, u=u, w=w)], q("whodid", x=x, v=v, u=u, w=w), a("did", A=c, x=x, v=v, u=u, w=w)) for c in (A, B)]
        C, D = self.who(), self.who()
        j, g = (N(self.one(self.part(deep["also"])), "state") for _ in range(2))
        if turn < 7:
            return [([s("isj", A=C, j=c)], replace(q("isj", A=C, j=j), real=True), a("yes is", A=C, j=j) if c is j else a("? is", A=C, j=c)) for c in (j, g)]
        one, two = s("isj", A=C, j=j), s("isj", A=D, j=g)
        return [([one, two], replace(q("whoisj", j=w), real=True), a("nisj", A=c, j=w), [it]) for c, w, it in ((C, j, one), (D, g, two))]

    def swapped(self):
        """A saying means something of its own, which was told: what somebody did is put in those words, and it is the meaning that is asked about; or what was done in so many words"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, x = self.who(), self.thing(0)
        v, u, w = self.one(self.w["verb"], lambda t: t[0])
        (d, e), (g, h) = (self.one(self.w["doing"], lambda t: t[0]) for _ in range(2))
        f, turn = dict(v=v, u=u, w=w), r.randrange(8)
        act = s("act", A=A, x=x, **f)
        means = lambda d, e: s("means", x=x, d=d, e=e, **f)
        if turn < 3:
            return [(said, q("whatdo", A=A), a("actd", A=A, d=c), said) for c, k in ((d, e), (g, h)) for said in [self.mixed([means(c, k), act])]]
        if turn < 5:
            return [(said, q("dide", A=A, d=d, e=e), a("yes actd", A=A, d=d) if c == d else a("?"), said) for c, k in ((d, e), (g, h)) for said in [self.mixed([means(c, k), act])]]
        if turn == 5:                           # asked what it was that was done so, it is meant as it was said
            y = self.thing(0)
            return [(self.mixed([means(d, e), it]), q("whatact", A=A, **f), a("sdid", A=A, x=c, **f), [it]) for c in (x, y) for it in [s("act", A=A, x=c, **f)]]
        j, l, way = self.state(), self.state(), r.choice(self.part(self.d["deep"]["along"]))
        return [(said, q("isj", A=A, j=j), a("yes is", A=A, j=j) if c is j else a("?"), said) for c in (j, l) for said in [self.mixed([s("beingat", r=way, x=x, j=c), s("isat", A=A, r=way, x=x)])]]

    def newest(self):
        """What was said later holds, liking one more than another, needing something and not having it, where to go for it, and what a color is"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, x, y, turn = self.who(), self.who(), self.thing(0), self.thing(0), r.randrange(14)
        i, j = (N(w, "adj") for w in r.sample(self.w["color"], 2))
        if turn < 3:
            first = r.choice(("lovej", "myfav"))
            beside = [s("fav", A=A, j=N(self.one(self.w["color"]), "adj"))] if r.random() < 0.3 else []
            return [([s(first, j=c), *beside, it], q("myfav"), a("myfav", j=g), [it]) for c, g in ((i, j), (j, i)) for it in [s("nowfav", j=g)]]
        if turn == 3:
            return [([s("fav", A=A, j=c), it], q("fav", A=A), a("nfav", A=A, j=g), [it]) for c, g in ((i, j), (j, i)) for it in [s("anowfav", A=A, j=g)]]
        if turn < 6:
            before = r.random() < 0.6
            return [([*([s("lovej", j=g)] if before else []), it], q("myfav"), a("myfav", j=c), [it]) for c, g in ((i, j), (j, i)) for it in [s("morethan", j=c, l=g)]]
        if turn == 6:
            return [([it], q("fav", A=A), a("nfav", A=A, j=c), [it]) for c, g in ((i, j), (j, i)) for it in [s("amorethan", A=A, j=c, l=g)]]
        m, n = (N(self.one(self.part(self.d["deep"]["stuff"])), "thing") for _ in range(2))
        if turn == 7:
            return [([it], q("hasa", A=A, x=x), a("yes hasa" if k == "hasa" else "no needs", A=A, x=x), [it]) for k in ("hasa", "needs") for it in [s(k, A=A, x=x)]]
        if turn == 8:
            has = s("hasa", A=A, x=N(self.one(self.w["things"]), "thing"))
            return [([has, it], q("whatneed", A=A), a("needsx", A=A, x=c), [it]) for c in (x, y) for it in [s("needs", A=A, x=c)]]
        if turn == 9:
            return [([it], q("ofneed", A=A, x=x), a("ofneeds", A=A, x=x, m=c), [it]) for c in (m, n) for it in [s("ofneeds", A=A, x=x, m=c)]]
        if turn < 12:                           # of two places the one that has what is needed
            p, z = self.place(), self.place()
            one, two = s("placehas", p=p, m=m), S(self.d["said"]["placehas"][0], tuple(sorted(dict(p=z, m=n).items())), "placehas")
            return [([*self.mixed([one, two]), need], q("should", A=A, m=c), a("should", A=A, p=g), [it, need]) for c, g, it in ((m, p, one), (n, z, two)) for need in [s("needsm", A=A, m=c)]]
        k = self.one([k for k in self.w["kinds"] if k != "color"])
        c, color = i.word, "color"
        if turn == 12:
            return [([], replace(q("iscolor", c=c, k=N(g, "kind")), real=True), a("yes col" if g == color else "no col", c=c, k=N(color, "kind"))) for g in (color, k)]
        e = N(self.one(self.w["kinds"][k]), "kind")
        return [([], replace(q("whatcol", c=c), real=True), a("col", c=c, k=N(color, "kind"))), ([], q("whatis", x=e), a("being", x=e, k=N(k, "kind")))]

    # ---- the small words and turns that do something (data/talks/ops_<lang>.json), one by one and in short sentences. Each is drawn only if asked for (``only``)
    OPS = "opposed", "left_out", "supposed", "timed", "counted", "persons", "asked_before", "meant"

    def of_ops(self, *at) -> list:
        """What practice may use of a list of ops, or what is kept back"""
        x = self.d["ops"]
        for k in at:
            x = x[k]
        return self.part(x)

    def some(self) -> Tuple[P, str]:
        """Somebody or something that may be like this or that, and which of the two"""
        if self.r.random() < 0.55:
            return self.who("", 0.15), "who"
        return (P(self.one(self.w["things"]), "thing", "it") if self.r.random() < 0.8 else P(self.one(self.w["places"]), "place", "it")), "what"

    def other_ways(self, of, *words) -> N:
        """What somebody may be like that has nothing to do with ``words``: neither the same nor the opposite, nor by way of others"""
        d, near = self.d["ops"], {w.word for w in words}
        links = [p for k in ("opposite", "same", "never_both") for p in d[k][of]]
        while more := {w for p in links if near & set(p) for w in p} - near:
            near |= more
        return N(self.one([w for w in self.of_ops("plain", of) if w not in near]), "state")

    def two_of(self, kind, of, but=()) -> Tuple[N, N]:
        pair = list(self.one([p for p in self.of_ops(kind, of) if not set(p) & set(but)]))
        self.r.shuffle(pair)
        return N(pair[0], "state"), N(pair[1], "state")

    def countable(self) -> N:
        return N(self.one([w for w in self.w["things"] + self.w["animals"] if w not in self.d["never_many"]]), "thing")

    def both_of(self, told):
        """Two of these"""
        return self.r.sample(told, 2)

    def opposed(self):
        """What is so because it is the opposite, or the same in another word, or ruled out; and what "not" leaves open"""
        s, q, a, r = self.s, self.q, self.a, self.r
        turn, (A, of) = r.randrange(14), self.some()
        if turn < 3:                            # cold: is it hot?
            j, i = self.two_of("opposite", of)
            k = self.other_ways(of, j, i)
            return self.both_of([([s("op is", A=A, j=c)], q("op is", A=A, j=j), b) for c, b in ((j, a("yes is", A=A, j=j)), (i, a("no is", A=A, j=i)), (k, a("? is", A=A, j=k)))])
        if turn < 5:                            # glad: happy?
            j, g = self.two_of("same", of)
            k = self.other_ways(of, j, g)
            against = [p[p.index(w) ^ 1] for w in (j.word, g.word) for p in self.of_ops("opposite", of) if w in p]
            no = [(N(against[0], "state"), a("no is", A=A, j=N(against[0], "state")))] if against else []
            return [([s("op is", A=A, j=c)], q("op is", A=A, j=j), b) for c, b in ((g, a("yes is", A=A, j=j)), r.choice([*no, (k, a("? is", A=A, j=k))]))]
        if turn == 5:
            j, _i = self.two_of("opposite", of)
            return [([s("op not", A=A, j=j)], q("op is", A=A, j=j), a("no isnot", A=A, j=j)), ([s("op is", A=A, j=j)], q("op is", A=A, j=j), a("yes is", A=A, j=j))]
        if turn < 8:                            # not tall is not yet short
            j, i = self.two_of("opposite", of, self.d["ops"]["two_valued"])
            return self.both_of([([s("op not", A=A, j=j)], q("op is", A=A, j=i), a("? isnot", A=A, j=j)), ([s("op is", A=A, j=j)], q("op is", A=A, j=i), a("no is", A=A, j=j)), ([s("op is", A=A, j=i)], q("op is", A=A, j=i), a("yes is", A=A, j=i))])
        if turn < 11:                           # a rule with a not in it, of things that nobody would think of together
            A = A if A.cat != "place" else P(self.one(self.w["things"]), "thing", "it")
            j = self.other_ways(of)
            i = self.other_ways(of, j)
            k = self.other_ways(of, j, i)
            no, yes = ("op rule", "op yrule") if of == "who" else ("op thrule", "op thyrule")
            rule, said = s(no, j=j, i=i), (lambda c: s("op is", A=A, j=c))
            if turn == 8:
                return [(known, q("op is", A=A, j=i), b, known) for c, b in ((j, a("no isnot", A=A, j=i)), (k, a("?"))) for known in [self.mixed([rule, said(c)])]]
            if turn == 9:
                return [(known, q("op is", A=A, j=i), b, known) for it, b in ((rule, a("no isnot", A=A, j=i)), (s(yes, j=j, i=i), a("yes is", A=A, j=i))) for known in [self.mixed([it, said(j)])]]
            return [(known, q("op is", A=A, j=j), b, known) for c, b in ((i, a("no isnot", A=A, j=j)), (k, a("?"))) for known in [self.mixed([rule, said(c)])]]      # the other way round
        if turn == 11:
            j, i = self.two_of("opposite", of)
            return [([s("op is", A=A, j=c)], q("op which", A=A, j=j, i=i), a("o is", A=A, j=c)) for c in (j, i)]
        if turn == 12:                          # a horse is no cow, and what is red is not green
            k, m = (N(self.one(self.of_ops("apart")), "kind") for _ in range(2))
            A, g = self.who("", 0), self.other_ways("who")
            return self.both_of([([s("op isa", A=A, k=k)], q("op isa", A=A, k=m), a("no isa", A=A, k=k)), ([s("op isa", A=A, k=m)], q("op isa", A=A, k=m), a("yes isa", A=A, k=m)), ([s("op is", A=A, j=g)], q("op isa", A=A, k=m), a("? is", A=A, j=g))])
        if r.random() < 0.5:
            A = self.who("", 0.15)
            p, z, g = self.place(), self.place(), self.other_ways("who")
            return self.both_of([([s("op in", A=A, p=z)], q("op in", A=A, p=p), a("no in", A=A, p=z)), ([s("op in", A=A, p=p)], q("op in", A=A, p=p), a("yes in", A=A, p=p)), ([s("op is", A=A, j=g)], q("op in", A=A, p=p), a("? is", A=A, j=g))])
        A = P(self.one(self.w["things"]), "thing", "it")
        (c, e), g = (N(w, "adj") for w in r.sample(self.w["color"], 2)), N(self.one([w for w in self.of_ops("plain", "what") if w not in self.w["color"]]), "adj")
        return self.both_of([([s("op is", A=A, j=w)], q("op is", A=A, j=c), b) for w, b in ((c, a("yes is", A=A, j=c)), (e, a("no is", A=A, j=e)), (g, a("? is", A=A, j=g)))])

    def left_out(self):
        """Only, except, and everyone else"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, turn = self.who("", 0), self.who("", 0), r.randrange(14)
        j, x = N(self.one(self.of_ops("plain", "who")), "state"), self.countable()
        if turn == 0:
            return [([s("lo onlyhas", A=A, x=x)], q("op hasa", A=B, x=x), a("no onlyhas", A=A, x=x)), ([s("op hasa", A=A, x=x)], q("op hasa", A=B, x=x), a("? nhasa", A=A, x=x))]
        if turn == 1:
            one = [s("lo onlyhas", A=A, x=x)]
            return [(one, q("op hasa", A=B, x=x), a("no onlyhas", A=A, x=x)), (one, q("op hasa", A=A, x=x), a("yes hasa", A=A, x=x))]
        if turn == 2:
            return [([s("lo onlyhas", A=A, x=x)], q("lo whohas", x=x), a("onlyhas", A=A, x=x)), ([s("op hasa", A=A, x=x)], q("lo whohas", x=x), a("nhasa", A=A, x=x))]
        if turn == 3:
            return self.both_of([([s("lo onlyis", A=A, j=j)], q("op is", A=B, j=j), a("no isnot", A=B, j=j)), ([s("op is", A=A, j=j)], q("op is", A=B, j=j), a("? nis", A=A, j=j)), ([s("lo onlyis", A=B, j=j)], q("op is", A=B, j=j), a("yes is", A=B, j=j))])
        if turn < 6:
            out = [s("lo allbut", B=B, j=j)]
            return [(out, q("op is", A=B, j=j), a("no isnot", A=B, j=j)), (out, q("op is", A=A, j=j), a("yes is", A=A, j=j)) if turn == 4 else ([s("lo all", j=j)], q("op is", A=B, j=j), a("yes is", A=B, j=j))]
        if turn < 8:
            A = self.who("", 0.15)
            x, y = (N(self.one([w for w in self.of_ops("apart") if w not in self.d["never_many"]]), "thing") for _ in range(2))
            return self.both_of([([s("lo likesbut", A=A, x=x)], q("op likes", A=A, x=x), a("no notlikes", A=A, x=x)), ([s("lo likesall", A=A)], q("op likes", A=A, x=x), a("yes likes", A=A, x=x)), ([s("lo likesbut", A=A, x=y)], q("op likes", A=A, x=x), a("yes likes", A=A, x=x))])
        if turn == 8:
            A, B = (P(self.one(self.w["things"]), "thing", "it") for _ in range(2))
            j = N(self.one(self.of_ops("plain", "what")), "state")
            return self.both_of([([s("lo thbut", A=A, j=j)], q("op is", A=A, j=j), a("no isnot", A=A, j=j)), ([s("lo thbut", A=B, j=j)], q("op is", A=A, j=j), a("yes is", A=A, j=j)), ([s("lo thall", j=j)], q("op is", A=A, j=j), a("yes is", A=A, j=j))])
        if turn == 9:                           # Bob is glad, everyone else is sad
            j, i = self.two_of("opposite", "who")
            told = [s("op is", A=A, j=j), s("lo else", i=i)]
            return self.both_of([(told, q("op is", A=B, j=i), a("yes is", A=B, j=i), told), (told, q("op is", A=A, j=i), a("no is", A=A, j=j), told[:1]), (told, q("op is", A=B, j=j), a("no is", A=B, j=i), told)])
        if turn == 10:
            d, e = self.one(self.of_ops("doing"), lambda t: t[0])
            out = [s("lo didbut", B=B, d=d)]
            return [(out, q("lo did", A=B, d=d, e=e), a("no did_", A=B, e=e)), (out, q("lo did", A=A, d=d, e=e), a("yes did_", A=A, d=d))]
        if turn == 11:
            y, A = self.countable(), self.who("", 0.15)
            return self.both_of([([s("lo onlylikes", A=A, x=x)], q("op likes", A=A, x=y), a("no onlylikes", A=A, x=x)), ([s("op likes", A=A, x=x)], q("op likes", A=A, x=y), a("? likes", A=A, x=x)), ([s("lo onlylikes", A=A, x=y)], q("op likes", A=A, x=y), a("yes likes", A=A, x=y))])
        k, m = (N(self.one(self.w["people"]), "people") for _ in range(2))      # only bakers are rich: no driver is, and that somebody bakes is not enough
        return [(known, q("op is", A=A, j=j), b, known) for c, b in ((m, a("no isnot", A=A, j=j)), (k, a("?"))) for known in [self.mixed([s("lo onlyk", k=k, j=j), s("op isa", A=A, k=c)])]]

    def supposed(self):
        """If, or, may and can: what is said without being said to be so"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, turn, p, z = self.who("", 0.15), r.randrange(15), self.place(), self.place()
        j = self.other_ways("who")
        i = self.other_ways("who", j)
        if turn < 4:
            how, yes = ("su if", a("yes is", A=A, j=i)) if turn < 3 else ("su ifnot", a("no isnot", A=A, j=i))
            rule, k = s(how, A=A, j=j, i=i), self.other_ways("who", j, i)
            other = r.choice(([s("op not", A=A, j=j)], [], [s("op is", A=A, j=k)]))
            return [(known, q("op is", A=A, j=i), b, known) for more, b in (([s("op is", A=A, j=j)], yes), (other, a("?"))) for known in [self.mixed([rule, *more])]]
        if turn < 6:
            return self.both_of([([s("su orin", A=A, p=p, q=z)], q("op in", A=A, p=p), a("? orin", A=A, p=p, q=z)), ([s("op in", A=A, p=p)], q("op in", A=A, p=p), a("yes in", A=A, p=p)), ([s("op in", A=A, p=z)], q("op in", A=A, p=p), a("no in", A=A, p=z))])
        if turn < 8:
            one = s("su orin", A=A, p=p, q=z)
            two = [(known, q("su where", A=A), a("in", A=A, p=g), known) for c, g in ((z, p), (p, z)) for known in [[one, s("su notin", A=A, p=c)]]]
            return two if turn == 6 else [two[0], ([one], q("su where", A=A), a("? orin", A=A, p=p, q=z))]
        if turn == 8:
            one = s("su orj", A=A, j=j, i=i)
            return self.both_of([(known, q("op is", A=A, j=i), b, known) for more, b in (([s("op not", A=A, j=j)], a("yes is", A=A, j=i)), ([], a("? orj", A=A, j=j, i=i)), ([s("op not", A=A, j=i)], a("no isnot", A=A, j=i))) for known in [[one, *more]]])
        if turn == 9:
            x, y = self.countable(), self.countable()
            return [(known, q("su whathas", A=A), a("hasa", A=A, x=g), known) for c, g in ((x, y), (y, x)) for known in [[s("su orhas", A=A, x=x, y=y), s("su nothas", A=A, x=c)]]]
        if turn < 12:
            return [([s("su mayin", A=A, p=p)], q("op in", A=A, p=p), a("? mayin", A=A, p=p)), ([s("op in", A=A, p=p)], q("op in", A=A, p=p), a("yes in", A=A, p=p))]
        if turn == 12:
            return [([s("su mayj", A=A, j=j)], q("op is", A=A, j=j), a("? mayj", A=A, j=j)), ([s("op is", A=A, j=j)], q("op is", A=A, j=j), a("yes is", A=A, j=j))]
        (_d, e), (_g, h) = (self.one(self.of_ops("doing"), lambda t: t[0]) for _ in range(2))
        return self.both_of([([s("su can", A=A, e=e)], q("su can", A=A, e=e), a("yes can", A=A, e=e)), ([s("su cannot", A=A, e=e)], q("su can", A=A, e=e), a("no cannot", A=A, e=e)), ([s("su can", A=A, e=h)], q("su can", A=A, e=e), a("? can", A=A, e=h))])

    def timed(self):
        """Was, is and will"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, turn, p, z = self.who("", 0.15), r.randrange(15), self.place(), self.place()
        k, m = (N(self.one(self.w["people"]), "people") for _ in range(2))
        if turn < 3:                            # a nurse once, a teacher now
            told = [s("ti wask", A=A, k=k), s("ti isk", A=A, k=m)]
            if turn < 2:
                return [(told, q("ti whatis", A=A), a("job", A=A, k=m), told[1:]), (told, q("ti whatwas", A=A), a("wask", A=A, k=k), told[:1])]
            return [(told, q("op isa", A=A, k=k), a("no isk", A=A, k=m), told), (told, q("ti wask", A=A, k=k), a("yes wask", A=A, k=k), told[:1])]
        if turn < 5:
            told = [s("ti wasin", A=A, p=p), s("ti nowin", A=A, p=z)]
            if turn == 3:
                return [(told, q("ti wherenow", A=A), a("in", A=A, p=z), told[1:]), (told, q("ti wherewas", A=A), a("wasin", A=A, p=p), told[:1])]
            return [(told, q("op in", A=A, p=p), a("no in", A=A, p=z), told), (told, q("op in", A=A, p=z), a("yes in", A=A, p=z), told[1:])]
        if turn < 7:                            # he will go: he is not there yet
            return [([s("ti will", A=A, p=p)], q("op in", A=A, p=p), a("no willgo", A=A, p=p)), ([s("ti went", A=A, p=p)], q("op in", A=A, p=p), a("yes in", A=A, p=p))]
        if turn == 7:
            told = [s("ti went", A=A, p=p), s("ti will", A=A, p=z)]
            return [(told, q("ti wherewill", A=A), a("willgo", A=A, p=z), told[1:]), (told, q("ti wheredid", A=A), a("went", A=A, p=p), told[:1])]
        if turn < 10:
            A, of = self.some()
            j, i = self.two_of("opposite", of)
            told = [s("ti wasj", A=A, j=j), s("ti nowj", A=A, j=i)]
            return self.both_of([(told, q("op is", A=A, j=j), a("no isnow", A=A, j=i), told), (told, q("ti wasj", A=A, j=j), a("yes was", A=A, j=j), told[:1]), (told, q("op is", A=A, j=i), a("yes is", A=A, j=i), told[1:])])
        if turn == 10:
            told = [s("ti bef", A=A, p=p, q=z)]
            return [(told, q("ti wherewas", A=A), a("wasin", A=A, p=p)), (told, q("ti wherenow", A=A), a("in", A=A, p=z))]
        if turn == 11:
            j, x = self.other_ways("who"), self.thing(0)
            return [([s("ti until", A=A, j=j, x=x)], q("op is", A=A, j=j), a("no isnot", A=A, j=j)), ([s("ti since", A=A, j=j, x=x)], q("op is", A=A, j=j), a("yes is", A=A, j=j))]
        if turn < 14:                           # that he was tells nothing of now
            j = self.other_ways("who")
            was, now = [s("ti justwas", A=A, j=j)], [s("op is", A=A, j=j)]
            return [(was, q("op is", A=A, j=j), a("? was", A=A, j=j)), (now, q("op is", A=A, j=j), a("yes is", A=A, j=j)) if turn == 12 else (was, q("ti wasj", A=A, j=j), a("yes was", A=A, j=j))]
        return [([s("ti willk", A=A, k=k)], q("op isa", A=A, k=k), a("no willk", A=A, k=k)), ([s("op isa", A=A, k=k)], q("op isa", A=A, k=k), a("yes isa", A=A, k=k))]

    def counted(self):
        """Two and three; one thing and another; he and she too"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, turn = self.who("", 0), self.who("", 0), r.randrange(14)
        x, y, z, (n, m) = self.countable(), self.countable(), self.countable(), r.sample(self.d["ops"]["numbers"], 2)
        if turn < 3:
            return [([s("co has", A=A, n=c, x=x)], q("co howmany", A=A, x=x), a("n has", A=A, n=c, x=x)) for c in (n, m)]
        if turn == 3:
            return [([s("co has", A=A, n=c, x=x)], q("co has", A=A, n=n, x=x), a("yes n has" if c == n else "no n has", A=A, n=c, x=x)) for c in (n, m)]
        if turn == 4:
            told = [s("co ncount", A=A, n=n, x=x, m=m, y=y)]
            return [(told, q("co howmany", A=A, x=c), a("n has", A=A, n=g, x=c)) for c, g in ((x, n), (y, m))]
        if turn == 5:                           # of two people
            told = [s("co has", A=A, n=n, x=x), S(self.d["said"]["co has"][0], tuple(sorted(dict(A=B, n=m, x=x).items())), "co has")]
            return [(told, q("co howmany", A=c, x=x), a("n has", A=c, n=g, x=x), [it]) for c, g, it in ((A, n, told[0]), (B, m, told[1]))]
        if turn < 8:
            one = s("op hasa", A=A, x=x)
            if turn == 6:
                return [(known, q("su whathas", A=A), a("hastwo", A=A, x=x, y=c), known) for c in (y, z) for known in [[one, s("co also", A=A, x=c)]]]
            return [([one, it], q("su whathas", A=A), a("hastwo", A=A, x=x, y=y), [one, it]) if c is A else ([one, it], q("su whathas", A=A), a("hasa", A=A, x=x), [one]) for c in (A, B) for it in [S(self.d["said"]["op hasa"][0], tuple(sorted(dict(A=c, x=y).items())), "op hasa")]]
        one = s("op likes", A=A, x=x)
        if turn < 11:
            two, no = s("co toolikes", B=B, x=x), s("co notlikes", B=B, x=x)
            other = S(self.d["said"]["op likes"][0], tuple(sorted(dict(A=B, x=y).items())), "op likes")
            if turn < 10:
                return [([one, two], q("co who", x=x), a("twolike", A=A, B=B, x=x), [one, two]), ([one, c], q("co who", x=x), a("nlikes", A=A, x=x), [one]) if (c := r.choice((no, other))) else None]
            return self.both_of([([one, two], q("op likes", A=B, x=x), a("yes likes", A=B, x=x), [one, two]), ([one, no], q("op likes", A=B, x=x), a("no notlikes", A=B, x=x), [one, no]), ([one], q("op likes", A=B, x=x), a("? nlikes", A=A, x=x))])
        if turn == 11:
            c = r.choice((A, B))
            return [([s("co both", A=A, B=B, x=x)], q("op likes", A=c, x=x), a("yes likes", A=c, x=x)), ([s("co neither", A=A, B=B, x=x)], q("op likes", A=c, x=x), a("no notlikes", A=c, x=x))]
        return [(known, q("su whathas", A=B), a("hasa", A=B, x=c), known) for c in (x, y) for known in [[s("op hasa", A=A, x=c), s("co samehas", B=B)]]]

    def persons(self):
        """I, you, he, she and a name: what is told of me is said back of you"""
        s, q, a, r = self.s, self.q, self.a, self.r
        turn, A, B = r.randrange(12), self.who("", 0.1), None
        k = r.choice(("likes", "has", "needs", "in", "live", "isa", "poss"))
        x = N(self.countable().word, "thing")
        what = {"likes": ("x", self.countable), "has": ("x", self.countable), "needs": ("x", self.countable), "in": ("p", self.place), "live": ("p", self.place), "isa": ("k", lambda: N(self.one(self.w["people"]), "people")), "poss": ("c", lambda: N(self.one(self.w["color"]), "adj"))}[k]
        u, v = ({what[0]: what[1](), **({"x": x} if k == "poss" else {})} for _ in range(2))
        back = (1, 0, 2)
        i, o = r.sample(range(3), 2)
        of = lambda n, A=A: {"A": A} if n == 2 else {}
        if turn < 3:                            # something is told of each of two
            told = [s(f"pe {k} {i}", **u, **of(i)), s(f"pe {k} {o}", **v, **of(o))]
            r.shuffle(told)
            mine = lambda n: [x for x in told if x.key == f"pe {k} {n}"]
            if turn < 2:
                return [(told, q(f"pe {k} {n}", **({"x": x} if k == "poss" else {}), **of(n)), a(f"pe {k} {back[n]}", **w, **of(n)), mine(n)) for n, w in ((i, u), (o, v))]
            other = [s(f"pe {k} {n}", **w, **of(n)) for n, w in ((i, v), (o, u))]           # the same said the other way about
            return [(t, q(f"pe {k} {i}", **({"x": x} if k == "poss" else {}), **of(i)), a(f"pe {k} {back[i]}", **w, **of(i)), [next(y for y in t if y.key == f"pe {k} {i}")]) for t, w in ((told, u), (other, v))]
        if turn < 5:
            return [([s(f"pe {k} {i}", **w, **of(i))], q(f"pe {k} {i}", **({"x": x} if k == "poss" else {}), **of(i)), a(f"pe {k} {back[i]}", **w, **of(i))) for w in (u, v)]
        if turn > 9:                            # I am glad: am I sad?
            j, g = self.two_of("opposite", "who")
            return [([s(f"pe is {i}", j=c, **of(i))], q(f"pe is {i}", j=j, **of(i)), a(f"pe {b} {back[i]}", j=c, **of(i))) for c, b in ((j, "is"), (g, "isother"))]
        j = self.other_ways("who")
        if turn < 8:
            yes = ([s(f"pe is {i}", j=j, **of(i))], q(f"pe is {i}", j=j, **of(i)), a(f"pe is {back[i]}", j=j, **of(i)))
            no = ([s(f"pe isnot {i}", j=j, **of(i))], yes[1], a(f"pe isnot {back[i]}", j=j, **of(i)))
            return [yes, no if turn == 5 else ([s(f"pe is {o}", j=j, **of(o))], yes[1], a(f"pe onlyis {back[o]}", j=j, **of(o)))]
        k, B = r.choice(("in", "has", "live", "likes", "needs", "isa")), self.who("he" if A.sex == "she" else "she", 0.1)      # she is the one of them who is a she
        get = {"in": ("p", self.place), "live": ("p", self.place), "isa": ("k", lambda: N(self.one(self.w["people"]), "people"))}.get(k, ("x", self.countable))
        u, v = {get[0]: get[1]()}, {get[0]: get[1]()}
        told = [s(f"pe {k} 2", A=A, **u), s(f"pe {k} 2", A=B, **v)]
        ask = lambda C: (lambda t: S(t.frame.replace("{A}", "{A.s}"), t.fill, t.key))(q(f"pe {k} 2", A=C))
        return [(told, ask(C), a(f"pe {k} 2", A=C, **w), [it]) for C, w, it in ((A, u, told[0]), (B, v, told[1]))]

    def asked_before(self):
        """Somebody asked before, and that says nothing: only what was told does"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, j, p, x = self.who("", 0.15), self.who("", 0), self.other_ways("who"), self.place(), self.countable()
        i, z, y = self.other_ways("who", j), self.place(), self.countable()
        T, c, e = P(self.one(self.w["things"]), "thing", "it"), *(N(w, "adj") for w in r.sample(self.w["color"], 2))
        m = N(self.one(self.part(self.d["deep"]["stuff"])), "thing")
        # (how it is told, the questions that can be asked before, what is asked, the reply), and of something else of the same sort
        told, before, ask, say, other = r.choice((
            (("op is", dict(A=A, j=j)), [("op is", dict(A=A, j=j))], ("op is", dict(A=A, j=j)), ("yes is", dict(A=A, j=j)), dict(A=B, j=j)),
            (("op in", dict(A=A, p=p)), [("op in", dict(A=A, p=p)), ("op in", dict(A=A, p=p)), ("su where", dict(A=A))], ("su where", dict(A=A)), ("in", dict(A=A, p=p)), dict(A=B, p=p)),
            (("op in", dict(A=A, p=p)), [("op in", dict(A=A, p=p)), ("su where", dict(A=A))], ("op in", dict(A=A, p=p)), ("yes in", dict(A=A, p=p)), dict(A=B, p=p)),
            (("op hasa", dict(A=A, x=x)), [("op hasa", dict(A=A, x=x)), ("su whathas", dict(A=A))], ("op hasa", dict(A=A, x=x)), ("yes hasa", dict(A=A, x=x)), dict(A=B, x=x)),
            (("op hasa", dict(A=A, x=x)), [("op hasa", dict(A=A, x=x)), ("op hasa", dict(A=A, x=x)), ("su whathas", dict(A=A))], ("su whathas", dict(A=A)), ("hasa", dict(A=A, x=x)), dict(A=B, x=x)),
            (("op likes", dict(A=A, x=x)), [("op likes", dict(A=A, x=x))], ("op likes", dict(A=A, x=x)), ("yes likes", dict(A=A, x=x)), dict(A=B, x=x)),
            (("op is", dict(A=T, j=c)), [("op is", dict(A=T, j=c)), ("op is", dict(A=T, j=e)), ("ab color", dict(A=T))], ("ab color", dict(A=T)), ("yes is", dict(A=T, j=c)), None),
            (("op isa", dict(A=A, k=(k := N(self.one(self.w["people"]), "people")))), [("op isa", dict(A=A, k=k))], ("op isa", dict(A=A, k=k)), ("yes isa", dict(A=A, k=k)), dict(A=B, k=k)),
            ("should",) * 5))
        if told == "should":                    # where to go is known from who has it
            it, need = s("placehas", p=p, m=m), s("needsm", A=A, m=m)
            first = self.again("asked", "ab should", A=A)
            return [([first, *known], q("ab should", A=A), b, known) for known, b in ((self.mixed([it, need]), a("should", A=A, p=p)), (r.choice(([], [need])), a("?")))]
        first, it = self.again("asked", before_[0], **before_[1]) if (before_ := r.choice(before)) else None, s(told[0], **told[1])
        if ask[0] == "ab color":
            say = ("o is", say[1])
        beside = [s("op is", A=B, j=i)] if r.random() < 0.3 else []
        late, more = r.random() < 0.3, [s(told[0], **other)] if other and r.random() < 0.35 else []
        both = lambda xs: [*beside, *xs, first] if late else [first, *beside, *xs]
        # of somebody else it was said: that is told if it was asked whether (nobody_said), not if it was asked where or what (crowded)
        only = {"op is": "? nis", "op hasa": "? nhasa", "op likes": "? nlikes"}.get(ask[0])
        if more and not only and say[0][:3] == "yes":
            more = []
        return [(both([it]), q(ask[0], **ask[1]), a(say[0], **say[1]), [it]), (both(more), q(ask[0], **ask[1]), *((a(only, **other), more) if more and only else (a("?"), [])))]

    def again(self, where, key, **f) -> S:
        """The same asked before in some way, the same in both of a pair"""
        kept = self.chosen.pop((where, key), None)
        out = self._say(where, key, f)
        self.chosen["before"] = self.chosen.pop((where, key))
        if kept is not None:
            self.chosen[where, key] = kept
        return out

    def meant(self):
        """It is asked in another word: for the same, for what it is a kind of, or of the same family; or in a word that has nothing to do with it"""
        s, q, a, r = self.s, self.q, self.a, self.r
        A, turn = self.who("", 0.15), r.randrange(12)
        if turn < 3:
            j, g = self.two_of("same", of := r.choice(("who", "what")))
            A = A if of == "who" else P(self.one(self.w["things"]), "thing", "it")
            k = self.other_ways(of, j, g)
            return [([s("op is", A=A, j=c)], q("op is", A=A, j=j), b) for c, b in ((g, a("yes is", A=A, j=j)), (k, a("? is", A=A, j=k)))]
        if turn < 5:
            i, j = (N(c, "kind") for c in r.sample(self.one(self.of_ops("nouns"), lambda t: t[0]), 2))
            o = N(self.one(self.w["things"]), "kind")
            return [([s("op hasa", A=A, x=c)], q("op hasa", A=A, x=j), a("yes hasa", A=A, x=j) if c is i else a("? hasa", A=A, y=c)) for c in (i, o)]
        if turn < 8:                            # a horse is an animal, a pear is none; and that it is an animal does not say which
            k, m = self.kind()
            _l, o = self.kind()
            if turn < 7:
                return [([s("op hasa", A=A, x=c)], q("op hasa", A=A, x=k), a("yes hasa", A=A, x=c) if c is m else a("? hasa", A=A, y=c)) for c in (m, o)]
            return [([s("op hasa", A=A, x=c)], q("op hasa", A=A, x=m), a("yes hasa", A=A, x=c) if c is m else a("? hasa", A=A, y=c)) for c in (m, k)]
        if turn < 10:
            x = self.thing(0)
            one, two = r.sample(self.one(self.of_ops("verbs"), str), 2)
            o = r.choice(self.one(self.of_ops("verbs"), str))
            return [([s("me act", A=A, x=x, v=c[0])], q("me did", A=A, x=x, v=two[0], u=two[1]), a("yes did", A=A, x=x, v=two[0]) if c is one else a("? sdid", A=A, x=x, v=c[0])) for c in (one, o)]
        if turn == 10:
            (f, j), (g, _i) = (self.one(self.of_ops("feelings"), str) for _ in range(2))
            return [([s("me full", A=A, f=N(c, "feeling"))], q("op is", A=A, j=N(j, "state")), a("yes full" if c == f else "? full", A=A, f=N(c, "feeling"))) for c in (f, g)]
        (k, e), (m, _e) = (self.one(self.of_ops("agents"), str) for _ in range(2))
        return [([s("op isa", A=A, k=N(c, "people"))], q("me does", A=A, e=e), a("yes isa" if c == k else "? isa", A=A, k=N(c, "people"))) for c in (k, m)]

    def mixed(self, xs):
        """Either may be told first; the same way in both of a pair."""
        return xs[::-1] if self.chosen.setdefault("turned", self.r.random() < 0.4) else xs

    def nobody_said(self):
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, x, y, p = self.who(), self.who(), self.thing(), self.thing(), self.place()
        v, u, w = self.one(self.w["verb"], lambda t: t[0])
        f, turn = dict(v=v, u=u, w=w), r.randrange(12)
        if turn in (8, 9):                      # that she did it does not say whether he did
            how = r.choice(("act", "pas"))
            return [([s(how, A=c, x=x, **f)], q("did", A=B, x=x, **f), a("yes did", A=B, x=x, **f) if c is B else a("? other", A=A, x=x, **f)) for c in (B, A)]
        if turn > 9:                            # asked about what was never mentioned
            e, D, n = self.one(self.d["events"]), self.one(self.w["day"]), r.choice(self.w["number"][1:])[0]
            tell, ask, say = r.choice(((("in", dict(A=A, p=p)), ("where", dict(A=A)), ("in", dict(A=A, p=p))), (("act", dict(A=A, x=x, **f)), ("whatdid", dict(A=A, **f)), ("sdid", dict(A=A, x=x, **f))),
                                       (("hasa", dict(A=A, x=x)), ("whathas", dict(A=A)), ("hasa", dict(A=A, x=x))), (("count", dict(n=n, x=x, p=p, A=B)), ("howmany", dict(x=x, p=p)), ("count", dict(n=n, x=x))),
                                       (("melike", dict(x=x)), ("whatilike", {}), ("like", dict(x=x))), (("event", dict(e=e, D=D)), ("when", dict(e=e)), ("event", dict(e=e, D=D)))))
            return [([s(tell[0], **tell[1])], q(ask[0], **ask[1]), a(say[0], **say[1])), ([], q(ask[0], **ask[1]), a("?"))]
        if turn < 2:                            # a fruit is not said to be a pear
            k, m = self.kind()
            return [([s("acta", A=A, x=k, **f)], q("dida", A=A, x=m, **f), a("? does", A=A, y=k, **f)), ([s("acta", A=A, x=m, **f)], q("dida", A=A, x=m, **f), a("yes acta", A=A, x=m, **f))]
        if turn == 2:
            k, m = self.kind()
            return [([s("hasa", A=A, x=k)], q("hasa", A=A, x=m), a("? hasa", A=A, y=k)), ([s("hasa", A=A, x=m)], q("hasa", A=A, x=m), a("yes hasa", A=A, x=m))]
        if turn == 3:
            return [([s("act", A=A, x=x, **f)], q("whodid", x=y, **f), a("? who", x=y, **f)), ([s("act", A=A, x=x, **f), S(self.d["said"]["act"][0], tuple(sorted(dict(A=B, x=y, **f).items())))], q("whodid", x=y, **f), a("did", A=B, x=y, **f))]
        if turn == 4:
            return [([s("says", A=A, B=B, x=x, **f)], q("did", A=A, x=x, **f), a("? says", B=B)), ([s("act", A=A, x=x, **f)], q("did", A=A, x=x, **f), a("yes did", A=A, x=x, **f))]
        if turn == 5:
            return [([s("maybein", A=A, p=p)], q("in", A=A, p=p), a("? maybe", A=A, p=p)), ([s("in", A=A, p=p)], q("in", A=A, p=p), a("yes in", A=A, p=p))]
        if turn == 6:
            return [([s("somebody", x=x, **f)], q("whodid", x=x, **f), a("? some", x=x, **f)), ([s("act", A=A, x=x, **f)], q("whodid", x=x, **f), a("did", A=A, x=x, **f))]
        d, e = self.one(self.w["doing"], lambda t: t[0])
        j = self.state()
        return [([s("did", A=A, d=d)], q("why", A=A, e=e, d=g if turn == 6 else d), a("?")), ([s("whyis", A=A, d=d, j=j)], q("why", A=A, e=e, d=g if turn == 6 else d), a("wasj", A=A, j=j))]

    def meaning(self):
        s, q, a, r = self.s, self.q, self.a, self.r
        A, B, x = self.who(), self.who(), self.thing(0)
        v, u, w = self.one(self.w["verb"], lambda t: t[0])
        f, turn = dict(v=v, u=u, w=w), r.randrange(6)
        if turn < 2:                            # a puppy is a dog, and no vegetable
            k, m = self.kind()
            _l, n = self.kind()
            return [([s("acta", A=A, x=c, **f)], q("dida", A=A, x=k, **f), a("yes acta", A=A, x=c, **f) if c is m else a("? does", A=A, y=c, **f)) for c in (m, n)]
        if turn == 2:                           # the same in another word
            i, j = (N(c, "kind") for c in r.sample(self.one(self.w["same"], lambda t: t[0]), 2))
            return [([s("act", A=A, x=c, **f)], q("did", A=A, x=j, **f), a("yes did", A=A, x=j, **f) if c is i else a("? does", A=A, y=c, **f)) for c in (i, N(x.word, "kind"))]
        i, j = self.opposite()
        if turn < 5:
            ask = r.choice((i, j))
            return [([s("xis", x=x, j=c)], q("xis", x=x, j=ask), a("yes xis" if c is ask else "no xis", x=x, j=c)) for c in (i, j)]
        p, z = N(x.word, "thing", i.word), N(x.word, "thing", j.word)
        return [([s("hasa", A=c, x=p), s("hasa", A=d, x=z)], q("whohas", x=p), a("has", A=c, x=p)) for c, d in ((A, B), (B, A))]

    def known(self):
        s, q, a, r = self.s, self.q, self.a, self.r
        k, m = self.kind()
        l, n = self.kind()
        turn = r.randrange(5)
        if turn < 3:
            return [([], q("isbeing", x=m, k=c), a("yes being" if c is k else "no being", x=m, k=k)) for c in (k, l)]
        if turn == 3:
            return [([], q("whatis", x=c), a("being", x=c, k=g)) for c, g in ((m, k), (n, l))]
        i, j = self.opposite()
        g, h = self.opposite()
        return [([], q("opp", j=c), a("opp", j=c, i=o)) for c, o in ((i, j), (g, h))]

    def talk(self):
        s, q, a, r = self.s, self.q, self.a, self.r
        A = self.who()
        B, x, y, p, z = self.who(A.sex), self.thing(), self.thing(), self.place(), self.place()
        turn = r.randrange(9)
        if turn == 0:
            return [([], s("hello"), a("hello")), ([], s("bye"), a("bye"))]
        if turn < 3:
            A, B = self.who("", 0), self.who("", 0)
            more = [s("ilike", x=x)] if r.random() < 0.5 else []
            if turn == 1:
                return [([s("myname", A=c), *more], q("myname"), a("name", A=c)) for c in (A, B)]
            return [([s("ilike", x=x)], q("myname"), a("? name")), ([s("myname", A=A), s("ilike", x=x)], q("myname"), a("name", A=A))]
        if turn == 3:
            return [([s("left", A=A)], q("wholeft"), a("whom")), ([s("leftn", A=A)], q("wholeft"), a("left", A=A))]
        if turn == 4:
            j = self.state()
            return [([s("tells", A=A, p=c, j=j)], q("about", A=A), a("about", A=A, p=c, j=j)) for c in (p, z)]
        if turn == 5:
            return [([s("has", A=A, x=c), s("sorry", A=A, x=g)], q("whathas", A=A), a("hasthe", A=A, x=g)) for c, g in ((x, y), (y, x))]
        if turn == 6:
            w = N(self.one(self.w["made_up"]), "made")
            return [([s("wordis", z=w, x=c), s("built", A=A, z=w)], q("bought", A=A), a("bought", A=A, x=c)) for c in (x, y)]
        if turn == 7:
            return [([s("in", A=A, p=c), q("in", A=A, p=g)], q("know"), a("told in", A=A, p=c)) for c, g in ((p, z), (z, p))]
        k, l = self.state(), self.state()
        return [([s("in", A=A, p=p), s("in", A=B, p=z)], S(self.d["asked"]["is"][0].replace("{A}", "{A.s}"), (("A", A), ("j", k))), a("that", A=A, B=B)), ([s("in", A=A, p=p)], S(self.d["asked"]["is"][0].replace("{A}", "{A.s}"), (("A", A), ("j", k))), a("?"))]

    def story(self):
        """Several people and things over a while; what counts is what happened last."""
        from talks import happens, holds
        r = self.r
        who, things, places = [self.who() for _ in range(3)], [self.thing(0.2) for _ in range(2)], [self.place() for _ in range(3)]
        ev, long = [], r.randint(3, 8)
        while len(ev) < long:
            k, A = r.choice(("go", "go", "find", "give", "lose")), r.choice(who)
            e = k, A, r.choice([w for w in who if w != A]) if k == "give" else None, None if k == "go" else r.choice(things), r.choice(places) if k == "go" else None
            if holds([*ev, e]):
                ev.append(e)
        for _ in range(200):
            i, how, A, x = r.randrange(long), r.choice(("where", "whohas")), r.choice(who), r.choice(things)
            k, c, b, y, p = ev[i]
            other = [*ev]
            other[i] = (k, c, b, y, r.choice(places)) if p else r.choice(((k, r.choice(who), b, y, p), (k, c, b, r.choice(things), p), ("find", c, None, y, None)))
            if other[i] == ev[i] or other[i][1] == other[i][2] or not holds(other):
                continue
            out = []
            for e in (ev, other):
                at, has, _l, _b = happens(e)
                said = [self.s(k, A=c, B=b, x=y) if k == "give" else self.s(k, A=c, p=p) if k == "go" else self.s(k, A=c, x=y) for k, c, b, y, p in e]
                out.append((said, self.q("where", A=A), self.a("in", A=A, p=at[A]) if A in at else self.a("? where", A=A)) if how == "where" else
                           (said, self.q("whohas", x=x), self.a("has", A=has[x], x=x) if has.get(x) else self.a("? whohas", x=x)))
            if out[0][2] != out[1][2]:
                return out
        raise RuntimeError("nothing changes")

    # ---- what it takes to know the reply
    TAKES_ALL = "elsewhere", "pronouns", "time", "change", "two_facts", "nobody_said", "talk", "reasons", "owned", "chains"      # in these kinds all that is told bears on what is asked

    def needs(self, two, kind) -> list:
        """The words of a reply do not tell what it rests on: "he is not lonely" is said of a driver because no driver is, and that he is one is in the other sentence. Here it is known. Where the two of a pair differ in one sentence alone, it is that one"""
        first, second = (x[0] for x in two)
        apart = [i for i, (x, y) in enumerate(zip(first, second)) if text_of(x) != text_of(y)] if len(first) == len(second) else []
        out = []
        for said, _asked, _reply, *these in two:
            if these and these[0] is not None:
                out.append([1 if any(x is y for y in these[0]) else -1 for x in said])
            else:
                out.append([int(kind in self.TAKES_ALL or len(said) == 1 or apart == [i]) for i in range(len(said))])
        return out

    # ---- a pair, with things beside the point around it
    def pair(self, rng: random.Random) -> Tuple[Talk, Talk]:
        while True:
            self.start(rng)
            g = rng.choice(self.groups)
            try:
                two = g()
                beside = []
                if g.__name__ in self.OPS:      # short talks, and hardly anything beside the point
                    beside = [S(self.d["said"][k][0], tuple(sorted(f.items())), k) for k, f in rng.choice(([], [], [], [("yin", dict(y=self.thing(0), p=self.place()))], [("xat", dict(x=self.thing(0), r="on", y=self.thing(0)))]))]
                for _ in range(rng.choice((0, 0, 0, 1, 1, 2)) if g.__name__ not in ("known", "talk", "story", *self.OPS) else 0):
                    x, y = self.thing(0.2), self.thing(0)
                    beside.append(rng.choice((self.s("xat", x=x, r=rng.choice(self.d["where"]), y=y), self.s("yin", y=x, p=self.place()), self.s("xis", x=y, j=self.opposite()[0]))))
            except RuntimeError:
                continue
            k = rng.randint(0, len(beside))
            out = tuple(Talk([*beside[:k], *x[0], *beside[k:]], x[1], x[2], g.__name__, (*[-1] * k, *need, *[-1] * (len(beside) - k))) for x, need in zip(two, self.needs(two, g.__name__)))
            if g.__name__ in ("long", "swapped", "newest") and rng.random() < 0.12:         # some of it with its words as they stand, taken as they may be
                out = tuple(replace(t, said=[replace(s, real=True) for s in t.said], asked=replace(t.asked, real=True)) for t in out)
            if text_of(out[0].reply) != text_of(out[1].reply):
                return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0), ap.add_argument("--count", type=int, default=0), ap.add_argument("--part", default="train"), ap.add_argument("--phrasing", default="train"), ap.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args()
    w, rng = Worlds(a.part, phrasing=a.phrasing, only=tuple(a.only)), random.Random(1)
    for g in w.groups if a.show else ():
        print("##", g.__name__)
        for _ in range(a.show):
            w.start(rng)
            for said, asked, reply, *_these in g():
                print("  ", " ".join(map(text_of, said)), "|", text_of(asked), "->", text_of(reply))
    if a.count:
        frames, kinds, said = set(), Counter(), set()
        for _ in range(a.count):
            for t in w.pair(rng):
                kinds[t.kind] += 1
                said.add(" ".join(map(text_of, (*t.said, t.asked))))
                frames |= {text_of(Read.shape(s)[0]) for s in (*t.said, t.asked, t.reply)}
        print(dict(kinds), "different talks", len(said), "of", 2 * a.count, "; sentences to read:", len(frames))


if __name__ == "__main__":
    main()
