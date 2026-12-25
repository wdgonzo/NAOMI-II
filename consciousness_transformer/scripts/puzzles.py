"""Puzzle worlds: stories with questions whose answers are true in a simulated world. The teacher of the mind, never part of it.

A story mixes several small worlds (who has what and is where; what holds of which kind; what came before what; who did what to
whom), told in sentences that the real encoder reads. Every participant is drawn at random, so most stories are absurd and what is
likely says nothing about what is true. The world keeps what the sentences settle and what they leave open; from that follow
"yes", "no", "maybe" and "not known", and who or what it is about if that is asked. The mind is told the answer and nothing else.

  python scripts/puzzles.py --show 5
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

YES, NO, MAYBE, UNKNOWN = range(4)          # places in the "answers" of the language's lexicon file
# An answer is (how, what): how it stands with it, and the words that are right if one is asked for. "Sonia probably repaired the
# rabbit. Who did?" -> (maybe, Sonia).
SHOWN = ("yes", "no", "maybe", "not known")
@lru_cache(maxsize=None)
def data(lang: str = "en") -> dict:
    return json.loads((ROOT / "data" / "puzzles" / f"{lang}.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Who:
    word: str
    name: bool = False
    gender: str = ""            # what a pronoun for it would be, if the word says so


@dataclass(frozen=True)
class Said:
    """A frame and what fills it."""
    frame: str
    fill: Tuple[Tuple[str, object], ...]

    def get(self, slot):
        return dict(self.fill)[slot]


@dataclass
class Puzzle:
    story: List[Said]
    question: Said
    how: int                    # one of the four above
    what: Tuple[str, ...]       # the words any of which is right; empty if the question asks for none, or it is not known
    kind: str
    steps: int


def plural(w: str, lang: str = "en") -> str:
    return data(lang)["spelling"]["plurals"].get(w, w + "s")


class Words:
    """``part``: "train", or "new" for the quarter of the words that training never shows."""

    def __init__(self, part: str = "train", lang: str = "en"):
        d = data(lang)
        self.frames = d["frames"]

        def cut(xs):
            if lang != "en":            # the other languages are for testing only
                return xs
            new = xs[3::4]
            return [x for x in xs if x not in new] if part == "train" else new
        self.names = cut(d["names"])
        self.beings = [Who(w, gender=g) for g, ws in d["people"].items() for w in cut(ws)] + [Who(w) for w in cut(d["animals"])]
        self.things, self.places, self.states = cut(d["things"]), cut(d["places"]), cut(d["states"])
        self.kinds, self.acts, self.doings, self.compare = cut(d["kinds"]), cut(d["acts"]), cut(d["doings"]), cut(d["compare"])
        self.deeds, self.made_up = cut(d.get("deeds", [])), cut(d.get("made_up", []))
        there = ROOT / "data" / "puzzles" / f"meant_{lang}.json"           # words tied by nothing but what they mean (scripts/build_meant.py)
        tied = json.loads(there.read_text(encoding="utf-8")) if there.exists() else {"kinds": {}, "same": [], "opposite": []}
        old, names = set(sum((x[i::4] for x in [sorted(tied["kinds"])] for i in range(3)), [])), sorted(tied["kinds"])
        self.under = {k: cut(tied["kinds"][k]) if k in old else tied["kinds"][k] for k in names if part != "train" or k in old}       # some kinds, and some of each, never in training
        self.same, self.opposite = cut(tied["same"]), cut(tied["opposite"])
        self.abilities, self.dress = cut(d.get("abilities", [])), d.get("dress")
        self.things_can_act = [Who(w) for w in self.things]


class Draw:
    """Words for one story, none of them twice."""

    def __init__(self, words: Words, rng: random.Random):
        self.w, self.rng, self.used, self.like = words, rng, set(), {}

    def one(self, xs, key=lambda x: x):
        for _ in range(200):
            x = self.rng.choice(xs)
            if key(x) not in self.used:
                self.used.add(key(x))
                return x
        raise RuntimeError("out of words")

    def who(self, odd: float = 0.0) -> Who:
        r = self.rng.random()
        if r < odd:
            return self.one(self.w.things_can_act, lambda x: x.word)
        if r < 0.55:
            return Who(self.one(self.w.names), name=True)
        return self.one(self.w.beings, lambda x: x.word)

    def frame(self, key: str) -> str:
        return self.rng.choice(self.w.frames[key])


def say(draw: Draw, key: str, /, **fill) -> Said:
    return Said(dressed(draw, key, draw.frame(key), fill), tuple(fill.items()))


def dressed(draw: Draw, key: str, frame: str, fill: dict) -> str:
    """The same said a little differently: when, how, and what the thing is like. Nothing that changes an answer: a thing is like one
    thing all through a story ("the golden lamp" and "the red lamp" would be two)."""
    how, rng = draw.w.dress, draw.rng
    if not how or key.startswith("q_"):
        return frame
    for slot, likes in how["nouns"].items():
        if "the {%s}" % slot in frame and rng.random() < 0.12:
            frame = frame.replace("the {%s}" % slot, "the %s {%s}" % (draw.like.setdefault(fill[slot], rng.choice(likes)), slot), 1)
    if key in how["keys"] and rng.random() < 0.3:
        if rng.random() < 0.5 and frame[0] == "{":
            frame = rng.choice(how["before"]) + frame
        else:
            frame = frame[:-1] + rng.choice(how["after"]) + frame[-1]
    return frame


# --------------------------------------------------------------------------- the worlds
def things_and_places(d: Draw, n: int):
    """Who has what and is where. A thing is where whoever has it is."""
    rng = d.rng
    ps, xs, ls = [d.who() for _ in range(rng.randint(2, 3))], [d.one(d.w.things) for _ in range(rng.randint(1, 2))], [d.one(d.w.places) for _ in range(2)]
    has: Dict[str, Optional[Who]] = {x: None for x in xs}           # who surely has it
    may: Dict[str, set] = {x: set(ps) for x in xs}                  # who may have it, for all that was said
    first: Dict[str, Who] = {}
    at: Dict[Who, Optional[str]] = {p: None for p in ps}
    not_at: Dict[Who, set] = {p: set() for p in ps}
    out, last = [], None

    def hold(x, p):
        has[x], may[x] = p, {p}
        first.setdefault(x, p)

    def go(p, l):
        at[p], not_at[p] = l, set()
    touched, unsure = {}, set()         # unsure: last said to be perhaps given away, so one of two has it
    for _ in range(n):
        x, a, l = rng.choice(xs), rng.choice(ps), rng.choice(ls)
        b = rng.choice([p for p in ps if p != a])
        h, act = has[x], rng.random()
        if act < 0.55:
            if h is None:
                k = rng.choice(["have", "find", "find", "nothave", "takego", "goget"])
                if k == "nothave":
                    if a not in may[x] or len(may[x]) == 1 or first.get(x):
                        continue
                    may[x].discard(a)
                    out.append(say(d, k, A=a, x=x))
                elif k == "have" and a not in may[x]:
                    continue
                else:
                    hold(x, a)
                    if k in ("takego", "goget"):
                        go(a, l)
                        out.append(say(d, k, A=a, x=x, p=l))
                    else:
                        out.append(say(d, k, A=a, x=x))
            else:
                b = rng.choice([p for p in ps if p != h])
                k = rng.choice(["give", "give", "take", "lose", "maygive"])
                if k == "maygive":
                    has[x], may[x] = None, {h, b}
                    unsure.add(x)
                elif k == "lose":
                    has[x], may[x] = None, set(ps) - {h}
                    unsure.discard(x)
                else:
                    hold(x, b)
                out.append(say(d, k, A=h, B=b, x=x) if k != "lose" else say(d, k, A=h, x=x))
            touched[x] = touched.get(x, 0) + 1
        else:
            k = rng.choice(["go", "go", "be", "leave", "notgo"])
            if k == "leave":
                if at[a] is None:
                    continue
                l, at[a] = at[a], None
                not_at[a] = {l}
            elif k == "notgo":
                if at[a] is not None or l in not_at[a]:
                    continue
                not_at[a].add(l)
            elif k == "be" and (at[a] is not None or l in not_at[a]):
                continue
            else:
                if at[a] == l:
                    continue
                go(a, l)
            out.append(say(d, k, A=a, p=l))
    if not out:
        return None
    qs = []
    z, p = d.one(d.w.things), rng.choice(ps)            # a thing that nobody spoke of
    qs += [(say(d, "q_have", A=p, x=z), MAYBE, 0), (say(d, "q_whohas", x=z), UNKNOWN, 0), (say(d, "q_wherex", x=z), UNKNOWN, 0)]
    for x in xs:
        for p in ps:
            qs.append((say(d, "q_have", A=p, x=x), YES if has[x] == p else MAYBE if has[x] is None and p in may[x] else NO, touched.get(x, 0)))
        given = may[x] if x in unsure and has[x] is None else set()
        qs.append((say(d, "q_whohas", x=x), has[x] or ((MAYBE, *given) if given else UNKNOWN), touched.get(x, 0)))
        if x in first and touched.get(x, 0) > 1:
            qs.append((say(d, "q_first", x=x), first[x], touched[x]))
        where = at[has[x]] if has[x] else None
        qs.append((say(d, "q_wherex", x=x), where or UNKNOWN, 1 + touched.get(x, 0)))
        for l in ls:
            if where:
                qs.append((say(d, "q_xin", x=x, p=l), YES if where == l else NO, 1 + touched.get(x, 0)))
    for p in ps:
        qs.append((say(d, "q_where", A=p), at[p] or UNKNOWN, 1))
        for l in ls:
            qs.append((say(d, "q_in", A=p, p=l), YES if at[p] == l else NO if at[p] or l in not_at[p] else MAYBE, 1))
    return out, qs


def kinds_and_rules(d: Draw, n: int):
    """What holds of which kind, and what follows from what. A chain of up to ``n`` rules."""
    from nltk.corpus import wordnet as wn
    rng = d.rng

    def tell(key, **f):
        if can and key + "_can" in d.w.frames:
            return say(d, key + "_can", **{{"j": "g", "i": "h"}.get(x, x): v for x, v in f.items()})
        return say(d, key, **f)
    k, above = d.one(d.w.kinds, lambda x: x[0])
    a, b = d.who() if rng.random() < 0.3 else Who(d.one(d.w.names), True), Who(d.one(d.w.names), True)
    can = len(d.w.abilities) >= n + 2 and rng.random() < 0.35           # what one can do, or what one is like
    js = [d.one(d.w.abilities if can else d.w.states) for _ in range(n + 2)]
    out, holds = [], {}         # (who, state) -> True / False, where it follows
    how = rng.choice(["every", "every", "no", "some", "above", "below", "plain", "back"])
    told = k
    if how == "plain":
        out.append(tell("isj", A=a, j=js[0]))
        holds[(a, js[0])] = True
    elif how == "back":         # every dog is hungry; A is not hungry: A is not a dog
        out += [tell("every", k=k, j=js[0]), tell("notj", A=a, j=js[0])]
        holds[(a, js[0])] = False
    else:
        rule_of = above if how == "above" else k
        told = above if how == "below" else k           # told only that it is an animal: nothing follows about dogs
        out += [tell("no" if how == "no" else "some" if how == "some" else "every", k=rule_of, j=js[0]), tell("isa", A=a, k=told)]
        if how in ("every", "above"):
            holds[(a, js[0])] = True
        elif how == "no":
            holds[(a, js[0])] = False
    now, chain = holds.get((a, js[0])), 1
    for j, i in zip(js, js[1:n + 1]):
        r = rng.choice(["ifnotj"] * 9 + ["ifj"] if now is False else ["ifj"] * 9 + ["ifjnot"] * 4 + ["ifnotj"])     # mostly one that applies: the chain goes on
        if r == "ifj" and not can and "ifand" in d.w.frames and rng.random() < 0.25:            # both must hold, or either
            m, both = d.one(d.w.states), rng.random() < 0.7
            has = rng.choice(["isj", "isj", "notj", ""])
            out.append(tell("ifand" if both else "ifor", j=j, m=m, i=i))
            if has:
                out.append(tell(has, A=a, j=m))
                holds[(a, m)] = has == "isj"
            if both:
                now = True if now and has == "isj" else None
            else:                           # either is enough, whatever is so of the other
                now = True if now or has == "isj" else None
        else:
            out.append(tell(r, j=j, i=i))
        now = None if now is None else (True if r == "ifj" else False if r == "ifjnot" else None) if now else (True if r == "ifnotj" else None)
        if now is not None:
            holds[(a, i)] = now
            chain += 1
    also = []
    if not can and "ifhe" in d.w.frames and rng.random() < 0.3:     # what is so of one makes it so of another
        c = Who(d.one(d.w.names), True) if how == "above" else d.who()          # "every animal ...": it would be so of the rabbit as well
        i, j = d.one(d.w.states), rng.choice(js[:n + 1])
        out.append(tell("ifhe", A=a, j=j, B=c, i=i))
        also = [(tell("q_j", A=c, j=i), YES if holds.get((a, j)) else MAYBE, js.index(j) + 2)] * 2 + [(tell("q_j", A=c, j=j), MAYBE, 1)]
    fake = []
    pool = d.w.abilities if can else d.w.states
    if rng.random() < 0.7 and len(pool) >= 2 * (n + 2):            # a chain just as long that begins with what nobody is said to be
        fake = [d.one(pool) for _ in range(n + 1)]
        out += [tell(rng.choice(["ifj"] * 4 + ["ifjnot"]), j=j, i=i) for j, i in zip(fake, fake[1:])]
    out.append(tell(rng.choice(["isj", "notj"]), A=b, j=js[-1]))
    holds[(b, js[-1])] = "not" not in out[-1].frame
    rng.shuffle(out)
    qs = [(tell("q_j", A=a, j=j), YES if holds.get((a, j)) else NO if (a, j) in holds else MAYBE, i + 1) for i, j in enumerate(js)]
    qs = qs[:-1] + qs[max(0, chain - 1):chain] * 2 + [(tell("q_j", A=b, j=js[-1]), YES if holds[(b, js[-1])] else NO, 1)]
    qs += [(tell("q_j", A=a, j=j), MAYBE, max(1, i)) for i, j in enumerate(fake)] + also
    if how == "back":
        qs += [(tell("q_a", A=a, k=k), NO, 2)] * 2
    elif how != "plain":
        qs.append((tell("q_a", A=a, k=above), YES, 1))
    for j in js[:n + 1]:
        sure = [w for (w, s), v in holds.items() if s == j and v]
        if len(sure) == 1:
            qs.append((tell("q_whoj", j=j), sure[0], js.index(j) + 1))
    return out, qs


@lru_cache(maxsize=None)
def is_kind_of(x: str, k: str) -> bool:
    from nltk.corpus import wordnet as wn
    top = wn.synsets(k, "n")[0]
    s = wn.synsets(x, "n")[0]
    return s == top or top in s.closure(lambda y: y.hypernyms())


def meant(d: Draw, n: int):
    """What only the meaning of the words tells: a dog is an animal, a car is an automobile, what is hot is not cold, and a big dog and a
    small dog are two. Whatever is not said and does not follow is open."""
    rng, w = d.rng, d.w
    if not w.under:
        return None
    out, qs = [], []
    ps, turn = [d.who() for _ in range(4)], rng.random()
    if turn < 0.55:                             # who did it to what kind of thing
        v, u, p = d.one(w.acts, lambda x: x[0])
        f, did = {"v": v, "u": u, "w": p}, []
        for a in ps[:rng.randint(2, 3)]:
            k = rng.choice(list(w.under))
            x = d.one([y for y in w.under[k]])
            how = rng.choice(["act", "act", "pas", "actk", "notact", "notactk"])
            out.append(say(d, how, A=a, **f, **({"k": k} if how.endswith("k") else {"x": x})))
            did.append((a, how, k, x))
        for a, how, k, x in did:
            said, no = k if how.endswith("k") else x, how.startswith("not")
            kinds = [k] + rng.sample([y for y in w.under if y != k], min(3, len(w.under) - 1))
            for y in kinds:
                up = is_kind_of(said, y)
                qs += [(say(d, "q_didk", A=a, k=y, **f), (MAYBE if said != y else NO) if no else YES if up else MAYBE, 1)] * (2 if y == k else 1)
                them = [b for b, h, kk, xx in did if not h.startswith("not") and is_kind_of(kk if h.endswith("k") else xx, y)]
                if len(them) < 2:
                    qs.append((say(d, "q_whodidk", k=y, **f), them[0] if them else UNKNOWN, 1))
            for y in {x, rng.choice(w.under[rng.choice(list(w.under))])}:
                sure = NO if no and is_kind_of(y, said) else YES if not no and is_kind_of(said, y) else MAYBE
                qs.append((say(d, "q_did", A=a, x=y, **f), sure, 1))
    elif turn < 0.7:                            # the same in another word
        pairs = [d.one(w.same, lambda x: x[0]) for _ in range(2)]
        v, u, p = d.one(w.acts, lambda x: x[0])
        f = {"v": v, "u": u, "w": p}
        for a, (x, y) in zip(ps, pairs):
            x, y = rng.sample((x, y), 2)
            how = rng.choice(["act", "act", "pas", "notact"])
            out.append(say(d, how, A=a, x=x, **f))
            qs.append((say(d, "q_did", A=a, x=y, **f), NO if how == "notact" else YES, 1))
            qs.append((say(d, "q_whodid", x=y, **f), UNKNOWN if how == "notact" else a, 1))
            other = next(q for q in pairs if x not in q)
            if not any(is_kind_of(p, q) or is_kind_of(q, p) for p in (x, y) for q in other):
                qs.append((say(d, "q_did", A=a, x=rng.choice(other), **f), MAYBE, 1))
    else:                                       # what it is like, and which of two
        x = d.one(w.things)
        j, i = rng.sample(d.one(w.opposite, lambda y: y[0]), 2)
        m = d.one(w.opposite, lambda y: y[0])
        if turn < 0.85:
            out.append(say(d, "thej", x=x, j=j))
            qs += [(say(d, "q_thej", x=x, j=j), YES, 1), (say(d, "q_thej", x=x, j=i), NO, 1), (say(d, "q_thej", x=x, j=rng.choice(m)), MAYBE, 1)]
            z = d.one(w.things)
            qs.append((say(d, "q_thej", x=z, j=j), MAYBE, 1))
            if rng.random() < 0.5:
                out.append(say(d, "thej", x=z, j=m[0]))
        else:
            a, b = ps[:2]
            out += [say(d, "hasj", A=a, j=j, x=x), say(d, "hasj", A=b, j=i, x=x)]
            rng.shuffle(out)
            qs += [(say(d, "q_whohasj", j=j, x=x), a, 1), (say(d, "q_whohasj", j=i, x=x), b, 1), (say(d, "q_whohasj", j=m[0], x=x), UNKNOWN, 1),
                   (say(d, "q_hasj", A=a, j=j, x=x), YES, 1), (say(d, "q_hasj", A=a, j=i, x=x), MAYBE, 1), (say(d, "q_hasj", A=ps[2], j=i, x=x), MAYBE, 1)]
    rng.shuffle(out)
    return out, qs


def facts(d: Draw, n: int):
    """Two things told in general, and what they come to together: a glorp is a bird, every bird sings; does a glorp sing? What is a kind of
    what is told, up to ``n`` steps, or left to what the words mean; words that mean nothing have to be told."""
    rng, w = d.rng, d.w
    if not w.under or not w.made_up:
        return None
    k, l = rng.sample(list(w.under), 2)
    if is_kind_of(k, l) or is_kind_of(l, k):
        return None

    def under(top):
        """(a word for a kind of ``top``, what has to be told for it)"""
        if rng.random() < 0.3:                          # its own meaning says it; perhaps it is told as well
            x = d.one(w.under[top])
            return x, [say(d, "isk", n=x, k=top)] if rng.random() < 0.6 else [], 1
        told, up, steps = [], top, rng.randint(1, max(1, min(n, 3)))
        for i in range(steps):
            x = d.one(w.under[top]) if i == 0 and steps > 1 and rng.random() < 0.5 else d.one(w.made_up)
            told.append(say(d, "isk", n=x, k=up))
            up = x
        return x, told, steps
    (x, tell_x, far), (y, tell_y, _f) = under(k), under(l)
    out, qs, a, b = tell_x + tell_y, [], Who(d.one(w.names), True), Who(d.one(w.names), True)
    named = rng.random() < 0.4
    if named:                                           # and somebody is one
        out += [say(d, "isa", A=a, k=x), say(d, "isa", A=b, k=y)]
        far += 1
    how, does = rng.choice(["every", "every", "no", "no", "some"]), rng.random() < 0.5
    so = {"every": YES, "no": NO, "some": MAYBE}[how]
    s, u = d.one(w.deeds, lambda q: q[0]) if does else ("", "")
    j, i = (d.one(w.things), d.one(w.things)) if does else (d.one(w.states), d.one(w.states))
    rule = (lambda how, top, what: say(d, how + "does", k=top, s=s, x=what) if does else say(d, how, k=top, j=what))
    ask = (lambda one, who, what: (say(d, "q_does", A=who, u=u, x=what) if does else say(d, "q_j", A=who, j=what)) if named else
           say(d, "q_ndoes", n=one, u=u, x=what) if does else say(d, "q_nj", n=one, j=what))
    out.append(rule(how, k, j))
    other = rng.random() < 0.5
    if other:                                           # the same is said of the others, but the other way or of something else
        out.append(rule(rng.choice(["every", "no"]), l, i))
    if sum(is_kind_of(y, t) for t in (k,) if y not in w.made_up):
        return None
    qs += [(ask(x, a, j), so, far + 1)] * 2 + [(ask(y, b, j), MAYBE, 1), (ask(x, a, i), MAYBE, 1)]
    if not named:
        qs += [(say(d, "q_nk", n=x, k=k), YES, far)] + [(say(d, "q_nk", n=y, k=k), MAYBE, 1)]
    rng.shuffle(out)
    return out, qs


def order(d: Draw, n: int):
    """What came before what, or who is more than whom, told in pieces. Two chains of the same length, joined or not: who stands at
    an end, or was told of once, does not give the answer away."""
    rng = d.rng
    n = 0 if rng.random() < 0.35 else n                 # often just two: nothing to go by but what "before" says
    ps = [d.who() for _ in range(n + 2)]
    rival = [d.who() for _ in range(n + 2)] if rng.random() < 0.7 else []
    joined = rival and rng.random() < 0.35                  # the last of one before the first of the other
    pairs = list(zip(ps, ps[1:])) + list(zip(rival, rival[1:])) + ([(ps[-1], rival[0])] if joined else [])
    time = rng.random() < 0.6
    if time:
        did, do = d.one(d.w.doings, lambda x: x[0])
        out = [say(d, rng.choice(["bef", "aft"]), A=a, B=b, d=did) for a, b in pairs]
        fill, ask, back = {"e": do}, "q_bef", "q_aft"
    else:
        c = d.one(d.w.compare)
        out = [say(d, "more", A=a, B=b, c=c) for a, b in pairs]
        fill, ask, back = {"c": c}, "q_more", None
    drop = rng.randrange(1, n) if n > 1 and not rival and rng.random() < 0.3 else None          # a piece left out: the halves cannot be compared
    if drop is not None:
        del out[drop]
    rng.shuffle(out)
    at = {p: (0 if drop is None or i <= drop else 1, i) for i, p in enumerate(ps)}
    at.update({p: (0, len(ps) + i) if joined else (2, i) for i, p in enumerate(rival)})
    qs, everybody = [], list(at)
    for p in everybody:
        for q in everybody:
            if p != q:
                (g, i), (h, j) = at[p], at[q]
                how = say(d, back if back and rng.random() < 0.4 else ask, A=p, B=q, **fill)
                far = abs(i - j)
                qs += [(how, MAYBE if g != h else YES if i < j else NO, far if g == h and far <= n + 1 else min(n, i + j + 1))]
    if time and drop is None and (joined or not rival):
        qs += [(say(d, "q_who1", d=did), ps[0], n), (say(d, "q_wholast", d=did), (rival or ps)[-1], n)] * 3
    return out, qs


def acts(d: Draw, n: int):
    """Who did what to what: said to be so, not so, maybe so, or only said by somebody."""
    rng = d.rng
    out, qs = [], []
    ps = [d.who(odd=0.3) for _ in range(3)]
    for _ in range(min(n, 3)):
        v, u, w = d.one(d.w.acts, lambda x: x[0])
        x = rng.choice([d.one(d.w.things), d.one(d.w.beings, lambda q: q.word).word])
        a, b, c = rng.sample(ps, 3)
        f = {"v": v, "u": u, "w": w, "x": x}
        how = rng.choice(["act", "act", "pas", "notact", "mayact", "said", "nobody", "everybody"])
        fill = {"act": {"A": a}, "pas": {"A": a}, "notact": {"A": a}, "mayact": {"A": a}, "said": {"A": a, "B": b}}.get(how, {})
        out.append(say(d, how, **fill, **f))
        say_of = {"act": YES, "pas": YES, "notact": NO, "mayact": MAYBE, "said": MAYBE, "nobody": NO, "everybody": YES}[how]
        qs.append((say(d, "q_did", A=a, **f), say_of, 1))
        z = {**f, "x": d.one(d.w.things)}               # nobody spoke of this one
        qs += [(say(d, "q_did", A=a, **z), MAYBE, 0), (say(d, "q_whodid", **z), UNKNOWN, 0)]
        if how not in ("nobody", "everybody"):
            qs.append((say(d, "q_did", A=c, **f), MAYBE, 1))
        if how != "everybody":
            sure = how in ("act", "pas")
            if how != "nobody":
                it = (lambda w: w if sure else (MAYBE, w) if how in ("mayact", "said") else UNKNOWN)
                qs.append((say(d, "q_whodid", **f), it(a), 1))
                qs.append((say(d, "q_whatdid", A=a, **f), it(x), 1))
    return out, qs


def whom(d: Draw, n: int):
    """Who did it to whom: it is not the same the other way round."""
    if "to" not in d.w.frames:
        return None
    rng, out, qs = d.rng, [], []
    ps = [d.who() for _ in range(4)]
    for _ in range(min(n, 3)):
        v, u, w = d.one(d.w.acts, lambda x: x[0])
        a, b, c = rng.sample(ps, 3)
        f = {"v": v, "u": u, "w": w}
        did = (lambda x, y: say(d, rng.choice(["q_to", "q_topas"]), A=x, B=y, **f))
        how = rng.choice(["to", "topas", "to", "topas", "notto", "nottopas", "mayto"])
        out.append(say(d, how, A=a, B=b, **f))
        is_so = YES if how in ("to", "topas") else MAYBE if how == "mayto" else NO
        qs += [(did(a, b), is_so, 1), (did(c, b), MAYBE, 1)]
        back = rng.choice(["", "", "to", "topas", "notto", "nottopas"])
        if back and is_so != MAYBE:
            out.append(say(d, back, A=b, B=a, **f))
        so_back = MAYBE if not back or is_so == MAYBE else YES if back in ("to", "topas") else NO
        qs += [(did(b, a), so_back, 1)] * 2
        if is_so == YES:
            qs += [(say(d, "q_whoto", v=v, B=b), a, 1), (say(d, "q_whomto", u=u, A=a), b, 1), (say(d, "q_whowas", w=w, A=a), b, 1)]
        if so_back == YES:
            qs += [(say(d, "q_whoto", v=v, B=a), b, 1)]
        elif is_so != MAYBE:
            qs += [(say(d, "q_whoto", v=v, B=a), UNKNOWN, 1)]
    return out, qs


def unclear(d: Draw, n: int):
    """Sentences that can be read in two ways ("Anna saw the man with the lamp"), and something said before or after that settles which."""
    if "with" not in d.w.frames:
        return None
    rng, out, qs = d.rng, [], []
    for _ in range(min(n, 2)):
        v = d.one(d.w.acts, lambda x: x[0])[0]
        a, b = d.who(), d.who()
        at, x = rng.random() < 0.35, None
        x = d.one(d.w.places) if at else d.one(d.w.things)
        slot, key = ("p", "at") if at else ("x", "with")
        first = say(d, key, A=a, B=b, v=v, **{slot: x})
        more = rng.choice(["not", "not", "not", "yes", ""])
        who = rng.choice([a, b])
        said = [first]
        if more:
            said.insert(rng.randint(0, 1), say(d, {"not": "un", "yes": "did"}[more] + key, A=who, **{slot: x}))
        out += said
        one = {"not": b if who is a else a, "yes": who, "": None}[more]
        ask = (lambda w: say(d, "q_did" + key, A=w, **{slot: x}))
        if more == "not":
            qs += [(say(d, "q_who" + key, **{slot: x}), one, 2)] * 2 + [(ask(one), YES, 2), (ask(who), NO, 1)]
        elif more == "yes":
            qs += [(say(d, "q_who" + key, **{slot: x}), one, 1), (ask(one), YES, 1)]
        else:
            qs += [(ask(rng.choice([a, b])), MAYBE, 1)]
    return out, qs


def settled(d: Draw, n: int):
    """A sentence that can be read in two ways, and what settles it is not said but follows: "Anna saw Peter with the lamp. Anna is sad. If
    someone is sad, they are poor. Nobody who is poor had the lamp." So it was Peter. Which way to read the first sentence is known
    only after some thinking: a reason to go back to it. In a third of them the rules begin with what neither is said to be, and it stays open."""
    if "ifunwith" not in d.w.frames:
        return None
    rng, v = d.rng, d.one(d.w.acts, lambda x: x[0])[0]
    a, b, at = d.who(), d.who(), rng.random() < 0.35
    x = d.one(d.w.places if at else d.w.things)
    slot, key = ("p", "at") if at else ("x", "with")
    who, holds = rng.choice([a, b]), rng.random() < 0.67
    other = b if who is a else a
    js, idle = ([d.one(d.w.states) for _ in range(min(n, 3) + k)] for k in (0, 1))
    rest = [say(d, "ifj", j=j, i=i) for q in (js, idle) for j, i in zip(q, q[1:])]
    rest += [say(d, "ifun" + key, j=js[-1], **{slot: x}), say(d, "isj", A=who, j=js[0] if holds else d.one(d.w.states)), say(d, "isj", A=other, j=idle[0])]
    rng.shuffle(rest)
    ask, whose, steps = (lambda w: say(d, "q_did" + key, A=w, **{slot: x})), say(d, "q_who" + key, **{slot: x}), len(js) + 1
    if holds:
        qs = [(whose, other, steps)] * 2 + [(ask(other), YES, steps), (ask(who), NO, steps - 1)]
    else:
        qs = [(ask(who), MAYBE, steps), (ask(other), MAYBE, steps), (whose, (MAYBE, a, b), steps)]
    return [say(d, key, A=a, B=b, v=v, **{slot: x})] + rest, qs


def deeds(d: Draw, n: int):
    """Who does what, and what follows from doing it: a chain of up to ``n`` rules, beside others that lead nowhere."""
    if not d.w.deeds:
        return None
    rng = d.rng
    a, b = d.who(), d.who()
    vs = [d.one(d.w.deeds, lambda x: x[0]) for _ in range(min(n, len(d.w.deeds) - 5) + 2)]
    xs = [d.one(d.w.things) for _ in vs]
    out, does, state = [], {}, {}               # does: (who, i) -> True / False, where it follows
    told = xs[0]
    if rng.random() < 0.25:                     # carries a dog; whoever carries an animal ...
        told, xs[0] = d.one(d.w.kinds, lambda x: x[0])
    first = rng.random() < 0.8
    out.append(say(d, "does" if first else "notdoes", A=a, s=vs[0][0], u=vs[0][1], x=told if first else xs[0]))
    now, depth = first, {0: 0}
    if told == xs[0] or not first:
        does[(a, 0)] = now
    for i in range(len(vs) - 2):
        f = dict(s=vs[i][0], u=vs[i][1], x=xs[i], o=vs[i + 1][1], t=vs[i + 1][0], y=xs[i + 1])
        r = rng.choice(["ifnotdo"] * 9 + ["ifdo"] if now is False else ["ifdo"] * 9 + ["ifdonot"] * 4 + ["ifnotdo"] + ["state"] * 2)
        if r == "state":                        # does it, so is so, so does that
            j = d.one(d.w.states)
            out += [say(d, "ifdois", s=f["s"], x=f["x"], j=j), say(d, "ifisdo", j=j, o=f["o"], y=f["y"])]
            now = True if now else None
            if now:
                state[j] = i + 1
        elif r == "ifdo" and "ifdoand" in d.w.frames and rng.random() < 0.2 and len(d.w.deeds) > 2 * len(vs):
            q, z, has = d.one(d.w.deeds, lambda x: x[0]), d.one(d.w.things), rng.random() < 0.6
            out.append(say(d, "ifdoand", s=f["s"], x=f["x"], r=q[0], z=z, o=f["o"], y=f["y"]))
            if has:
                out.append(say(d, "alsodoes", A=a, r=q[0], z=z))
            now = True if now and has else None
        else:
            out.append(say(d, r, **f))
            now = None if now is None else (r != "ifdonot" if now else None) if r != "ifnotdo" else (None if now else True)
        if now is None:
            break
        does[(a, i + 1)], depth[i + 1] = now, i + 1
    fake = []
    if rng.random() < 0.7:                      # a chain just as long that begins with what nobody is said to do
        room = max(2, min(len(vs) - 1, len(d.w.deeds) - len(vs)))
        fake = [(d.one(d.w.deeds, lambda x: x[0]), d.one(d.w.things)) for _ in range(room)]
        for (v, x), (o, y) in zip(fake, fake[1:]):
            out.append(say(d, rng.choice(["ifdo"] * 4 + ["ifdonot"]), s=v[0], u=v[1], x=x, o=o[1], t=o[0], y=y))
    k = len(vs) - 1                             # the other one does something of its own, and maybe the last thing
    out.append(say(d, "does", A=b, s=vs[k][0], u=vs[k][1], x=xs[k]))
    does[(b, k)] = True
    rng.shuffle(out)
    qs = []
    for i, (s, u) in enumerate(vs):
        held = does.get((a, i))
        qs.append((say(d, "q_does", A=a, u=u, x=xs[i]), YES if held else NO if held is False else YES if i == 0 and first else MAYBE, depth.get(i, 1)))
        if held:
            qs += [(say(d, "q_whatdoes", A=a, u=u), xs[i], depth[i]), (say(d, "q_whodoes", s=s, x=xs[i]), a, depth[i])]
        elif (a, i) not in does and i:
            qs.append((say(d, "q_whatdoes", A=a, u=u), UNKNOWN, 1))
    for i, ((_s, u), x) in enumerate(fake):
        qs.append((say(d, "q_does", A=a, u=u, x=x), MAYBE, max(1, i)))
    if told != xs[0] and first:
        qs.append((say(d, "q_whatdoes", A=a, u=vs[0][1]), told, 0))
    qs += [(say(d, "q_does", A=b, u=vs[0][1], x=xs[0]), MAYBE, 1), (say(d, "q_whodoes", s=vs[k][0], x=xs[k]), b, 1), (say(d, "q_whatdoes", A=b, u=vs[k][1]), xs[k], 1)]
    qs += [(say(d, "q_j", A=a, j=j), YES, i) for j, i in state.items()]
    return out, qs


def answer(a) -> Tuple[int, Tuple[str, ...]]:
    """What the worlds say, as (how, what)."""
    how, what = (YES, (a,)) if not isinstance(a, (int, tuple)) else (a, ()) if isinstance(a, int) else (a[0], a[1:])
    return how, tuple(sorted(w.word if isinstance(w, Who) else w for w in what))


WORLDS = {"things": things_and_places, "rules": kinds_and_rules, "order": order, "acts": acts, "deeds": deeds, "whom": whom, "unclear": unclear, "settled": settled, "meant": meant, "facts": facts}
OFTEN = [*WORLDS, "meant", "meant", "order"]         # so that meaning is worth knowing; and before and after had been forgotten


LEANS = re.compile(r"\b(it|him|her)\b", re.I)          # stands for something in the sentence before


def pronouns(story: List[Said], rng: random.Random, things: Sequence[str] = ()) -> List[Said]:
    """Say "she" for whoever the sentence before was about, "it" for the thing in it and "him" for the other one, where nothing else in
    it could be meant."""
    out = []
    for i, s in enumerate(story):
        a = dict(s.fill).get("A")
        if i and s.frame.startswith("{A}") and isinstance(a, Who) and a.gender and rng.random() < 0.6:
            before = dict(story[i - 1].fill)
            others = [w for w in before.values() if isinstance(w, Who) and w != a and (w.gender in ("", a.gender))]
            if before.get("A") == a and story[i - 1].frame.startswith("{A}") and not others:
                s = Said(s.frame, tuple((k, Who(a.gender) if k == "A" else v) for k, v in s.fill))
        if i and things:
            before, frame = story[i - 1], s.frame
            had, now = dict(before.fill), dict(story[i].fill)
            x, b = now.get("x"), now.get("B")
            if (x in things and had.get("x") == x and re.search(r"\bthe (\w+ )?\{x\}", before.frame, re.I) and "{p}" not in before.frame and "the {x}" in frame.lower() and "{B} the {x}" not in frame
                    and not [w for w in had.values() if w != x and (w in things or isinstance(w, Who) and not w.gender and not w.name)]
                    and rng.random() < 0.5):
                frame = frame.replace("the {x}", "it").replace("The {x}", "It")
            if isinstance(b, Who) and b.gender and "{B}" in frame and frame[frame.index("{"):][:3] != "{B}" and b in had.values() and rng.random() < 0.5:
                if not [w for w in had.values() if isinstance(w, Who) and w != b and w.gender in ("", b.gender)] and dict(s.fill).get("A") != b:
                    frame = frame.replace("{B}", {"he": "him", "she": "her"}[b.gender], 1)
            s = Said(frame, s.fill)
        out.append(s)
    return out


def make(rng: random.Random, words: Words, size: Tuple[int, int] = (1, 4), worlds: Tuple[int, int] = (1, 3), only: str = "", among: Sequence[str] = (), deep: float = 0.0,
         untold: float = 0.0) -> Puzzle:
    """One story of several worlds and a question about one of them. ``deep``: how often one of the questions that need the longest
    chain is asked; ``untold``: how often what it is about was never told."""
    while True:
        try:
            d = Draw(words, rng)
            names = [only] if only else []
            names += [rng.choice(among or OFTEN) for _ in range(rng.randint(*worlds) - len(names))]
            got = []
            for w in names:
                n = rng.randint(*size)
                r = WORLDS[w](d, n + 2 if w == "things" else n)
                if r is None:
                    break
                got.append((w, *r))
            if len(got) < len(names):
                continue
        except RuntimeError:
            continue
        kind, _story, qs = got[0]
        qs = [(q, *answer(a), n) for q, a, n in qs]
        want = rng.choice(sorted({(q[1], bool(q[2])) for q in qs}))          # every kind of answer about as often
        q, how, what, steps = rng.choice([x for x in qs if (x[1], bool(x[2])) == want])
        if deep and rng.random() < deep:
            most = max(x[3] for x in qs)
            far = [x for x in qs if x[3] >= max(2, most - 1)] or qs
            want = rng.choice(sorted({(x[1], bool(x[2])) for x in far}))
            q, how, what, steps = rng.choice([x for x in far if (x[1], bool(x[2])) == want])
        if untold and rng.random() < untold:
            asks = any(q.frame in f for k, f in words.frames.items() if k.startswith(("q_who", "q_what", "q_where", "q_first")))
            got, how, what, steps = got[1:], UNKNOWN if asks else MAYBE, (), 0
        parts, story = [pronouns(s, rng, words.things if words.dress else ()) for _w, s, _q in got], []
        while any(parts):                   # the worlds told in turns, each in its own order
            i = rng.choice([i for i, p in enumerate(parts) if p])
            n = 1
            while n < len(parts[i]) and (LEANS.search(parts[i][n].frame) or any(isinstance(v, Who) and v.word in ("he", "she") for v in dict(parts[i][n].fill).values())):
                n += 1                      # a pronoun stays with the sentence it leans on
            story += parts[i][:n]
            del parts[i][:n]
        return Puzzle(story, q, how, what, kind, steps)


# --------------------------------------------------------------------------- reading them
def text_of(s: Said, lang: str = "en") -> str:
    sp = data(lang)["spelling"]

    def put(m):
        slot, _, form = m[1].partition(":")
        v = s.get(slot)
        if isinstance(v, Who):
            v, form = sp.get(v.word, v.word), "" if v.name or v.word in ("he", "she") else "the"
        return plural(v, lang) if form == "s" else f"{sp[form][v in sp['fem']]} {v}" if form else v
    t = " " + re.sub(r"\{([\w:]+)\}", put, s.frame)          # "an owl" at the beginning as well
    for x, y in sp["join"]:
        t = t.replace(x, y)
    t = t[1:]
    i = 1 if t[0] == "¿" else 0
    return t[:i] + t[i].upper() + t[i + 1:]


class ReadPuzzles:
    """Trees of the sentences, as the encoder reads them. A frame is read once for each kind of filler (name, noun, pronoun), with
    stand-ins, and the words are then exchanged in the tree; so a story costs no reading, and its trees have the encoder's faults."""

    def __init__(self, lang: str = "en"):
        from naomi.reader import Reader
        self.rd, self.lang, self.trees = Reader(lang=lang), lang, {}
        self.others: Dict[tuple, list] = {}         # (word, part of speech) -> what else it may be
        self.closed = False         # True: read no frame that was not read before (for copies that only make puzzles)

    def shape(self, s: Said) -> Tuple[Said, Dict[str, tuple]]:
        """(the sentence with its stand-ins, {stand-in: (the word, as it stands there; its slot; what fills it)})"""
        fill, swap, k = {}, {}, 0
        d = data(self.lang)
        stand, fem = d["stand_in"], d["spelling"]["fem"]
        for slot, v in s.fill:
            if "{" + slot not in s.frame:
                continue
            if isinstance(v, Who):
                if v.word in ("he", "she"):
                    fill[slot] = v
                    continue
                c = stand["name" if v.name else "noun_f" if v.word in fem else "noun"][k]
                k += 1
                fill[slot] = Who(c, v.name)
                swap[c.lower()] = v.word, slot, v
            elif slot in stand:
                c = stand[slot + "_f" if v in fem else slot][0]
                many = "{" + slot + ":s}" in s.frame
                fill[slot] = c
                swap[plural(c, self.lang) if many else c] = plural(v, self.lang) if many else v, slot, v
            else:
                fill[slot] = v          # verbs and comparisons are read as they are: their forms differ too much to exchange
        return Said(s.frame, tuple(sorted(fill.items()))), swap

    def also(self, shape: Said, slot: str, v, n) -> list:
        """What else the word ``n`` may be, as the encoder has it: read once, in the first sentence it stands in. Without it the words that can
        be answers would be the only ones with nothing else that they may be, in puzzles and nowhere else."""
        key = n.token, n.pos
        if key not in self.others:
            if self.closed:
                raise KeyError(key)
            from naomi.tree import walk
            t = self.rd.read(text_of(Said(shape.frame, tuple({**dict(shape.fill), slot: v}.items())), self.lang)).tree
            it = next((x for x, _d, _p in walk(t.root) if x.token == n.token and x.implied is None), None)
            may = [] if it is None else [(1.0 - sum(x[0] for x in it.also), it.lemma, list(it.senses), dict(it.form)), *it.also]
            self.others[key] = [x for x in may if list(x[2]) != list(n.senses)]
        return list(self.others[key])

    def __call__(self, s: Said):
        from naomi.reader import make_node
        from naomi.tree import copy_tree, walk
        shape, swap = self.shape(s)
        t = self.trees.get(shape)
        if t is None:
            if self.closed:
                raise KeyError(shape)
            t = self.trees[shape] = self.rd.read(text_of(shape, self.lang))
        tree = copy_tree(t.tree)
        for n, _d, _p in walk(tree.root):
            if n.token in swap and n.implied is None:
                new, slot, v = swap[n.token]
                m = make_node(n.rel, new, n.token_index, n.pos, None, list(n.subtypes), self.lang, strict_pos=True)
                n.token, n.lemma, n.senses, n.kind, n.form = m.token, m.lemma, m.senses, m.kind, {**m.form, **{d: v for d, v in n.form.items() if n.helpers and d not in m.form}}
                n.also = self.also(shape, slot, v, n)
        return tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=3)
    ap.add_argument("--trees", action="store_true")
    ap.add_argument("--lang", default="en")
    a = ap.parse_args()
    rng, words, read = random.Random(1), Words(lang=a.lang), ReadPuzzles(a.lang) if a.trees else None
    for _ in range(a.show):
        p = make(rng, words)
        print(f"[{p.kind}, {p.steps}] " + " ".join(text_of(s, a.lang) for s in p.story))
        print("   ", text_of(p.question, a.lang), "->", SHOWN[p.how], *p.what)
        if a.trees:
            from naomi.tree import compact
            for s in [*p.story, p.question]:
                print("       ", compact(read(s)))


if __name__ == "__main__":
    main()
