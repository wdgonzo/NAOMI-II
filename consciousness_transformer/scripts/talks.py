"""Practice conversations with whole replies, in pairs: one thing that was said is changed, and the right reply changes with it.

A small world is told in sentences (who is where, who has what, and what changes), something is asked, and the reply is what a person would say: with the
reason in it ("No, she is in the barn."), that it is not known, or a question back where "she" could be two people. The world is the teacher and never
part of the mind; all words and sentences are data (``data/talks/<lang>.json``). What the reply rests on is noted (``rests``), to measure by, never shown.

  python scripts/talks.py --show 10            python scripts/talks.py --count 2000"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]


def words(part: str, lang: str = "en") -> dict:
    """``part``: "train", or "new" for the quarter of the words that training never shows."""
    d = json.loads((ROOT / "data" / "talks" / f"{lang}.json").read_text(encoding="utf-8"))
    for k in ("she", "he", "things", "places"):
        new = d[k][3::4]
        d[k] = new if part == "new" else [w for w in d[k] if w not in new]
    return d


@dataclass
class Talk:
    said: List[str]
    asked: str
    reply: str
    kind: str                                   # which reply it is
    rests: List[int] = field(default_factory=list)      # the sentences that it rests on


def happens(events) -> Tuple[Dict, Dict, Dict, Dict]:
    """(who is where, who has what, who lost what, {("at", who) or ("has", what): the sentence that says so}) after all that was told."""
    at, has, lost, by = {}, {}, {}, {}
    for i, (k, a, b, x, p) in enumerate(events):
        if k in ("be", "go"):
            at[a], by["at", a] = p, i
        elif k == "lose":
            has[x], lost[x], by["has", x] = None, a, i
        else:
            has[x], by["has", x] = b if k == "give" else a, i
            lost.pop(x, None)
    return at, has, lost, by


def holds(events) -> bool:
    """Nobody gives or loses what somebody else has, or goes to where they are."""
    at, has = {}, {}
    for k, a, b, x, p in events:
        if k in ("be", "go"):
            if at.get(a) == p or k == "be" and a in at:
                return False
            at[a] = p
        elif k in ("give", "lose"):
            if has.get(x) != a:
                return False
            has[x] = b if k == "give" else None
        elif has.get(x):
            return False
        else:
            has[x] = a
    return True


class Maker:
    def __init__(self, part: str = "train", lang: str = "en"):
        self.d = words(part, lang)
        self.sex = {w: s for s in ("she", "he") for w in self.d[s]}

    def put(self, frame: str, short=(), **f) -> str:
        """``short``: those that are only called she or he."""
        def one(m):
            slot, _dot, how = m[1].partition(".")
            v = f[slot]
            if v in self.sex and (how or v in short):
                subject = how == "s" or not how and (m.start() == 0 or frame[:m.start()].rstrip().split(" ")[-1] in self.d["before_a_subject"])
                return self.d["pronouns"][self.sex[v]][0 if subject else 1]
            return v
        t = re.sub(r"\{([\w.]+)\}", one, frame)
        return t[0].upper() + t[1:]

    def tell(self, events, rng) -> List[str]:
        out, last = [], None
        for k, a, b, x, p in events:
            short = [a] if a == last and rng.random() < 0.6 and not (b and self.sex[b] == self.sex[a]) else []
            out.append(self.put(rng.choice([s for s in self.d["say"][k] if out or not s.startswith("Then")]), short, A=a, B=b, x=x, p=p))
            last = a if not b else None
        return out

    def events(self, rng):
        n, sexes = rng.randint(1, 3), ["she", "he"]
        who = []
        while len(who) < max(n, 2):
            w = rng.choice(self.d[rng.choice(sexes)])
            if w not in who:
                who.append(w)
        things, places = rng.sample(self.d["things"], 2), rng.sample(self.d["places"], 3)
        ev, long = [], rng.randint(1, 6)
        while len(ev) < long:                   # one after another, each such that it can happen after the rest
            k, a = rng.choice(list(self.d["say"])), rng.choice(who[:n])
            e = k, a, rng.choice([w for w in who if w != a]) if k == "give" else None, None if k in ("be", "go") else rng.choice(things), rng.choice(places) if k in ("be", "go") else None
            if holds([*ev, e]):
                ev.append(e)
        return ev, who, things, places

    def reply(self, ev, ask) -> Tuple[str, dict, List[int]]:
        kind, a, x, p = ask
        at, has, lost, by = happens(ev)
        if kind in ("where", "in"):
            rests = [by["at", a]] if a in at else []
            if a not in at:
                return "where?" if kind == "where" else "in ?", dict(A=a), rests
            return ("where", dict(A=a, p=at[a]), rests) if kind == "where" else ("in yes", dict(A=a, p=p), rests) if at[a] == p else ("in no", dict(A=a, q=at[a]), rests)
        h, rests = has.get(x), [by["has", x]] if ("has", x) in by else []
        if kind == "whohas":
            return ("whohas", dict(A=h, x=x), rests) if h else ("whohas?", dict(x=x), rests)
        if kind == "has":
            return ("has yes", dict(A=a, x=x), rests) if h == a else ("has no", dict(B=h, x=x), rests) if h else ("has lost", dict(A=a, x=x), rests) if lost.get(x) == a else ("has ?", dict(x=x), rests)
        if not h:
            return "wherex??", dict(x=x), rests
        return ("wherex", dict(A=h, x=x, p=at[h]), rests + [by["at", h]]) if h in at else ("wherex?", dict(A=h, x=x), rests)

    def pair(self, rng: random.Random) -> Tuple[Talk, Talk]:
        """Two talks that differ in one sentence and in the reply. Every kind of reply is about as frequent as the others."""
        want = rng.choice(list(self.d["reply"]))
        while True:
            ev, who, things, places = self.events(rng)
            spoken = [w for w in who if any(w in e[1:3] for e in ev)]
            ask = rng.choice(list(self.d["ask"])), rng.choice(spoken), rng.choice(things), rng.choice(places)
            i = rng.randrange(len(ev))
            k, a, b, x, p = ev[i]
            other = list(ev)
            other[i] = rng.choice([(k, a, b, x, rng.choice(places)) if p else (k, a, b, rng.choice(things), None), (k, rng.choice(who), b, x, p), ("lose", a, None, x, None) if x else ("go", a, None, None, rng.choice(places))])
            if other[i] == ev[i] or other[i][1] == other[i][2] or not holds(other):
                continue
            one, two = self.reply(ev, ask), self.reply(other, ask)
            if one[:2] == two[:2]:
                continue
            seed, out = rng.random(), []
            by_name = rng.random() < 0.5
            for e, (kind, fill, rests) in ((ev, one), (other, two)):
                r = random.Random(seed)             # said in the same way, but for what differs
                told, about = self.tell(e, r), [w for w in who if any(w in x[1:3] for x in e)]
                same = [w for w in about if self.sex[w] == self.sex[ask[1]]]
                short = ask[0] in ("where", "in", "has") and not by_name
                if short and len(same) > 1:         # "she" could be two: which is meant?
                    kind, fill, rests = "which", dict(A=same[0], B=same[1]), []
                elif short and not same:        # or nobody
                    kind, fill, rests = "whom", {}, []
                q = self.put(r.choice(self.d["ask"][ask[0]]), [ask[1]] if short else (), A=ask[1], x=ask[2], p=ask[3])
                named = [ask[1]] if ask[0] in ("where", "in", "has") else []
                out.append(Talk(told, q, self.put(r.choice(self.d["reply"][kind]), named if kind != "which" else (), **fill), kind, sorted(rests)))
            if out[0].reply != out[1].reply and want in (out[0].kind, out[1].kind):
                return out[0], out[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0), ap.add_argument("--count", type=int, default=0), ap.add_argument("--part", default="train")
    a = ap.parse_args()
    m, rng = Maker(a.part), random.Random(1)
    for _ in range(a.show):
        for t in m.pair(rng):
            print(" ".join(t.said), "|", t.asked, "->", t.reply, t.rests)
        print()
    if a.count:
        ts = [m.pair(rng) for _ in range(a.count)]
        kinds = Counter(t.kind for p in ts for t in p)
        print({k: round(n / len(ts) / 2, 3) for k, n in kinds.most_common()})
        short = {w for v in m.d["pronouns"].values() for w in v}
        print("a pronoun in the question:", round(sum(bool(short & set(p[0].asked.rstrip("?").split())) for p in ts) / len(ts), 2), "sentences told:", round(sum(len(p[0].said) for p in ts) / len(ts), 1),
              "different talks:", len({(*t.said, t.asked) for p in ts for t in p}), "of", 2 * len(ts))


if __name__ == "__main__":
    main()
