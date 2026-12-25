"""Puzzle worlds of mathematics, for the mind: scripts/train_mind.py --puzzles sums. The same kind of thing as scripts/puzzles.py: what the
story says is in memory, the answer follows from it, and what was not told is not known. No fact and no rule is to go into the weights: a
number is a name without a point, so 3 + 4 = 7 cannot be learned, only looked up; a rule holds for a sign if the story says so ("a - b = b - a"
is told as often as "a + b = b + a"), and where it is left out the answer is "not known".

  facts     (a) a stored fact:  3 + 4 = 7.   3 + 4 = ?      4 + 3 = ? is not known
  swap      (b) with a rule:    3 + 4 = 7.  a + b = b + a.   4 + 3 = ?
  chain     (b) x < y.  y < z.  if a < b and b < c then a < c.   x < z ?
  same          (b) x = y.  if a = b then a + c = b + c.   x + 5 = y + 5 ?
  value     (c) x = 3 + 4.  y = x + 2.  3 + 4 = 7.  7 + 2 = 9.   y = ?
  columns   (c) long addition, digit by digit, with the digit facts in memory:  4 7 + 5 8 = _ ? _

  python scripts/sums.py --show 2             python scripts/sums.py --check 3000      (a second program, which sees only the story, agrees)

The trees are the right ones (scripts/formulas.py), not read by the encoder: it has not been trained on formulas yet."""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from formulas import conllu, row, text_of as spelled  # noqa: E402,F401
from puzzles import MAYBE, NO, SHOWN, UNKNOWN, YES, Puzzle  # noqa: E402

DO = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}
ASK = ("var", "?")
EASY = dict(size=(1, 1), worlds=(1, 1))
USUAL = dict(size=(1, 4), worlds=(1, 2), deep=0.4, untold=0.04)
LONG = dict(size=(5, 7), worlds=(1, 2), deep=0.5)
DEEP = [dict(size=(n, n), worlds=(1, 1), only=w, deep=1.0) for n in (2, 4, 6, 8) for w in ("chain", "value", "columns")]        # 6 and 8: longer than any in training


def num(v):
    return "num", str(v)


def name(x):
    return "name", x


def var(x):
    return "var", x


def op(sign, a, b):
    return "op", sign, a, b


def eq(a, b, sign="="):
    return "is", sign, a, b


def whether(s):
    return "whether", s


class Words:
    """Letters that are names; a quarter of them is met only in tests."""

    def __init__(self, part: str = "train", lang: str = "math"):
        xs = "defghijklmnopqrstuvwxyz"                  # a, b, c stand for anything
        self.names = [x for i, x in enumerate(xs) if (i % 4 == 3) == (part == "new")]
        self.things, self.dress, self.frames = [], None, {}


def fact(sign, a, b, wrong=None):
    return eq(op(sign, num(a), num(b)), num(DO[sign](a, b) if wrong is None else wrong))


def some_facts(r, n, signs="+-*"):
    """{(sign, a, b): value}, a few of them false: what memory says counts, not what is so."""
    out = {}
    while len(out) < n:
        s, a, b = r.choice(signs), r.randint(0, 9), r.randint(0, 9)
        out[s, a, b] = r.randint(0, 81) if r.random() < 0.15 else DO[s](a, b)
    return out


# --------------------------------------------------------------------------- the worlds: (story, [(question, answer, steps)])
def facts(r, w, n):
    told = some_facts(r, 2 * n + r.randint(1, 3))
    qs = []
    for (s, a, b), v in told.items():
        other = r.choice([x for x in [*told.values(), v + 1, v + 10] if x != v])
        qs += [(eq(op(s, num(a), num(b)), ASK), (YES, str(v)), 1), (whether(eq(op(s, num(a), num(b)), num(v))), YES, 1), (whether(eq(op(s, num(a), num(b)), num(other))), NO, 1)]
        t = r.choice("+-*".replace(s, ""))
        for q in ((s, b, a), (t, a, b)):                # turned round, or with another sign
            if q not in told:
                qs += [(eq(op(q[0], num(q[1]), num(q[2])), ASK), UNKNOWN, 1), (whether(eq(op(q[0], num(q[1]), num(q[2])), num(v))), MAYBE, 1)]
    return [fact(*k, wrong=v) for k, v in told.items()], qs


def swap(r, w, n):
    told = some_facts(r, 2 * n + 1)
    rule = {s for s in "+-*" if r.random() < 0.5}
    story = [fact(*k, wrong=v) for k, v in told.items()] + [eq(op(s, var("a"), var("b")), op(s, var("b"), var("a"))) for s in rule]
    qs = []
    for (s, a, b), v in told.items():
        if (s, b, a) in told or a == b:
            continue
        q = op(s, num(b), num(a))
        qs += [(eq(q, ASK), (YES, str(v)) if s in rule else UNKNOWN, 2), (whether(eq(q, num(v))), YES if s in rule else MAYBE, 2)]
    return (story, qs) if qs else None


def chain(r, w, n):
    signs = r.sample("=<>", 2)
    goes, turns = ({s for s in signs if r.random() < p} for p in (0.65, 0.3))
    names = r.sample(w.names, min(len(w.names), 2 * (n + 1)))
    k = min(n + 1, len(names) // 2)
    story, qs, a, b, c = [], [], *map(var, "abc")
    for s, xs in zip(signs, (names[:k], names[k:2 * k])):
        story += [eq(name(x), name(y), s) for x, y in zip(xs, xs[1:])]
        if s in goes:
            story.append(("if", ("and", eq(a, b, s), eq(b, c, s)), eq(a, c, s)))
        if s in turns:
            story.append(("if", eq(a, b, s), eq(b, a, s)))
        for i in range(k):
            for j in range(k):
                if i != j:
                    so = (j == i + 1 or s in goes and j > i) or s in turns and (j == i - 1 or s in goes)
                    qs.append((whether(eq(name(xs[i]), name(xs[j]), s)), YES if so else MAYBE, abs(i - j)))
    other = whether(eq(name(names[0]), name(names[k]), signs[0]))
    return story, qs + [(other, MAYBE, 1)]


def same(r, w, n):
    names = r.sample(w.names, min(2 * n, len(w.names) - 1) // 2 * 2)
    pairs = list(zip(names[::2], names[1::2]))
    rule = {s for s in "+-*" if r.random() < 0.5}
    a, b, c = map(var, "abc")
    story = [eq(name(x), name(y)) for x, y in pairs] + [("if", eq(a, b), eq(op(s, a, c), op(s, b, c))) for s in rule]
    qs = []
    for x, y in pairs:
        s, k = r.choice("+-*"), r.randint(0, 9)
        qs += [(whether(eq(op(s, name(x), num(k)), op(s, name(y), num(k)))), YES if s in rule else MAYBE, 2),
               (whether(eq(op(s, name(x), num(k)), op(s, name(y), num(k + 1)))), MAYBE, 2)]
    if len(pairs) > 1:
        s = r.choice("+-*")
        qs.append((whether(eq(op(s, name(pairs[0][0]), num(2)), op(s, name(pairs[1][1]), num(2)))), MAYBE, 2))
    return story, qs


def value(r, w, n):
    """Each name is worth what is done to the one before it. One fact may be missing: from there on nothing is known."""
    names = r.sample(w.names, min(n, len(w.names)))
    v, story, need, worth = r.randint(0, 9), [], [], []
    before = num(v)
    for x in names:
        s, b = r.choice("+-*" if v < 20 else "-"), r.randint(1, 9)
        got = DO[s](v, b)
        story.append(eq(name(x), op(s, before, num(b))))
        need.append((s, v, b, got))
        worth.append(got)
        before, v = name(x), got
    gone = r.randrange(len(names)) if r.random() < 0.25 else len(names)
    if need[gone:] and need[gone] in need[:gone]:
        gone = len(names)
    known = {k[:3]: k[3] for k in need[:gone] + need[gone + 1:]}
    if gone < len(names) and need[gone][:3] in known:
        gone = len(names)
    known.update({k: x for k, x in some_facts(r, n + 1).items() if k not in known and all(k != q[:3] for q in need)})
    qs = [(eq(name(x), ASK), (YES, str(worth[i])) if i < gone else UNKNOWN, i + 1) for i, x in enumerate(names)]
    return story + [fact(*k, wrong=x) for k, x in known.items()], qs


def digit_fact(a, b):
    return eq(op("+", num(a), num(b)), ("digits", str(a + b)))


def by_columns(x: str, y: str, has):
    """The digits of the sum, last first, and what is looked up for each: None from the column on whose fact is not there."""
    out, over = [], 0
    for i in range(1, max(len(x), len(y)) + 1):
        a, b = int(x[-i]), int(y[-i])
        need = [(a, b)] + [((a + b) % 10, 1)] * over
        if any(k not in has for k in need):
            return out, True
        s = a + b + over
        out.append(str(s % 10))
        over = s // 10
    return out + ["1"] * over, False


def columns(r, w, n):
    x, y = (str(r.randint(10 ** (n - 1), 10 ** n - 1)) for _ in range(2))
    need, over = [], 0
    for a, b in zip(map(int, reversed(x)), map(int, reversed(y))):
        need += [(a, b)] + [((a + b) % 10, 1)] * over
        over = (a + b + over) // 10
    has = set(need)
    if r.random() < 0.25:
        has.discard(r.choice(need))
    lost = set(need) - has
    while len(has) < min(100, len(set(need)) + r.randint(1, 5)):
        k = r.randint(0, 9), r.randint(0, 9)
        if k not in lost and k[::-1] not in lost:
            has.add(k)
    has -= {k[::-1] for k in lost}
    digits, _broken = by_columns(x, y, has)
    size, qs = len(str(int(x) + int(y))), []
    for i in range(size):
        form = "".join("?" if j == i else "_" for j in reversed(range(size)))
        qs.append((eq(op("+", ("digits", x), ("digits", y)), ("digits", form)), (YES, digits[i]) if i < len(digits) else UNKNOWN, i + 1))
    return [digit_fact(*k) for k in sorted(has)], qs


WORLDS = {"facts": facts, "swap": swap, "chain": chain, "same": same, "value": value, "columns": columns}


def make(rng, words, size=(1, 4), worlds=(1, 2), only="", deep=0.0, untold=0.0) -> Puzzle:
    """As in scripts/puzzles.py."""
    while True:
        names = ([only] if only else [])
        names += rng.sample(list(WORLDS), max(0, rng.randint(*worlds) - len(names)))
        got = [WORLDS[w](rng, words, rng.randint(*size)) for w in names]
        if not got or any(g is None for g in got) or len(set(names)) < len(names):
            continue
        if len(got) > 1 and any(answers_of(q, sum((g[0] for g in got), [])) != a for q, a, _n in got[0][1]):
            continue                                    # another world told something that bears on it
        qs = [(q, *(a if isinstance(a, tuple) else (a, "")), n) for q, a, n in got[0][1]]
        if deep and rng.random() < deep:
            most = max(x[3] for x in qs)
            qs = [x for x in qs if x[3] >= max(1, most - 1)]
        want = rng.choice(sorted({(x[1], bool(x[2])) for x in qs}))
        q, how, what, steps = rng.choice([x for x in qs if (x[1], bool(x[2])) == want])
        if untold and rng.random() < untold:
            got, how, what, steps = got[1:], MAYBE if q[0] == "whether" else UNKNOWN, "", 0
        story = [s for g in got for s in g[0]]
        rng.shuffle(story)
        return Puzzle(story, q, how, (what,) if what else (), names[0], steps)


# --------------------------------------------------------------------------- the same answers by another way, from the story alone
def fits(p, e, bound):
    """The letters' values that make ``p`` into ``e``, or None."""
    if p[0] == "var" and p != ASK:
        if p[1] in bound:
            return bound if bound[p[1]] == e else None
        return {**bound, p[1]: e}
    if not isinstance(p, tuple) or not isinstance(e, tuple):
        return bound if p == e else None
    if len(p) != len(e):
        return None
    for x, y in zip(p, e):
        bound = (bound if x == y else None) if not isinstance(x, tuple) else fits(x, y, bound)
        if bound is None:
            return None
    return bound


def put_in(p, bound):
    return bound.get(p[1], p) if p[0] == "var" else tuple(put_in(x, bound) if isinstance(x, tuple) else x for x in p)


def answers_of(q, story):
    rules = [s for s in story if s[0] == "if"]
    same_ = [s for s in story if s[0] == "is" and s[2][0] == "op" and s[2][2][0] == "var"]
    known = {s for s in story if s[0] == "is" and s not in same_}
    more = True
    while more:                                         # all that follows, for rules that make no new expressions
        new = set()
        for _i, given, then in rules:
            if then[2][0] == "op":
                continue
            for x in known:
                if given[0] == "and":
                    b = fits(given[1], x, {})
                    new |= {put_in(then, c) for y in known if b is not None for c in [fits(given[2], y, b)] if c is not None}
                else:
                    b = fits(given, x, {})
                    new |= {put_in(then, b)} if b is not None else set()
        more = bool(new - known)
        known |= new

    def worth(e, deep=99):
        if e[0] in ("num", "digits") or not deep:
            return e if deep else None
        if e[0] == "name":
            to = [s[3] for s in known if s[1:3] == ("=", e) and s[3][0] in ("op", "num")]
            return worth(to[0], deep - 1) if to else None
        a, b = worth(e[2], deep - 1), worth(e[3], deep - 1)
        for l, m in ((a, b), (b, a) if any(s[2][1] == e[1] for s in same_) else (a, b)):
            for s in known:
                if s[1:3] == ("=", ("op", e[1], l, m)):
                    return s[3]
        return None
    if q[0] == "whether":
        q = q[1]
        if q in known or any(put_in(g, b) in known for _i, g, t in rules for b in [fits(t, q, {})] if b is not None and g[0] == "is" and t[2][0] == "op"):
            return YES
        a, b = (worth(x) for x in q[2:]) if q[1] == "=" else (None, None)
        return MAYBE if a is None or b is None else YES if a == b else NO
    if q[3][0] == "digits":
        has = {(int(s[2][2][1]), int(s[2][3][1])) for s in known if s[2][0] == "op" and s[3][0] == "digits"}
        x, y, form = q[2][2][1], q[2][3][1], q[3][1]
        got, i = by_columns(x, y, has)[0], len(form) - 1 - form.index("?")
        assert all(d == str(int(x) + int(y))[-1 - k] for k, d in enumerate(got))
        return (YES, got[i]) if i < len(got) else UNKNOWN
    v = worth(q[2])
    return UNKNOWN if v is None else (YES, v[1])


# --------------------------------------------------------------------------- as text and as trees
def text_of(s, lang: str = "math") -> str:
    return spelled([w for w, _t in row(s[1] if s[0] == "whether" else s).words]) + " ?" * (s[0] == "whether")


class ReadPuzzles:
    """Formula -> its right tree, with the points of math.json."""

    def __init__(self, lang: str = "math"):
        self.closed, self.trees = False, {}

    def __call__(self, s):
        from naomi.encoder import TokenInfo, build_tree
        from naomi.reader import make_node
        from naomi.tree import copy_tree
        from naomi.trees import R_MODIFIES, meaning_of
        from naomi.types import Node
        if s not in self.trees:
            x = row(s[1] if s[0] == "whether" else s)
            nodes = {i: make_node(rel, w, i, t, None, [], "math", strict_pos=True) for i, ((w, t), (_h, rel)) in enumerate(zip(x.words, x.links)) if t != "PUNCT"}
            infos = [TokenInfo(w, t, [], nodes[i].kind if i in nodes else "", list(nodes[i].senses) if i in nodes else [], nodes[i].lemma if i in nodes else w) for i, (w, t) in enumerate(x.words)]
            tree = build_tree(text_of(s), infos, {i: x.links[i][0] + 1 for i in nodes}, {i: x.links[i][1] for i in nodes})
            if s[0] == "whether":                       # as the encoder adds it to "did he come?"
                word, senses = meaning_of("WHETHER")
                tree.root.children.append(Node(R_MODIFIES, f"({word})", len(x.words), word, "PRON", senses=list(senses), implied=tree.root.token_index))
            if len(self.trees) > 200000:
                self.trees.clear()
            self.trees[s] = tree
        return copy_tree(self.trees[s])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0), ap.add_argument("--check", type=int, default=0), ap.add_argument("--trees", action="store_true")
    a = ap.parse_args()
    r, words, read = random.Random(1), Words(), ReadPuzzles()
    for w in WORLDS if a.show else ():
        for _ in range(a.show):
            p = make(r, words, only=w, worlds=(1, 1), size=(2, 2))
            print(f"[{p.kind}, {p.steps}] " + ".  ".join(map(text_of, p.story)))
            print("   ", text_of(p.question), "->", SHOWN[p.how], *p.what)
            if a.trees:
                from naomi.tree import compact
                print("       ", compact(read(p.question)))
    if a.check:
        for label, kw in (("usual", USUAL), ("long", LONG)):
            right, n, by, top = 0, 0, Counter(), Counter()
            for _ in range(a.check):
                p = make(r, words, **{**kw, "untold": 0.0})
                got = answers_of(p.question, p.story)
                right += got == ((p.how, p.what[0]) if p.what else p.how)
                n += 1
                by[p.kind, SHOWN[p.how] + "+word" * bool(p.what)] += 1
            for (k, how), c in by.items():
                top[k] = max(top[k], c)
            print(f"{label}: {right} of {n} answers the same by both ways; always the commonest answer: {sum(top.values()) / n:.2f};", dict(sorted(by.items())))


if __name__ == "__main__":
    main()
