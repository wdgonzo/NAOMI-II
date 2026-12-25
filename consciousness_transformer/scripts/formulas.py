"""Formulas with their right trees, as a treebank: mathematics as one more language. Signs, letters and their parts of speech are those of
``quantum_parser/lexicons/math.json``; what binds what, and where brackets are needed, is known here because the formula is made here. The
reader never sees this file: it gets a counted grammar table and, if it is trained on them, the trees.

  python scripts/formulas.py --out DIR [--n 4000]        -> DIR/{train,dev,test}.conllu; then, as for any language:
  python scripts/count_grammars.py math=DIR/train.conllu --out data/treebank/counted_grammars_math.json.gz
  python scripts/check_complete.py math:DIR/test.conllu
  python scripts/train_trees.py --plain --init FORM.pt --train math:DIR/train.conllu ... --dev math:DIR/dev.conllu ...

The tree of a formula is the tree of the sentence that says it: "3 + 4 = 7" is that of "three plus four is seven". A sign heads what it
joins; where the two sides cannot change places the second is its PREPOSITION ("minus three"), so that no order of words is needed."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = json.loads((ROOT.parent / "quantum_parser" / "lexicons" / "math.json").read_text(encoding="utf-8"))["entries"]
LEVEL = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}        # what binds tighter; a number of one's own ("2x") lies between * and ^
JOINS = "+*"                                            # the two sides may change places
SAYS = ("=", "=", "=", "<", ">", "≤", "≥", "≠")
OBJECTS = ("OBJECT", "INDIRECT_OBJECT", "COMPLEMENT")   # what a function is taken of: the first, the second, the third
KINDS = ("one sign", "tighter first", "brackets", "same level", "power", "function", "number before", "minus before", "if", "mixed")


@dataclass
class Row:
    """A formula in words: (word, part of speech), head (-1: top) and relation of each."""
    words: List[Tuple[str, str]] = field(default_factory=list)
    links: List[Tuple[int, str]] = field(default_factory=list)

    def add(self, word: str, tag: str = "") -> int:
        self.words.append((word, tag or ENTRIES.get(word, {}).get("tag", "PUNCT")))
        self.links.append((-2, "punct"))
        return len(self.words) - 1

    def hang(self, i: int, head: int, rel: str) -> None:
        self.links[i] = head, rel


def level(e) -> float:
    return {"op": lambda: LEVEL[e[1]], "neg": lambda: 1, "times": lambda: 2.5}.get(e[0], lambda: 9)()


def put(e, out: Row) -> int:
    """Writes an expression, with the brackets it needs, and returns its topmost word."""
    if e[0] == "num":
        return out.add(e[1], "NUM")
    if e[0] == "var":
        return out.add(e[1])
    if e[0] == "name":                                  # somebody in particular, where a letter alone is anything
        return out.add(e[1], "PROPN")
    if e[0] == "digits":                                # 47 told digit by digit: each hangs on the one worth less
        at = [out.add(w, "" if w in ENTRIES else "NUM") for w in e[1]]
        for i, j in zip(at, at[1:]):
            out.hang(i, j, "DESCRIPTION")
        return at[-1]
    if e[0] == "in":                                    # brackets that nobody needs
        return within(e[1], out, True)
    if e[0] == "neg":
        s = out.add("-")
        out.hang(within(e[1], out, level(e[1]) <= 1), s, "PREPOSITION")
        return s
    if e[0] == "times":                                 # 2x: as in "two dogs"
        n = out.add(e[1], "NUM")
        x = within(e[2], out, level(e[2]) < 3)
        out.hang(n, x, "DESCRIPTION")
        return x
    if e[0] == "call":
        f = out.add(e[1], "PROPN")
        out.add("(")
        for k, a in enumerate(e[2]):
            if k:
                out.add(",")
            out.hang(put(a, out), f, OBJECTS[k])
        out.add(")")
        return f
    _op, sign, a, b = e
    mine, power = level(e), sign == "^"
    x = within(a, out, level(a) < mine or power and level(a) == mine)
    s = out.add(sign)
    y = within(b, out, level(b) < mine or not power and level(b) == mine or b[0] == "neg" or sign == "/" and b[0] == "times")
    out.hang(x, s, "COORDINATION")
    out.hang(y, s, "COORDINATION" if sign in JOINS else "PREPOSITION")
    return s


def within(e, out: Row, brackets: bool) -> int:
    if not brackets:
        return put(e, out)
    out.add("(")
    top = put(e, out)
    out.add(")")
    return top


def said(e, out: Row) -> int:
    """a = b, or: if a = b then c = d."""
    if e[0] == "if":
        i = out.add("if")
        a = said(e[1], out)
        t = out.add("then")
        b = said(e[2], out)
        out.hang(a, i, "MODIFICATION"), out.hang(i, b, "SUBORDINATION"), out.hang(t, b, "SPECIFICATION")
        return b
    if e[0] == "and":
        a = said(e[1], out)
        s = out.add("and")
        b = said(e[2], out)
        out.hang(a, s, "COORDINATION"), out.hang(b, s, "COORDINATION")
        return s
    if e[0] != "is":
        return put(e, out)
    a = put(e[2], out)
    s = out.add(e[1])
    b = put(e[3], out)
    out.hang(a, s, "SUBJECT"), out.hang(b, s, "COMPLEMENT")
    return s


def row(e) -> Row:
    out = Row()
    out.hang(said(e, out), -1, "root")
    return out


# --------------------------------------------------------------------------- drawing them
def atom(r: random.Random):
    if r.random() < 0.5:
        return "var", r.choice("abcdefghijklmnopqrstuvwxyz")
    return "num", r.choice([str(r.randint(0, 9)), str(r.randint(0, 9)), str(r.randint(10, 999)), f"{r.randint(0, 99)}.{r.randint(0, 99)}"])


def expression(r: random.Random, n: int):
    """An expression of about ``n`` signs."""
    if n <= 0:
        return atom(r)
    x = r.random()
    if x < 0.08:
        return "neg", expression(r, n - 1)
    if x < 0.2:
        return "times", str(r.randint(2, 12)), r.choice([atom_var(r), ("op", "^", atom_var(r), ("num", str(r.randint(2, 5))))])
    if x < 0.32:
        return "call", r.choice("fghpq"), [expression(r, r.randint(0, n - 1)) for _ in range(r.choice([1, 1, 2, 2, 3]))]
    k = r.randint(0, n - 1)
    sign = r.choice("++--**//^")
    e = "op", sign, expression(r, k), expression(r, min(1, n - 1 - k) if sign == "^" else n - 1 - k)
    return ("in", e) if r.random() < 0.05 else e


def atom_var(r):
    return "var", r.choice("abcxyz")


def draw(r: random.Random, kind: str):
    a, b, c, d = (atom(r) for _ in range(4))
    op = (lambda s, x, y: ("op", s, x, y))
    if kind == "one sign":
        e = op(r.choice("+-*/"), a, b)
    elif kind == "tighter first":
        s, t = r.choice("+-"), r.choice("*/^")
        e = op(s, a, op(t, b, c)) if r.random() < 0.5 else op(s, op(t, a, b), c)
    elif kind == "brackets":
        s, t = r.choice("+-"), r.choice("*/")
        e = op(t, a, op(s, b, c)) if r.random() < 0.5 else op(t, op(s, a, b), c)
    elif kind == "same level":
        s = r.choice(["+-", "*/"])
        e = op(r.choice(s), op(r.choice(s), a, b), c)
    elif kind == "power":
        e = op(r.choice("+-*/"), op("^", a, op("^", b, d) if r.random() < 0.3 else b), c)
    elif kind == "function":
        e = "call", r.choice("fghpq"), [expression(r, r.randint(0, 1)) for _ in range(r.choice([1, 2, 2, 3]))]
    elif kind == "number before":
        e = op(r.choice("+-"), op("^", atom_var(r), ("num", "2")), ("times", str(r.randint(2, 12)), atom_var(r)))
    elif kind == "minus before":
        e = op(r.choice("+-*/"), ("neg", a), b)
    elif kind == "if":
        return "if", draw(r, "one sign"), ("is", r.choice(SAYS), expression(r, 1), b)
    else:
        e = expression(r, r.randint(2, 6))
        if r.random() < 0.1:
            return e
        return "is", r.choice(SAYS), *((e, d) if r.random() < 0.6 else (d, e) if r.random() < 0.5 else (e, expression(r, 2)))
    return "is", r.choice(SAYS), e, d


def text_of(words: List[str], airy: bool = True) -> str:
    """As people write it: "x^2 + 2x = 0", or with nothing between."""
    out = ""
    for k, w in enumerate(words):
        before = words[k - 1] if k else ""
        letters = before[-1:].isalnum() and w[:1].isalnum()
        glued = letters and before[-1:].isdigit() and w[:1].isalpha() and len(w) == 1
        sign = any(x in ENTRIES and ENTRIES[x].get("tag") in ("VERB", "CCONJ", "ADP") for x in (before, w))
        front = before == "-" and (k < 2 or words[k - 2] == "(" or ENTRIES.get(words[k - 2], {}).get("tag") == "VERB")
        out += " " * bool(k and (letters and not glued or airy and sign and not front and before != "(" and w != ")" or before in (",", "then", "if") or w in ("then", "if", "and") or before in "?_" and w in "?_")) + w
    return out


def conllu(e, name: str, airy: bool = True, flat: bool = False) -> str:
    """``flat``: every sign is a SYM, as treebanks mark them."""
    x = row(e)
    top = next(i for i, (h, _r) in enumerate(x.links) if h == -1)
    lines = [f"# sent_id = {name}", "# text = " + text_of([w for w, _t in x.words], airy)]
    for i, ((w, t), (h, rel)) in enumerate(zip(x.words, x.links)):
        t = "SYM" if flat and not w.isalnum() and t not in ("PUNCT", "NUM", "PRON") else t
        lines.append("\t".join([str(i + 1), w, w, t, "_", "_", str((top if h == -2 else h) + 1), rel, "_", "_"]))
    return "\n".join(lines) + "\n\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True), ap.add_argument("--n", type=int, default=4000), ap.add_argument("--flat", action="store_true")
    a = ap.parse_args()
    out, met = Path(a.out), set()
    out.mkdir(parents=True, exist_ok=True)
    for part, n, seed in (("test", 1000, 1), ("dev", 400, 2), ("train", a.n, 3)):         # the tests first, so that nothing of them is in the training part
        r, k = random.Random(seed), 0
        with open(out / f"{part}.conllu", "w", encoding="utf-8") as f:
            while k < n:
                kind = KINDS[k % len(KINDS)]
                e = draw(r, kind)
                key = " ".join(w for w, _t in row(e).words)
                if key in met or not 2 <= len(key.split()) <= 40:
                    continue
                met.add(key)
                f.write(conllu(e, f"{kind.replace(' ', '_')}-{k}", r.random() < 0.7, a.flat))
                k += 1
        print(part, k)


if __name__ == "__main__":
    main()
