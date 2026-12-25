"""How much of mathematics can a grammar table say, and does the form net go by one that it never met?

  python scripts/check_formulas.py --table DIR [--flat]        DIR: scripts/formulas.py --out. No net: how many trees does the table alone allow?
  python scripts/check_formulas.py --net DIR [--n 30] [--grammar x-english] [--brackets] [--marked]

--table: a table [head, dependent, side, relation], counted from the training part, and two things more that could be counted with it: what
each class takes together, and whether brackets stand between the two. --brackets: the form net is given the table that knows of them."""
from __future__ import annotations

import argparse
import sys
import warnings
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi import treebank as TB  # noqa: E402


def groups(toks):
    """For every word the brackets it stands in, outermost first."""
    out, open_ = [], []
    for i, w in enumerate(toks):
        if w == ")" and open_:
            open_.pop()
        if w == "," and open_:
            open_[-1] = i                               # what a comma parts is as far apart as what stands in two brackets
        out.append(tuple(open_))
        if w == "(":
            open_.append(i)
    return out


def across(d, h):
    """1: the dependent stands in brackets that the head stands outside of; 0: both in the same; 2: the head in some that the dependent is not in."""
    return 0 if d == h else 1 if d[:len(h)] == h else 2


def read(path, table=TB.load_table()):
    """[(kind, classes, brackets of each word, heads, relations)], punctuation left out; head -1 is the top."""
    out = []
    for s in TB.read_conllu(path):
        g, keep = groups([t.form for t in s.toks]), [t for t in s.toks if t.upos != "PUNCT"]
        at = {t.id: i for i, t in enumerate(keep)}
        out.append((s.sent_id.split("-")[0], [t.upos for t in keep], [g[t.id - 1] for t in keep], [at.get(t.head, -1) for t in keep],
                    ["SECOND" if t.deprel in ("COORDINATION", "PREPOSITION") and t.head < t.id else t.deprel for t in keep]))      # "+ 3" and "- 3": which, the sign says
    return out


class Table:
    """What was met in the training part."""

    def __init__(self, rows):
        self.links, self.closed, self.takes, self.top = defaultdict(set), defaultdict(set), set(), set()
        for _k, tag, g, head, rel in rows:
            n = defaultdict(tuple)
            for d, h in enumerate(head):
                if h < 0:
                    self.top.add(tag[d])
                    continue
                self.links[tag[h], tag[d], d > h].add(rel[d])
                self.closed[tag[h], tag[d], d > h, across(g[d], g[h])].add(rel[d])
                n[h, d > h] += (rel[d],)
            self.takes |= {(t, n[i, False], n[i, True]) for i, t in enumerate(tag)}
        self.begins = {(t, k, x[:i]) for t, *both in self.takes for k, x in enumerate(both) for i in range(len(x) + 1)}

    def trees(self, tag, g, many: bool, brackets: bool) -> int:
        """In how many ways the words can hang together, no link crossing another. ``many``: only what a class was met with, all together."""
        n = len(tag)

        def may(h, d):
            got = self.closed.get((tag[h], tag[d], d > h, across(g[d], g[h])), ()) if brackets else self.links.get((tag[h], tag[d], d > h), ())
            return got if many else tuple(got)[:1]

        @lru_cache(maxsize=None)
        def side(h, i, j):
            """{relations: ways} for the words i..j-1, all on one side of h."""
            out = {(): 1} if i == j else defaultdict(int)
            for k in range(i, j):                       # the last of them is k..j-1
                here = Counter()
                for d in range(k, j):
                    for r in may(h, d):
                        here[r] += whole(d, k, j)
                for r, w in here.items():
                    if w:
                        for c, v in side(h, i, k).items():
                            if not many or (tag[h], int(i > h), c + (r,)) in self.begins:
                                out[c + (r,) if many else ()] += w * v
            return dict(out)

        @lru_cache(maxsize=None)
        def whole(h, i, j):
            return sum(x * y for a, x in side(h, i, h).items() for b, y in side(h, h + 1, j).items() if not many or (tag[h], a, b) in self.takes)
        return sum(whole(h, 0, n) for h in range(n) if tag[h] in self.top)


def tables(path):
    rows, test = read(path / "train.conllu"), read(path / "test.conllu")
    t = Table(rows)
    ways = {"table": (False, False), "+ what together": (True, False), "+ brackets": (False, True), "+ both": (True, True)}
    got = defaultdict(list)
    for kind, tag, g, head, _rel in test:
        right = all(h < 0 or t.closed.get((tag[h], tag[d], d > h, across(g[d], g[h]))) for d, h in enumerate(head))
        for k in (kind, "all"):
            got[k].append([t.trees(tag, g, *w) for w in ways.values()] + [right])
    print("trees allowed, median (share of the formulas with exactly one)   " + "   ".join(ways))
    for k, v in got.items():
        v = np.array(v, dtype=float)
        print(f"  {k:15s} n={len(v):4d}  " + "  ".join(f"{int(np.median(v[:, i])):6d} ({(v[:, i] == 1).mean():.2f})" for i in range(4)) + f"   right one allowed {v[:, 4].mean():.3f}")


def net(path, n, grammar, brackets, marked):
    from naomi import trees as T
    from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space
    from train_trees import one
    enc = T.TreeEncoder.load(ROOT / DEFAULT_ENCODER_CKPT, _sense_space()).form
    g, now = T.grammar_table(grammar), []
    if brackets:                                        # the same table, once for each of the three ways two words can stand to brackets
        three = np.zeros((3, *g.shape), dtype=np.float32)
        table = TB.load_table()
        count, of = Counter(), Counter()
        for s in TB.read_conllu(path / "train.conllu"):
            c, b = TB.convert(s, table), groups([t.form for t in s.toks])
            for d, h in c.heads.items():
                if h:
                    count[across(b[d - 1], b[h - 1]), s.toks[h - 1].upos, s.toks[d - 1].upos, int(d > h), c.labels[d]] += 1
                    of[s.toks[d - 1].upos] += 1
        for (x, h, d, side, r), k in count.items():
            three[x, T.TAG_ID[h], T.TAG_ID[d], side, T.RELATIONS.index(r)] = 1.0 if k >= 0.01 * of[d] else 0.5
        plain = T.Batch.allowed

        def allowed(self, pick):
            t = np.stack([x.tag[p] for x, p in zip(self.items, pick)])
            side = (np.arange(self.T)[:, None] > np.arange(self.T)[None, :]).astype(np.int64)
            where = np.array([[across(a, b) for b in now[0]] for a in now[0]])
            import torch
            return torch.from_numpy(three[where[None], t[:, None, :], t[:, :, None], side[None]])
        T.Batch.allowed = allowed
        assert plain is not allowed
    ss = [s for s in TB.read_conllu(path / "test.conllu")]
    seen, got, left, taken = Counter(), defaultdict(list), [], Counter()
    for s in ss:
        kind = s.sent_id.split("-")[0]
        if seen[kind] >= n:
            continue
        r = one(("math", s))
        if r is None:
            got[kind].append((0, 0, 0, 0))
            continue
        seen[kind] += 1
        _l, words, links, tags, *_ = r
        for i, t in tags.items():
            if marked:
                words[i].options = [o for o in words[i].options if T.TAG_ID[o.tag] == t] or words[i].options
        now[:] = [groups([w.token for w in words])]
        _t, share = enc.shares(words, g)
        first = {i: divmod(int(share[i].argmax()), len(T.RELATIONS)) for i in links}
        heads = [int(share[i].sum(-1).argmax()) == links[i][0] for i in links]
        best = {i: T.TAGS[int(_t[i].argmax())] for i in links}
        taken.update((T.TAGS[tags[i]], best[i]) for i in links if i in tags)
        got[kind].append((np.mean(heads), all(heads), all(first[i] == links[i] for i in links),
                          all(share[i][links[i]] >= T.OFFERED for i in links) and all(t in {T.TAG_ID[o.tag] for o in words[i].options} for i, t in tags.items() if words[i].is_node)))
        if kind == "same_level":
            a = [i for i, w in enumerate(words) if words[i].is_node and w.token in "+-*/"]
            if len(a) == 2:
                left.append((share[a[0], a[1] + 1].sum(), share[a[1], a[0] + 1].sum()))
    print(f"form net, table {grammar}{' with brackets' if brackets else ''}{', parts of speech given' if marked else ''}: heads right | all heads of a formula | all, with relations | nothing missing from {T.OFFERED}")
    for k, v in [*got.items(), ("all", [x for v in got.values() for x in v])]:
        print(f"  {k:15s} n={len(v):4d}  " + "   ".join(f"{x:.3f}" for x in np.array(v, dtype=float).mean(0)))
    print("  parts of speech, marked -> taken:", ", ".join(f"{a} -> {b} {k}" for (a, b), k in taken.most_common(14)))
    if left:
        print("  a - b - c: (a - b) - c has, on average, {:.2f} of the first sign's weight, a - (b - c) {:.2f} of the second's".format(*np.mean(left, 0)), flush=True)


SAID = (("3 + 4 = 7", "Three plus four is seven.", "Tres más cuatro son siete."), ("7 - 3 = 4", "Seven minus three is four.", "Siete menos tres son cuatro."),
        ("5 + 1 = 6", "5 plus 1 is 6.", "5 más 1 son 6."), ("9 - 2 = 7", "Nine minus two equals seven.", "Nueve menos dos es siete."),
        ("3 * 4 = 12", "Three times four is twelve.", "Tres por cuatro son doce."), ("12 / 3 = 4", "Twelve over three is four.", "Doce entre tres son cuatro."))


def meet():
    """Is the tree of the formula the tree of the sentence that says it, word for word? What is offered first, and what is offered at all."""
    from naomi import trees as T
    from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space
    from check_same import common, parts
    from formulas import row
    from naomi.encoder import TokenInfo, build_tree
    u = _sense_space()
    enc = T.TreeEncoder.load(ROOT / DEFAULT_ENCODER_CKPT, u)

    def shape(n):
        return n.rel, tuple(sorted(shape(c) for c in n.children))
    for f, *said in SAID:
        a, s, b, _is, c = f.split()
        want = row(("is", "=", ("op", s, ("num", a), ("num", b)), ("num", c)))
        right = shape(build_tree(f, [TokenInfo(w, t, [], "", [], w) for w, t in want.words], {i: h + 1 for i, (h, _r) in enumerate(want.links)}, {i: r for i, (_h, r) in enumerate(want.links)}).root)
        for lang, text in (("math", f), ("en", said[0]), ("es", said[1])):
            words = T.words_of(text, lang)
            _t, share = enc.shares(words, lang)
            links = {i: float(share[i, h + 1, T.RELATIONS.index("ROOT" if h < 0 else r)]) for i, (h, r) in enumerate(want.links)}
            got = shape(enc.readings(text, lang)[0].tree.root)
            names = [w.options[0].lemma for w in words if w.options[0].tag == "NUM"]
            print(f"{text:32s} first tree {'the same' if got == right else 'another, %.2f of it the same' % (2 * common(got, right) / (parts(got) + parts(right)))};  the right one "
                  f"{'offered' if min(links.values()) >= T.OFFERED else 'NOT offered'}, its rarest link {min(links.values()):.5f};  numbers {' '.join(names)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table"), ap.add_argument("--net"), ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--grammar", default="math"), ap.add_argument("--brackets", action="store_true")
    ap.add_argument("--marked", action="store_true", help="every word is given the part of speech that is right")
    ap.add_argument("--meet", action="store_true", help="\"3 + 4 = 7\", \"three plus four is seven\", \"tres más cuatro son siete\": one tree?")
    a = ap.parse_args()
    if a.meet:
        meet()
    if a.table:
        tables(Path(a.table))
    if a.net:
        net(Path(a.net), a.n, a.grammar, a.brackets, a.marked)


if __name__ == "__main__":
    main()
