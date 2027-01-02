"""More in one sentence, the other way to take a sentence, sayings, and what is newer"""
import random

import pytest

from worlds import Worlds, data, text_of


def pairs(kind, n=150, **how):
    w, r = Worlds(only=(kind,), **how), random.Random(4)
    return [w.pair(r) for _ in range(n)]


@pytest.mark.parametrize("kind", ["long", "sensed", "swapped", "newest"])
def test_what_is_right_hangs_on_what_was_told(kind):
    for a, b in pairs(kind):
        assert text_of(a.reply) != text_of(b.reply)
        assert " ".join(map(text_of, (*a.said, a.asked))) != " ".join(map(text_of, (*b.said, b.asked)))
        for t in (a, b):
            assert not any(c in text_of(s) for s in (*t.said, t.asked, t.reply) for c in "{}#")


def test_sentences_are_long():
    n = [len(text_of(s).split()) for p in pairs("long") for t in p for s, k in zip(t.said, t.needs) if k == 1]
    assert sum(x >= 10 for x in n) > 0.4 * len(n) and max(n) >= 20


def test_the_newest_is_the_one_it_rests_on():
    for p in pairs("newest"):
        for t in p:
            if t.asked.key in ("myfav", "fav") and len([k for k in t.needs if k == 1]) == 1:
                told = [s for s, k in zip(t.said, t.needs) if k == 1][0]
                assert dict(told.fill)["j"] == dict(t.reply.fill)["j"]


def test_no_word_or_way_of_the_exams_is_practised():
    deep, new, old = data()["deep"], Worlds("new").w, Worlds("train").w
    held = {str(x).lower() for k in new if new[k] != old[k] and isinstance(new[k], list) for x in new[k]}
    for xs in (*deep["names"].values(), deep["also"], deep["tools"], deep["stuff"]):
        assert len(xs) == len(set(xs)) and not {x.lower() for i, x in enumerate(xs) if i % 4 != 3} & held
    w, v = Worlds(), Worlds(phrasing="new")
    w.start(random.Random(1)), v.start(random.Random(1))
    for k, xs in deep["joined"].items():
        for _ in range(20):
            w.chosen, v.chosen = {}, {}
            assert w.way(xs, k) not in xs[3::4] and v.way(xs, k) in (xs[3::4] or xs)


def test_a_word_is_taken_every_other_way():
    from naomi.tree import walk
    from train_thinker import otherwise, read
    (t,) = read("May has a ball.")
    assert not any(n.pos == "PROPN" for n, _d, _p in walk(t.root))
    ways = otherwise(("May has a ball.", 0))
    assert all(w.second for w in ways) and not t.second
    assert any(n.token == "may" and n.pos == "PROPN" and n.rel == "SUBJECT" for w in ways for n, _d, _p in walk(w.root))
    (t,) = read("The old man the boats.")
    assert t.root.pos == "NOUN"                                 # and with one word all the rest hangs otherwise
    assert any(w.root.token == "man" and w.root.pos == "VERB" and {c.rel for c in w.root.children} == {"SUBJECT", "OBJECT"} for w in otherwise(("The old man the boats.", 2)))
    assert otherwise(("May has a ball.", 99)) == []


def test_where_a_word_was_taken_wrongly_the_right_way_is_among_the_others():
    from naomi.thinker import SECOND
    from replies import numbered, trees_of, ways_of
    w, r = Worlds(only=("sensed",)), random.Random(2)
    sets = {"new words": [w.pair(r) for _ in range(40)]}
    trees = trees_of(sets, helpers=1)
    _make, out, _left = numbered(sets, trees, stars=ways_of(sets, trees, helpers=1))
    got = [g for _p, x in out["new words"] for g in x]
    assert any(1 in g["slip"] for g in got)
    for g in got:
        right = {t for t, s, n in zip(g["turn"], g["source"], g["need"]) if s == SECOND and n == 1}
        assert len(right) == g["slip"].count(1)                 # one right way for each word that was taken wrongly
        assert (SECOND in g["source"]) == (1 in g["slip"] or 2 in g["slip"]) or 2 in g["slip"]


def test_it_learns_what_to_doubt():
    import torch

    from naomi.doubt import Doubt
    from naomi.walk import nothing
    torch.manual_seed(0)
    net, o = Doubt(16, 4, look=8, size=32), nothing(4, torch.zeros(1))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    o.at = torch.randn(60, 2, 4)
    o.of = torch.arange(12).repeat_interleave(5)

    def some():
        x, mind = torch.randn(60, 8), torch.randn(12, 16)
        right = torch.zeros(60, dtype=torch.bool)
        right[torch.arange(0, 60, 10) + torch.randint(5, (6,))] = True          # in every other talk one is odd
        x[:, 0] = right * 3.0
        return x, mind, right
    may = torch.ones(60, dtype=torch.bool)
    for _ in range(300):
        x, mind, right = some()
        opt.zero_grad(), net.loss(*net(o, x, mind, may), o.of, right).mean().backward(), opt.step()
    x, mind, right = some()
    at = net.points(*net(o, x, mind, may), o.of)
    assert (at[1::2] == -1).all() and right[at[::2]].all()
    assert (net.points(*net(o, x, mind, ~right), o.of)[::2] != torch.nonzero(right)[:, 0]).all()          # never what it may not
