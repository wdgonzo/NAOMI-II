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


def test_the_other_way_to_take_it():
    from naomi.tree import copy_tree, tree_from_dict, tree_to_dict, walk
    from train_thinker import another_word, read_both
    (t, o), = read_both("Every nurse is kind.")
    assert o is not None and o.second and not t.second and t.other is o and another_word(t, o)
    assert {n.pos for x in (t, o) for n, _d, _p in walk(x.root) if n.token == "kind"} == {"NOUN", "ADJ"}
    for c in (copy_tree(t), tree_from_dict(tree_to_dict(t))):
        assert c.other.second and tree_to_dict(c) == tree_to_dict(t)
    (_t, o), = read_both("May is my sister.")
    assert any(n.token == "may" and n.pos == "PROPN" for n, _d, _p in walk(o.root))


def test_both_ways_are_there_and_one_is_right():
    from naomi.thinker import SECOND
    from replies import both_of, numbered, trees_of
    from worlds import P, S
    w = Worlds(only=("sensed",))
    r = random.Random(2)
    sets = {"new words": [w.pair(r) for _ in range(12)]}
    both = both_of(sets, helpers=1)
    _make, out, _left = numbered(sets, trees_of(sets, helpers=1, have=both), both=both)
    got = [g for _p, x in out["new words"] for g in x]
    assert got and any(SECOND in g["source"] for g in got)
    for g in got:                                               # of the two ways to take one sentence never both
        need = {t: (s, n) for t, s, n in zip(g["turn"], g["source"], g["need"])}
        for t, (s, n) in need.items():
            if s == SECOND and n == 1 and t - 1 in need and need[t - 1][0] != SECOND:
                assert need[t - 1][1] == -1 or need.get(t + 1, (1,))[0] == 1
