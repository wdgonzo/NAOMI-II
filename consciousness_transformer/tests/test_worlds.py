"""The practice worlds: in every pair the reply changes, words kept back stay back, and a word exchanged in a tree is the one of the sentence."""
import random

from worlds import N, P, Read, S, Worlds, text_of


def test_every_kind_gives_pairs_whose_replies_differ():
    for part in ("train", "new"):
        w, rng = Worlds(part), random.Random(0)
        assert all(text_of(a.reply) != text_of(b.reply) for a, b in (w.pair(rng) for _ in range(300)))


def test_words_kept_back_are_not_in_training():
    a, b = Worlds("train").w, Worlds("new").w
    assert not any(set(a[k]) & set(b[k]) for k in ("she", "he", "things", "places", "state", "people", "fem", "mal"))


def test_words_are_exchanged_in_the_tree():
    from naomi.tree import walk
    from train_thinker import read
    s = S("{A} gave {x.a} to {B}.", (("A", P("Vera", "she", "she")), ("B", P("sailor", "mal", "he")), ("x", N("drum", "thing", "old"))))
    shape, _swap = Read.shape(s)
    (t,) = Read({text_of(shape): read(text_of(shape))})(s)
    assert {n.token for n, _d, _p in walk(t.root)} >= {"vera", "gave", "old", "drum", "sailor"} and text_of(s) == "Vera gave an old drum to the sailor."
