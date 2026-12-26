"""Practice conversations: the replies follow from what was told, and the decoder can say them."""
import json
import random
from pathlib import Path

from talks import Maker, happens, words


def test_a_pair_differs_in_one_sentence_and_in_the_reply():
    m, rng = Maker("new"), random.Random(0)
    for _ in range(200):
        a, b = m.pair(rng)
        assert a.reply != b.reply and len(a.said) == len(b.said)


def test_what_happens_last_counts():
    at, has, _lost, by = happens([("go", "x", None, None, "cave"), ("find", "x", None, "ring", None), ("go", "x", None, None, "tent"), ("give", "x", "y", "ring", None)])
    assert at["x"] == "tent" and has["ring"] == "y" and by["at", "x"] == 2 and by["has", "ring"] == 3


def test_words_kept_back_are_not_in_training():
    a, b = words("train"), words("new")
    assert not any(set(a[k]) & set(b[k]) for k in ("she", "he", "things", "places"))
