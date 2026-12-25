"""One sentence read with several languages (naomi.trees.words_of, whose)."""
import numpy as np
import pytest

from naomi.reader import CT_DIR, DEFAULT_ENCODER_CKPT, Reader
from naomi.trees import OFFERED, whose, words_of

BOTH = ("en", "es")


def of(text, lang=BOTH):
    ws = words_of(text, lang)
    return dict(zip([w.token for w in ws], whose([w.token for w in ws], lang)[:, 0]))


def test_each_word_leans_to_its_own_language():
    p = of("I told her que no quiero ir")
    assert min(p[w] for w in ("i", "told", "her")) > 0.9 and max(p[w] for w in ("que", "no", "quiero", "ir")) < 0.1


def test_what_comes_before_counts():
    assert of("no me come nada")["come"] < of("they come home")["come"]
    assert of("no", {"en": 1, "es": 9})["no"] < of("no", {"en": 9, "es": 1})["no"]


def test_a_word_of_both_keeps_both_meanings():
    red = next(w for w in words_of("la red is down", BOTH) if w.token == "red")
    english, spanish = ({s for o in red.options if o.of == k for s in o.senses} for k in (0, 1))
    assert "red.n.01" in english and "network.n.01" in spanish
    assert abs(sum({o.of: o.share for o in red.options}.values()) - 1) < 1e-6


def test_taken_apart_as_each_word_s_language_writes():
    assert [w.token for w in words_of("voy al cine with my mom's friend", BOTH)] == ["voy", "a", "el", "cine", "with", "my", "mom", "'s", "friend"]


def test_nothing_that_one_language_offers_is_lost():
    for text, lang in (("The old men can sing.", "en"), ("Mi hermana vive en la casa.", "es")):
        for alone, both in zip(words_of(text, lang), words_of(text, BOTH)):
            assert alone.token == both.token and {o.tag for o in alone.options} <= {o.tag for o in both.options}


@pytest.mark.skipif(not (CT_DIR / DEFAULT_ENCODER_CKPT).exists(), reason="no encoder")
def test_read_to_the_end():
    r = Reader(lang=BOTH).read("the abuela dijo that she is cansada", known_names={"anna"})
    assert r.tree.root.token == "dijo"
    assert [p for i, h, rel, p in r.tree.open if (i, h, rel) == (1, 2, "SUBJECT")][0] > OFFERED


@pytest.mark.skipif(not (CT_DIR / DEFAULT_ENCODER_CKPT).exists(), reason="no encoder")
def test_an_unlikely_language_does_not_take_over():
    """What a word can be only in a language that it is hardly of has no more than that language's share ("a" as a number)."""
    root = Reader(lang=BOTH).read("vamos a la store").tree.root
    assert [(n.token, n.pos) for n in root.children if n.implied is None] == [("a", "ADP")]
