"""A word is a soft point: what a pronoun or the form of a word says is counted from text, and kept as weights."""

import pytest

from naomi.mind import Grapher, answers_of
from naomi.reader import _sense_space, make_node
from naomi.tree import tree_from_dict, tree_to_dict
from naomi.types import Tree



def dims(lang, w):
    return _sense_space().sense_signature(f"fn.{lang}.{w}.1")


def test_pronouns_are_soft_where_their_use_is():
    assert dims("en", "he")["MALE"] > 0.9 and dims("en", "he")["SOMEONE"] > 0.9
    assert dims("en", "it")["SOMETHING"] > 0.8
    lo, su = dims("es", "lo"), dims("es", "su")
    assert 0.2 < lo["SOMEONE"] < 0.8 and 0.2 < lo["SOMETHING"] < 0.8            # him or it
    assert abs(su["MALE"] - su["FEMALE"]) < 0.15                                # his or her


@pytest.mark.parametrize("lang,word,pos,dim", [("en", "walked", "VERB", "BEFORE"), ("es", "compró", "VERB", "BEFORE"), ("es", "cantará", "VERB", "AFTER"), ("en", "kings", "NOUN", "MUCH_MANY")])
def test_the_form_of_a_word_says_more_than_its_meaning(lang, word, pos, dim):
    n = make_node("ROOT", word, 0, pos, None, [], lang)
    assert max(n.form, key=n.form.get) == dim


def test_what_a_form_leaves_open_stays_open():
    assert 0.1 < make_node("ROOT", "compra", 0, "VERB", None, [], "es").form["BEFORE"] < 0.5


def test_the_form_reaches_the_loop_and_the_file():
    g = Grapher(_sense_space(), answers_of("en"))
    a, b = (make_node("ROOT", w, 0, "VERB", None, [], "en") for w in ("walked", "walk"))
    assert a.lemma == b.lemma and g.meaning(a)[2] != g.meaning(b)[2]
    t = Tree("walked", a)
    assert tree_from_dict(tree_to_dict(t)).root.form == a.form
