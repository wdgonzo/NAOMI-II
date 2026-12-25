"""Mathematics as one more language: its files, its right trees, and its puzzles."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from nsm_ct.corpus_text import _tokenize_words


@pytest.mark.parametrize("text, words", [
    ("x^2 + 2x = 0", "x ^ 2 + 2 x = 0"), ("f(a, b)<=3/4", "f ( a , b ) <= 3 / 4"), ("1,000,000-3.5>y", "1,000,000 - 3.5 > y"),
])
def test_the_language_file_says_what_a_word_is(text, words):
    assert _tokenize_words(text, lang="math") == words.split()


def test_a_number_is_one_word_in_every_language():
    assert _tokenize_words("It costs 3.5 dollars, or 1,000,000.") == "it costs 3.5 dollars , or 1,000,000 .".split()


def test_what_brackets_are_needed():
    from formulas import row, text_of
    n = (lambda v: ("num", v))
    say = (lambda e: text_of([w for w, _t in row(e).words]))
    assert say(("op", "*", n("3"), ("op", "+", n("4"), n("5")))) == "3 * (4 + 5)"
    assert say(("op", "-", n("3"), ("op", "-", n("4"), n("5")))) == "3 - (4 - 5)" and say(("op", "-", ("op", "-", n("3"), n("4")), n("5"))) == "3 - 4 - 5"


def test_seven_is_one_name():
    from naomi.reader import make_node
    assert {make_node("ROOT", w, 0, "NUM", lang=lang).lemma for w, lang in (("seven", "en"), ("siete", "es"), ("7", "math"))} == {"7"}


def test_the_grammar_is_a_counted_table():
    from naomi.trees import counted_name, grammar_table
    assert counted_name("math") == "x-math" and (grammar_table("math") == grammar_table("x-math")).all() and grammar_table("math").any()


def test_puzzles_are_answered_the_same_by_another_way():
    import sums as S
    r, words = random.Random(5), S.Words()
    for _ in range(150):
        p = S.make(r, words, **{**S.USUAL, "untold": 0.0})
        assert S.answers_of(p.question, p.story) == ((p.how, p.what[0]) if p.what else p.how), (p.kind, [S.text_of(s) for s in p.story], S.text_of(p.question))


def test_a_mind_can_be_given_them():
    import torch
    import train_mind as T
    from naomi.mind import Batch, Mind, function_axes
    from naomi.reader import _sense_space
    before = T.P.__name__
    T.use("sums")
    try:
        u = _sense_space()
        mk = T.Maker(u)
        gs = [g for _p, g in mk.many(8, 1, **T.USUAL)]
        m = Mind(len(u.axes), function_axes(u), width=32, heads=4, once=True)
        o = m(Batch(gs, mk.graph.points), 3, 4)
        assert torch.isfinite(o.how).all() and all(g.how >= 0 for g in gs)
    finally:
        T.use(before)
