"""Words are memory: one place for all spellings, given ones and learned ones."""
import inspect

import numpy as np
import pytest

from naomi import words as W
from naomi.memory import Memory, entry_of, usual
from naomi.mind import Grapher, answers_of
from naomi.reader import Reader, _sense_space
from naomi.tree import walk
from naomi.words import GIVEN, NEW, class_of


@pytest.fixture(scope="module")
def rd():
    return Reader()


def node(tree, token):
    return next(n for n, _d, _p in walk(tree.root) if n.token == token)


def classes(n):
    return {class_of(s) for ss in (n.senses, *(x[2] for x in n.also)) for s in ss}


def test_the_encoder_has_no_other_source_of_words():
    from naomi import reader, trees
    for m in (W, trees, reader):
        src = inspect.getsource(m)
        assert "nltk" not in src and "pos_tagger" not in src, m


def test_given_words():
    assert GIVEN.meanings("dogs", "NOUN", "en")[0] == "dog" and "dog.n.01" in GIVEN.meanings("perros", "NOUN", "es")[1]
    assert GIVEN.lemmas("went", "VERB", "en") == ("go",) and set(GIVEN.lemmas("fue", "VERB", "es")) == {"ir", "ser"}


@pytest.mark.parametrize("text,word", [("The glorp ate the leaves.", "glorp"), ("They glorp every day.", "glorp"), ("Zorblax sat down.", "zorblax")])
def test_a_word_nobody_knows_is_handed_on_as_everything_it_may_be(rd, text, word):
    rd.words = GIVEN
    n = node(rd.read(text).tree, word)
    assert {"NOUN", "VERB", "ADJ", "ADV", "INTJ", "X"} <= classes(n)
    assert n.kind == "name" or any(not ss for _p, _l, ss, _f in n.also)                # and as a name
    rows, share, _ = Grapher(_sense_space(), answers_of("en")).meaning(n)
    assert len(rows) >= 7 and abs(sum(share) - 1) < 1e-6


def test_a_word_is_learned_by_reading_kept_and_forgotten(rd, tmp_path):
    m = Memory()
    rd.words = m.words
    for text in ("A glorp is a small green animal.", "The glorp ate the leaves.", "The glorp slept in its nest."):
        t = rd.read(text).tree
        m.add(t, source=text)
        point, much = m.told(t, node(t, "glorp"))
        m.learn("glorp", "NOUN", "en", point, sure=much, source=text)
    ((tag, lemma, sense),) = m.words.new("glorps", "en")                         # a form that nobody told of
    u = _sense_space()
    at, animal, idea = (u.sense_dense(s) for s in (sense, "animal.n.01", "idea.n.01"))
    assert (tag, lemma) == ("NOUN", "glorp") and at @ animal > 5 * abs(at @ idea)
    assert all(sense in node(s.tree, "glorp").senses or any(sense in x[2] for x in node(s.tree, "glorp").also) for s in m.all if not s.word)     # what was read before too
    assert {"VERB", "ADJ", "X"} <= classes(node(rd.read("The glorp ran.").tree, "glorp"))          # learning closes nothing
    m.save(tmp_path / "m.gz")
    again = Memory.load(tmp_path / "m.gz")
    assert again.words.new("glorp", "en") == m.words.new("glorp", "en") and len(again) == len(m)
    m.clear("long_term")
    assert not m.words.new("glorp", "en") and sense not in str([s.tree for s in m.all])
    assert not GIVEN.new("glorp", "en")


def test_new_meanings_forms_and_other_languages_words():
    m = Memory()
    before = m.words.meanings("lamp", "NOUN", "en")[1]
    m.learn("lamp", "NOUN", "en", {"SAY": 1.0}, sure=3)
    lemma, now = m.words.meanings("lamp", "NOUN", "en")
    assert now[:-1] == before and now[-1].startswith(NEW) and usual(lemma, tuple(now))[-1] > 0
    m.learn("glorpen", "NOUN", "en", base="dog")
    m.learn("perrito", "NOUN", "en", means=["dog.n.01"])
    assert m.words.meanings("glorpen", "NOUN", "en") == ("dog", m.words.meanings("dog", "NOUN", "en")[1])
    assert m.words.meanings("perritos", "NOUN", "en") == ("perrito", ["dog.n.01"])


def test_a_thought_can_be_an_entry_for_the_word_it_points_at(rd):
    m = Memory()
    rd.words = m.words
    t = rd.read("They glorp every day.").tree
    q = rd.read("The dog slept.").tree
    grapher = Grapher(_sense_space(), answers_of("en"))
    g = grapher([t], q)
    at = np.zeros((5, len(g.words)))
    at[0, next(i for i, n in enumerate(g.nodes) if n is node(t, "glorp"))] = 1       # what it is about
    at[1, next(i for i, n in enumerate(g.nodes) if n is node(q, "slept"))] = 1       # what it is like
    chosen = np.array([class_of(grapher.points.sense[r]) == "VERB" for r in g.meanings]) + 0.01 * g.share       # as what: the mind's choice
    n, tag, point = entry_of(g, grapher.points, at, {}, share=chosen)
    assert (n.token, tag) == ("glorp", "VERB")
    m.learn(n.token, tag, "en", point)
    ((_t, _l, sense),) = m.words.new("glorped", "en")
    u = _sense_space()
    assert u.sense_dense(sense) @ u.sense_dense("sleep.v.01") > 0
