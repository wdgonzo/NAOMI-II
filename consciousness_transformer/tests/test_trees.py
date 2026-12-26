"""The tree encoder: every word a node, several readings with probabilities, one network for every language."""
import inspect

import numpy as np
import pytest
import torch

from naomi import trees as T
from naomi.reader import CT_DIR, DEFAULT_ENCODER_CKPT, Reader, _sense_space
from naomi.tree import token_nodes
from naomi.types import REL_ROOT, REL_UNATTACHED

pytestmark = pytest.mark.skipif(not (CT_DIR / DEFAULT_ENCODER_CKPT).exists(), reason="no trained encoder")


@pytest.fixture(scope="module")
def enc():
    return T.TreeEncoder.load(CT_DIR / DEFAULT_ENCODER_CKPT, _sense_space())


@pytest.mark.parametrize("lang, text", [
    ("en", "'What do you want?' said the old man, and he laughed."),
    ("en", "The day came that had been fixed for the marriage."),
    ("es", "La mujer que vive en la casa roja compró un perro."),
])
def test_every_word_is_in_every_tree(enc, lang, text):
    words, got = T.words_of(text, lang), enc.readings(text, lang)
    assert got and sum(r.prob for r in got) == pytest.approx(1.0)
    assert [r.prob for r in got] == sorted((r.prob for r in got), reverse=True)
    for r in got:
        nodes = [n for n in token_nodes(r.tree) if n.implied is None]
        helpers = [h for n in nodes for h in n.helpers]         # "had" of "had been": it is in what the verb's form says
        at = {n.token_index for n in nodes}
        assert len(at) == len(nodes) and sorted(helpers) == sorted(w.token for i, w in enumerate(words) if w.is_node and i not in at)
        assert all(n.rel != REL_UNATTACHED for n in nodes) and sum(n.rel == REL_ROOT for n in nodes) == 1
        assert all(n.sense is None for n in nodes)          # meanings stay open


@pytest.mark.parametrize("lang, text, verb, dims", [
    ("en", "The man laughed, and said a word.", "said", {"KNOWN"}),
    ("en", "Open the door.", "open", {"YOU"}),
    ("es", "Quiero una manzana.", "quiero", {"I"}),
    ("es", "Comieron una manzana.", "comieron", {"PEOPLE", "KNOWN"}),
])
def test_an_implied_subject_is_the_variable_a_pronoun_is(enc, lang, text, verb, dims):
    u, tree = _sense_space(), enc.readings(text, lang)[0].tree
    at = next(n for n in token_nodes(tree) if n.token == verb)
    (who,) = [c for c in at.children if c.rel == "SUBJECT"]
    assert who.implied == at.token_index and who.token_index >= len(T.words_of(text, lang)) and 0.5 <= who.sure <= 1
    assert all(u.sense_signature(who.senses[0]).get(d) for d in dims) and who.kind == "word"        # a kind of somebody, never a name: who it is, is not said here


@pytest.mark.parametrize("lang, text, dim", [
    ("en", "Open the door!", "WANT"), ("en", "What a wonderful thing!", "FEEL"),
])
def test_what_the_form_adds_is_a_meaning_not_a_label(enc, lang, text, dim):
    u, root = _sense_space(), enc.readings(text, lang)[0].tree.root
    assert root.implied is not None and u.sense_signature(root.senses[0]).get(dim)
    who, what = root.children
    assert u.sense_signature(who.senses[0]).get("I") and what.rel == "OBJECT" and what.implied is None


def test_an_open_question_carries_the_point_of_whether(enc):
    root = enc.readings("Did the man open the door?")[0].tree.root
    (w,) = [c for c in root.children if c.implied is not None]
    assert set(_sense_space().sense_signature(w.senses[0])) == {"IF", "MAYBE", "UNKNOWN"}


def test_a_statement_gets_nothing_added(enc):
    for text in ("The man opened the door.", "She laughed."):
        assert all(n.implied is None for n in token_nodes(enc.readings(text)[0].tree))


def test_a_passive_says_who_did_it(enc):
    root = enc.readings("The bread was eaten by a dog.")[0].tree.root
    assert {c.rel: c.token for c in root.children if c.rel in ("SUBJECT", "OBJECT")} == {"SUBJECT": "dog", "OBJECT": "bread"}


def test_nothing_is_added_where_somebody_is_named(enc):
    for text in ("The man said a word.", "She laughed."):
        assert all(n.implied is None for n in token_nodes(enc.readings(text)[0].tree))


def test_endings_are_weights_not_rules():
    from naomi.words import GIVEN
    suggests = GIVEN.suggests
    assert suggests("canturreaba", "es")["person"]["3s"] > 0.1
    assert suggests("mesita", "es")["gender"]["Fem"] > suggests("mesita", "es")["gender"].get("Masc", 0)
    assert len(suggests("mesita", "es")["tag"]) > 1          # several classes stay possible


def test_two_ways_to_read_a_sentence(enc):
    def head_of(tree, word):
        return next(p.token for p in token_nodes(tree) if any(c.token == word for c in p.children))
    heads = {head_of(r.tree, "with") for r in enc.readings("I saw the man with the telescope.")}
    assert heads == {"saw", "man"}


def test_the_language_comes_in_through_its_files(enc):
    assert "lang" not in inspect.signature(T.TreeNet.__init__).parameters
    assert not np.array_equal(T.grammar_table("en"), T.grammar_table("es"))
    text = "El perro que vio la niña ladra."
    words = T.words_of(text, "es")
    x = T.numbers(words, enc.points, enc.sub_id)
    pick = [np.array([int(np.flatnonzero(x.word == i)[0]) for i in range(x.n)])]
    out = []
    for lang in ("es", "en"):                   # same words, same weights, another grammar file: other scores
        b = T.Batch([x], enc.points, len(enc.sub_id), [lang])
        with torch.no_grad():
            out.append(enc.net.arcs(b.inputs(pick), b.lens, b.node, b.allowed(pick))[1])
    assert not torch.allclose(out[0], out[1])


def test_an_unlisted_spelling_changes_nothing(enc):
    a, b = ([(n.token_index, n.rel) for n in token_nodes(enc.readings(f"{name} saw the dog.")[0].tree)] for name in ("Zorblat", "Quixnar"))
    assert a == b


def test_nothing_is_lost_on_the_way_to_the_mind(enc):
    """Made-up sentences, one for each way in which a reading once got lost after the network had seen it."""
    from naomi.mind import Grapher
    def at(text, word, lang="en"):
        tree = enc.readings(text, lang)[0].tree
        return tree, next(n for n in token_nodes(tree) if n.token == word)
    tree, rose = at("Rose saw the walks.", "rose")
    assert rose.kind == "name" or any(not senses for _p, _l, senses, _f in rose.also)               # it may be a name, which has no meaning
    walks = next(n for n in token_nodes(tree) if n.token == "walks")
    verb = next(form for _p, _l, senses, form in walks.also if senses and all(".v." in s for s in senses))
    assert walks.form and verb != walks.form                                # many walks; but "she walks" is not many
    g = Grapher(_sense_space(), [])([tree], tree)
    assert len(g.share) and np.isfinite(g.share).all() and (g.share >= 0).all()
    tree, bread = at("The bread was eaten by a dog.", "bread")
    assert {"OBJECT", "SUBJECT"} <= {r for i, _h, r, _p in tree.open if i == bread.token_index}
    tree, dog = at("The bread was eaten by a dog.", "dog")
    assert {"PREPOSITION", "SUBJECT"} <= {r for i, _h, r, _p in tree.open if i == dog.token_index}
    assert at("Contemplamos las estrellas.", "contemplamos", "es")[1].senses        # never counted; its ending is
    tags = {o.tag for o in T.words_of("I blicket it.")[1].options}
    assert {"VERB", "NOUN", "PRON", "ADP", "PROPN"} <= tags


def test_a_name_that_is_not_the_likeliest_reading_is_handed_on(enc):
    words = T.words_of("Did Anna see Will?")
    tree = enc.readings("", words=words)[0].tree
    (will,) = [x for n in token_nodes(tree) for x in (n, *n.folded) if x.token == "will"]         # read as a helper it is folded in, and kept beside
    assert will.kind == "name" or any(not senses for _p, _l, senses, _f in will.also)
