"""The tree encoder: every word a node, several readings with probabilities, one network for every language."""
import inspect

import numpy as np
import pytest
import torch

from naomi import trees as T
from naomi.memory import Memory
from naomi.reader import CT_DIR, DEFAULT_ENCODER_CKPT, Reader, _sense_space
from naomi.statements import Operators, gist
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
        assert sorted(n.token_index for n in nodes) == [i for i, w in enumerate(words) if w.is_node]
        assert all(n.rel != REL_UNATTACHED for n in nodes) and sum(n.rel == REL_ROOT for n in nodes) == 1
        assert all(n.sense is None for n in nodes)          # meanings stay open


@pytest.mark.parametrize("lang, text, verb, dims", [
    ("en", "The man laughed, and said a word.", "said", {"KNOWN"}),
    ("en", "Open the door.", "open", {"YOU"}),
    ("es", "Quiero una manzana.", "quiero", {"I"}),
    ("es", "Comieron una manzana.", "comieron", {"PEOPLE", "KNOWN"}),
])
def test_an_implied_subject_is_the_variable_a_pronoun_is(enc, lang, text, verb, dims):
    ops, tree = Operators(_sense_space()), enc.readings(text, lang)[0].tree
    at = next(n for n in token_nodes(tree) if n.token == verb)
    (who,) = [c for c in at.children if c.rel == "SUBJECT"]
    assert who.implied == at.token_index and who.token_index >= len(T.words_of(text, lang)) and 0.5 <= who.sure <= 1
    assert all(ops.has(who, d) for d in dims) and who.kind == "word"        # a kind of somebody, never a name: who it is, is not said here


@pytest.mark.parametrize("lang, text, dim", [
    ("en", "Open the door!", "WANT"), ("en", "What a wonderful thing!", "FEEL"),
])
def test_what_the_form_adds_is_a_meaning_not_a_label(enc, lang, text, dim):
    u, root = _sense_space(), enc.readings(text, lang)[0].tree.root
    assert root.implied is not None and u.sense_signature(root.senses[0]).get(dim)
    who, what = root.children
    assert Operators(u).has(who, "I") and what.rel == "OBJECT" and what.implied is None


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
    from naomi.reader import suggests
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


def test_memory_keeps_the_other_reading():
    rd, mem = Reader(), Memory(_sense_space())
    rr = rd.read("I saw the man with the telescope.")
    assert rr.others and 0 < rr.sure < 1
    nid = mem.store(rr)
    assert mem.trust_of(nid).confidence > 0.95       # both say that I saw the man
    ops = Operators(_sense_space())
    assert gist(rr.tree, ops) == gist(rr.others[0][0], ops)


def test_a_reading_with_another_gist_is_kept_and_used_only_when_asked_for():
    rd, mem = Reader(), Memory(_sense_space())
    rr = rd.read("The dog slept.")
    other = rd.read("The dog ate a fish.")
    rr.sure, rr.others = 0.7, [(other.tree, 0.3)]
    nid = mem.store(rr)
    assert mem.trust_of(nid).confidence == pytest.approx(0.7)
    ((n, k, ratio),) = mem.other_readings([nid])
    assert n == nid and ratio == pytest.approx(3 / 7)
    assert mem.read_as(nid)[0].root.token == "slept"
    with mem.reading(nid, k):
        tree, sure, _links = mem.read_as(nid)
        assert tree.root.token == "ate" and sure == pytest.approx(3 / 7)
    assert mem.read_as(nid)[0].root.token == "slept"


@pytest.mark.xfail(reason="the loop has not been trained on what the encoder gives since 2026-12-23", strict=False)
def test_a_spanish_question_is_answered_from_spanish_sentences():
    """The loop was trained on English only: what it works on are points of meaning, not words."""
    train = pytest.importorskip("train_write_loop")
    from naomi.write_loop import Featurizer, SenseTable, WriteLoop, answer_from_memory
    ckpt = CT_DIR / "runs" / "write_loop_typed_2026-12-22" / "best.pt"
    if not ckpt.exists():
        pytest.skip("no trained loop")
    usvs, rd = _sense_space(), Reader(lang="es")
    model, _ = WriteLoop.load(str(ckpt), usvs, "cpu")
    fz = Featurizer(SenseTable(usvs, "real", 7), train.RELATIONS)
    mem = Memory(usvs, lang="es")
    for s in ("Juan comió una manzana.", "Pedro vio un perro."):
        mem.store(rd.read(s))
    for q, want in (("¿Qué comió Juan?", "manzana"), ("¿Quién vio un perro?", "pedro"), ("¿Qué vio Juan?", None)):
        assert answer_from_memory(model, mem, rd.read(q).tree, fz).text == want
