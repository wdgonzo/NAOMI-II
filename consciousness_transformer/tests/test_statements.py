"""Trace, trust, local variables and the check (THOUGHT_LOOP_DESIGN.md sections 4-5)."""
import pytest

from naomi.memory import LAYER_FACT, LAYER_LONG, Memory
from naomi.reader import _sense_space
from naomi.statements import (STATUS_HYPOTHESIS, STATUS_RETRACTED, STATUS_VERIFIED, Operators, ThoughtWeb, check,
                              derivations, split_conditional)
from naomi.tree import walk
from naomi.types import KIND_NAME, REL_ROOT, Node, Tree


@pytest.fixture(scope="module")
def ops():
    return Operators(_sense_space())


class B:
    """Small tree builder; numbers tokens as it goes."""

    def __init__(self):
        self.i = 0

    def n(self, rel, tok, pos, sense=None, kids=(), **kw):
        node = Node(rel, tok, self.i, tok, pos, senses=[sense] if sense else [], **kw)
        self.i += 1
        node.children = list(kids)
        return node


def fn(w):
    return f"fn.en.{w}.1"


def fact(who, verb, obj, neg=False, obj_pos="NOUN", rel="OBJECT", instance=None):
    b = B()
    kids = [b.n("SUBJECT", who, "PROPN", kind=KIND_NAME)]
    if neg:
        kids.append(b.n("MODIFICATION", "not", "PART", fn("not")))
    kids.append(b.n(rel, obj.split(".")[0], obj_pos, obj, instance=instance))
    return Tree("", b.n(REL_ROOT, verb.split(".")[0], "VERB", verb, kids))


def pet_rule(var="someone", they="they"):
    b = B()
    dog = b.n("OBJECT", "animal", "NOUN", "animal.n.01", [b.n("DESCRIPTION", "an", "DET", fn("an"))])
    lose = b.n("MODIFICATION", "loses", "VERB", "lose.v.01", [b.n("SUBJECT", var, "PRON", fn(var)), dog])
    cond = b.n("SUBORDINATION", "if", "SCONJ", fn("if"), [lose])
    pron = b.n("SUBJECT", they, "PRON", fn(they))
    pron.senses = ["fn.en.they.1", "fn.en.they.2"] if they == "they" else pron.senses
    return Tree("", b.n(REL_ROOT, "feel", "VERB", "feel.v.01", [cond, pron, b.n("COMPLEMENT", "sad", "ADJ", "sad.a.01")]))


def sad(who):
    return fact(who, "feel.v.01", "sad.a.01", obj_pos="ADJ", rel="COMPLEMENT")


def test_lexicon_marks_the_three_kinds_of_open_slot(ops):
    n = lambda w, pos="PRON": Node("SUBJECT", w, 0, w, pos, senses=list(ops.usvs.senses_of_surface(w, pos, "en")[0]))
    for w in ("someone", "anyone", "everyone", "something"):
        assert ops.is_variable(n(w)) and not ops.is_anaphor(n(w))
    for w in ("she", "it", "they"):
        assert ops.is_anaphor(n(w)) and not ops.is_variable(n(w))
    assert ops.is_hole(n("who")) and not ops.is_variable(n("who"))
    assert ops.has(n("somewhere", "ADV"), "SOME") and ops.has(n("somewhere", "ADV"), "WHERE")


@pytest.mark.parametrize("var", ["someone", "anyone", "everyone"])
def test_valid_derivation_is_verified_with_its_trace(ops, var):
    w = ThoughtWeb(ops)
    s = w.add(fact("anna", "lose.v.01", "dog.n.01"), confidence=0.9, source_id="story")
    g = w.add(pet_rule(var), confidence=0.7, source_id="book")
    d = w.write(sad("anna"), [s.sid, g.sid])
    assert d.status == STATUS_VERIFIED
    assert d.confidence == 0.7                      # never surer than its weakest premise
    assert "R:anna" in d.bindings.values()
    assert {x.sid for x in w.trace(d.sid)} == {d.sid, s.sid, g.sid}
    assert w.sources(d.sid) == {"story", "book"}


@pytest.mark.parametrize("bad", [
    fact("anna", "lose.v.01", "rose.n.01"),             # not an animal
    fact("anna", "lose.v.01", "dog.n.01", neg=True),    # did not lose it
    fact("anna", "find.v.01", "dog.n.01"),              # a different event
    fact("bob", "lose.v.01", "dog.n.01"),               # someone else
])
def test_near_misses_stay_hypotheses(ops, bad):
    w = ThoughtWeb(ops)
    d = w.write(sad("anna"), [w.add(bad).sid, w.add(pet_rule()).sid])
    assert d.status == STATUS_HYPOTHESIS and d.confidence < 1.0


def test_check_needs_exactly_the_right_premises(ops):
    w = ThoughtWeb(ops)
    s, g = w.add(fact("anna", "lose.v.01", "dog.n.01")), w.add(pet_rule())
    other = w.add(fact("bob", "find.v.01", "rose.n.01"))
    assert not check(sad("anna"), [g], ops).ok
    assert not check(sad("anna"), [s], ops).ok
    assert not check(sad("anna"), [s, g, other], ops).ok
    assert check(sad("anna"), [s, g], ops).ok


def test_someone_outside_a_condition_is_not_a_rule(ops):
    b = B()
    t = Tree("", b.n(REL_ROOT, "break", "VERB", "break.v.02", [b.n("SUBJECT", "someone", "PRON", fn("someone")),
                                                               b.n("OBJECT", "window", "NOUN", "window.n.01")]))
    assert split_conditional(t, ops) is None
    w = ThoughtWeb(ops)
    assert list(derivations(w.add(t), [w.add(fact("anna", "lose.v.01", "dog.n.01"))], ops)) == []


def test_retraction_cascades_and_keeps_the_trace(ops):
    w = ThoughtWeb(ops)
    s, g = w.add(fact("anna", "lose.v.01", "dog.n.01")), w.add(pet_rule())
    d = w.write(sad("anna"), [s.sid, g.sid])
    assert set(w.retract(s.sid)) == {s.sid, d.sid}
    assert w.items[d.sid].status == STATUS_RETRACTED and g in w.live()


def test_repeated_claims_from_one_source_count_once(ops):
    w = ThoughtWeb(ops)
    a = w.add(sad("anna"), confidence=0.6, source_id="gossip")
    w.add(sad("anna"), confidence=0.6, source_id="gossip")
    assert w.support(a.sid) == pytest.approx(0.6)
    w.add(sad("anna"), confidence=0.6, source_id="diary")
    assert w.support(a.sid) == pytest.approx(0.84)


def test_memory_keeps_variables_and_instances_apart(ops):
    m = Memory(usvs=ops.usvs)
    a, b = m.store(pet_rule()), m.store(pet_rule())
    slots = [k for k in m.web_nodes if k.startswith("V:")]
    assert len(slots) == 2 and all(len(m.web_nodes[k].tree_ids) == 1 for k in slots)
    m.store(fact("anna", "lose.v.01", "dog.n.01", instance="annas_dog"))
    m.store(fact("bob", "lose.v.01", "dog.n.01", instance="bobs_dog"))
    assert {"I:annas_dog", "I:bobs_dog"} <= set(m.web_nodes)


def test_memory_round_trip_guards_the_fact_layer(ops):
    m = Memory(usvs=ops.usvs, trust_fact_ingest=True)
    s = m.store(fact("anna", "lose.v.01", "dog.n.01"), provenance={"confidence": 0.8, "source_id": "story"})
    g = m.store(pet_rule())
    w = ThoughtWeb.from_memory(m)
    d = w.write(sad("anna"), [x.sid for x in w.live()])
    guess = w.write(sad("bob"), [x.sid for x in w.live()][:2])
    assert (d.status, guess.status) == (STATUS_VERIFIED, STATUS_HYPOTHESIS)
    (nid,) = w.commit(m)
    t = m.trust_of(nid)
    assert t.confidence == 0.8 and set(t.premises) == {s, g}
    assert w.commit(m) == []                                    # saved once
    hyp = m.write(sad("bob"), [s], status=STATUS_HYPOTHESIS, confidence=0.99)
    assert m.trust_of(hyp).confidence == 0.8
    m.promote(hyp, LAYER_LONG, keep_soft_copy=False)
    with pytest.raises(PermissionError):
        m.promote(hyp, LAYER_FACT)
    with pytest.raises(ValueError):
        m.write(sad("bob"), [], status=STATUS_VERIFIED, confidence=1.0)
    m.retract(s)
    assert m.trust_of(nid).status == STATUS_RETRACTED
    assert len(ThoughtWeb.from_memory(m).live()) == 1           # only the general statement is left


@pytest.mark.parametrize("text, more", [
    ("There was a fisherman who lived in a hut.", ["lived", "fisherman", "hut"]),
    ("John saw a dog which ate the bread.", ["ate", "dog", "bread"]),
    ("Someone who eats a fish feels sad.", None),
    ("John did not see a dog which ate the bread.", None),
    ("If John saw a dog which ate the bread, he slept.", None),
])
def test_a_clause_about_somebody_is_a_statement_of_its_own(text, more):
    from naomi.reader import Reader
    from naomi.statements import said_of_it, view
    ops = Operators(_sense_space())
    got = said_of_it(view(Reader().read(text).tree, ops), ops)
    if more is None:
        assert not got
    else:
        (root,) = got
        words = [n.token for n, _d, _p in walk(root)]
        assert root.token == more[0] and set(more) <= set(words)


@pytest.mark.parametrize("text", ["I will sing a song.", "You opened the door.", "We saw a wolf."])
def test_i_you_and_we_take_part(text):
    """They were dropped as helper words, so half of all dialogue was about nobody."""
    from naomi.reader import Reader
    from naomi.statements import assertions, clause_of
    ops = Operators(_sense_space())
    (t,) = assertions(Reader(use_encoder=False).read(text).tree, ops)
    (who,) = [n for r, n in clause_of(t.root, ops).args if r == "SUBJECT"]
    assert ops.is_anaphor(who)          # somebody to be worked out, not a name and not an answer
