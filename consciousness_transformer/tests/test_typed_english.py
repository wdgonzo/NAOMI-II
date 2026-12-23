"""Typed English, sentence to clause and story to answer. Floors sit a little under the scores of 2026-12-22."""
import pytest

from check_reading import DATA, describe, norm
from naomi.reader import Reader, _sense_space
from naomi.statements import Operators, assertions, split_conditional


@pytest.fixture(scope="module")
def ops():
    return Operators(_sense_space())


@pytest.fixture(scope="module")
def reader():
    return Reader()


@pytest.mark.parametrize("split, floor", [("dev", 73), ("heldout", 72)])
def test_reading_sets(split, floor, ops, reader):
    rows = [x.split("\t") for x in (DATA / f"{split}.tsv").read_text().splitlines()]
    right = sum(describe(reader.read(t).tree, ops) == norm(want) for _g, t, want in rows)
    assert len(rows) == 78 and right >= floor


def said(reader, ops, text):
    from check_reading import show
    from naomi.statements import clause_of
    return [show(clause_of(t.root, ops), ops) for t in assertions(reader.read(text).tree, ops)]


@pytest.mark.parametrize("text, want", [
    ("The coin was stolen.", ["steal O=coin"]),                                 # not: the coin stole
    ("Jack was bitten by the dog.", ["bite O=Jack S=dog"]),
    # who drank is a variable the loop resolves (owner, 2026-12-22)
    ("John ate the fish and drank the milk.", ["eat O=fish S=John", "drink O=milk S=they"]),
    ("John and Mary found a coin.", ["find O=coin S=John", "find O=coin S=Mary"]),
    ("No dog eats fruit.", ["not eat O=fruit S=dog"]),
    ("John did not eat the fish and the cake.", ["not eat S=John"]),            # does not deny each
])
def test_what_a_sentence_states(text, want, ops, reader):
    assert said(reader, ops, text) == want


@pytest.mark.parametrize("text", ["When someone eats a fish, they find a coin.", "Unless someone sleeps, they become weak.",
                                  "If someone eats a fish or a cake, they become strong."])
def test_a_conditional_never_passes_for_a_fact(text, ops, reader):
    assert split_conditional(reader.read(text).tree, ops) is not None


def test_unless_turns_the_condition_round(ops, reader):
    (cond,), then = split_conditional(reader.read("Unless someone sleeps, they become weak.").tree, ops)
    assert cond.negated and not then.negated


@pytest.mark.parametrize("facts, rule, follows", [
    ("John eats a fish.", "If someone eats an animal, they feel sad.", True),
    ("John does not eat a fish.", "If someone does not eat an animal, they feel sad.", False),      # may eat others
    ("John does not eat an animal.", "If someone does not eat a fish, they feel sad.", True),
    ("John does not eat a fish.", "Unless someone eats a fish, they feel sad.", True),
    ("John eats a fish.", "Unless someone eats a fish, they feel sad.", False),
    ("John does not eat a fish.", "If someone does not eat, they feel sad.", False),
    ("John does not eat a fish.", "If someone does not eat anything, they feel sad.", False),
    ("John can eat a fish.", "If someone eats a fish, they feel sad.", False),
    ("John eats a red apple.", "If someone eats an apple, they feel sad.", True),
    ("John eats an apple.", "If someone eats a red apple, they feel sad.", False),
    ("John sleeps in a castle.", "If someone sleeps in a barn, they feel sad.", False),
    ("John sleeps in a barn.", "If someone sleeps in a barn, they feel sad.", True),
    ("John sleeps in a barn.", "If someone sleeps, they feel sad.", True),
    ("John eats a fish.", "If someone eats a fish or a cake, they feel sad.", False),               # true, but not expressible yet
    ("John was seen.", "If someone sees, they feel sad.", False),
    ("Nobody eats a fish.", "If someone eats a fish, they feel sad.", False),
    ("She eats a fish.", "If someone eats a fish, they feel sad.", True),
])
def test_what_follows_from_typed_sentences(facts, rule, follows, ops, reader):
    from naomi.statements import ThoughtWeb, derivations
    web = ThoughtWeb(ops)
    for text in (facts, rule):
        for t in assertions(reader.read(text).tree, ops):
            web.add(t)
    general = [s for s in web.live() if s.parts(ops) is not None]
    plain = [s for s in web.live() if s.parts(ops) is None]
    assert len(general) == 1 and bool(list(derivations(general[0], plain, ops))) == follows
