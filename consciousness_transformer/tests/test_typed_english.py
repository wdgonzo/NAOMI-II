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
    return Reader(use_encoder=False)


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
    ("John ate the fish and drank the milk.", ["eat O=fish S=John", "drink O=milk S=John"]),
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
