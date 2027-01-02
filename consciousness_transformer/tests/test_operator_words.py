"""The small words that say what is done with the others: each lies on basic dimensions, they are apart, the numbers are in order, and each stands
as a word of its own in the tree."""
import itertools

import numpy as np
import pytest

from naomi.reader import Reader, _sense_space
from naomi.tree import walk
from naomi.words import GIVEN

OPERATORS = ["only", "except", "same", "too", "also", "each", "both", "other"]
NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def points(word):
    u = _sense_space()
    return [u.sense_dense(s) for _pos, s in u._fn_index["en", word]]


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


@pytest.mark.parametrize("word", OPERATORS + NUMBERS)
def test_lies_on_basic_dimensions_and_the_words_of_memory_know_it(word):
    u = _sense_space()
    for (_pos, sense), p in zip(u._fn_index["en", word], points(word)):
        assert p.any() and all(":" not in u.axes[i] for i in np.flatnonzero(p))
        assert any(sense in got for got in GIVEN.of("en").entry(word)["f"].values()), "data/words/en.txt.gz is older than the language file"


def test_operators_are_apart():
    # "too" in its second reading is "also", and is meant to lie where that does
    first = {w: points(w)[0] for w in OPERATORS}
    for a, b in itertools.combinations(OPERATORS, 2):
        assert cos(first[a], first[b]) < 0.8, (a, b)
    assert cos(points("too")[0], points("more")[0]) < 0.8
    assert cos(points("too")[1], points("also")[0]) > 0.99


def test_numbers_are_in_order():
    at = [points(w)[0] for w in NUMBERS]
    far = lambda a, b: float(np.linalg.norm(at[a] - at[b]))
    much = _sense_space()._fn_index["en", "many"][0][1]
    axis = int(np.flatnonzero(_sense_space().sense_dense(much))[0])
    assert [p[axis] for p in at] == sorted(p[axis] for p in at) and len({round(float(p[axis]), 3) for p in at}) == len(at)
    assert far(2, 3) > 0.05 and far(3, 4) < far(3, 1)
    for i, w in enumerate(NUMBERS):
        np.testing.assert_allclose(points(str(i))[0], at[i])


@pytest.fixture(scope="module")
def reader():
    return Reader()


@pytest.mark.parametrize("sentence, word, sense, under", [
    ("Everyone except Bob is happy.", "except", "fn.en.except.1", "everyone"),
    ("Bob likes all animals except cats.", "except", "fn.en.except.1", "animals"),
    ("Only Ann has a key.", "only", "fn.en.only.1", "has"),
    ("Bob has two dogs.", "two", "fn.en.two.1", "dogs"),
    ("Ann has three cats.", "three", "fn.en.three.1", "cats"),
    ("Bob has 2 dogs.", "2", "fn.en.2.1", "dogs"),
    ("How many dogs does Bob have?", "many", "fn.en.many.1", "dogs"),
    ("Ann's car is the same color as Bob's car.", "same", "fn.en.same.1", "color"),
    ("Ann likes cats too.", "too", "fn.en.too.2", "likes"),
    ("The soup is too hot.", "too", "fn.en.too.1", "hot"),
    ("Ann likes cats also.", "also", "fn.en.also.1", "likes"),
    ("Bob can swim.", "can", "fn.en.can.1", "swim"),
    ("Can Bob swim?", "can", "fn.en.can.1", "swim"),
    ("Both Bob and Ann are here.", "both", "fn.en.both.1", "and"),
    ("Each dog has a bone.", "each", "fn.en.each.1", "dog"),
    ("The other dog is big.", "other", "fn.en.other.1", "dog"),
])
def test_stands_in_the_tree(reader, sentence, word, sense, under):
    tree = reader.read(sentence).tree
    (node, parent), = [(n, p) for n, _d, p in walk(tree.root) if n.token == word]
    assert node.senses[0] == sense and parent.token == under
