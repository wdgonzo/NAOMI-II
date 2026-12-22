"""Rules added 2026-12-22 for questions, 'if' sentences and names. Broader sets: consciousness_transformer/data/reading."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from parser import QuantumParser, Tag
from parser.pos_tagger import tag_sentence

_PARSER = QuantumParser(str(Path(__file__).resolve().parent.parent / "grammars" / "english.json"))


def edges(sentence):
    best = _PARSER.parse(tag_sentence(sentence)).best_hypothesis()
    word = lambda i: best.nodes[i].value.text.lower()  # noqa: E731
    return {(e.type.name, word(e.parent), word(e.child)) for e in best.edges}


@pytest.mark.parametrize("sentence, wanted", [
    ("What does John find ?", {("OBJECT", "find", "what"), ("SUBJECT", "find", "john")}),
    ("What did the king give his daughter ?", {("OBJECT", "give", "what"), ("INDIRECT_OBJECT", "give", "daughter")}),
    ("What is John eating ?", {("OBJECT", "eating", "what"), ("SUBJECT", "eating", "john")}),
    ("What 's John eating ?", {("OBJECT", "eating", "what"), ("SUBJECT", "eating", "john")}),
    ("How does Anna feel ?", {("COMPLEMENT", "feel", "how"), ("SUBJECT", "feel", "anna")}),
    ("What will the farmer 's wife cook ?", {("OBJECT", "cook", "what"), ("SUBJECT", "cook", "wife")}),
    ("Which ring did she lose ?", {("OBJECT", "lose", "ring"), ("DESCRIPTION", "ring", "which")}),
    ("If someone eats a fish , they find a coin .", {("OBJECT", "eats", "fish"), ("OBJECT", "find", "coin")}),
    ("If someone becomes strong they carry a stone .", {("COMPLEMENT", "becomes", "strong"), ("SUBJECT", "carry", "they")}),
    ("If someone eats a fish and they drink milk , they find a coin .",
     {("OBJECT", "eats", "fish"), ("OBJECT", "drink", "milk"), ("COORDINATION", "eats", "and")}),
    ("John 's sad .", {("COMPLEMENT", "'s", "sad"), ("SUBJECT", "'s", "john")}),
    ("The princess lost her ball .", {("DESCRIPTION", "ball", "her"), ("OBJECT", "lost", "ball")}),
    ("He went home .", {("SPECIFICATION", "home", "went")}),
])
def test_attachments(sentence, wanted):
    got = edges(sentence)
    assert wanted <= got, sorted(got)


def tags(sentence, **kw):
    return {w.text: w.pos for w in tag_sentence(sentence, **kw)}


def test_capitals_mark_names():
    assert tags("John met Rose .")["Rose"] == Tag.PROPN                 # also a flower and a past tense
    assert tags("Rose met John .")["Rose"] == Tag.PROPN                 # counted: usually a name when it opens a sentence
    assert tags("Dogs eat meat .")["Dogs"] == Tag.NOUN                  # a capital at the start says nothing by itself
    assert tags("He saw the King .")["King"] == Tag.NOUN                # a title
    assert tags("Dawn eats soup .")["Dawn"] != Tag.PROPN
    assert tags("Dawn eats soup .", known_names=("dawn",))["Dawn"] == Tag.PROPN   # met as a name elsewhere in the text


def test_text_without_capitals_is_read_as_before():
    assert tags("rose met john .")["rose"] != Tag.PROPN
    assert tags("JOHN EATS A ROSE .")["ROSE"] != Tag.PROPN              # all capitals: no evidence


def test_mutually_pointing_edges_do_not_recurse():
    edges("The Supreme Court announced its ruling today in Hamdan v. Rumsfeld divided along idelogical lines .")
