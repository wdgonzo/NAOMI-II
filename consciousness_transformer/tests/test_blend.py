"""A point that no single word has is said with several."""
from naomi.blend import Apart, blend, sayable, take_apart
from naomi.decoder import Decoder
from naomi.types import KIND_NAME, REL_ROOT, Node, Tree


def named(senses):
    axes = sayable("en").usvs.axes
    return {axes[a]: v for a, v in blend(senses).items()}


def test_a_point_of_two_words_is_said_with_two():
    got = take_apart(blend(["red.s.01", "ball.n.01"]), sayable("en"), Apart())
    assert {f.sense for f in got} == {"red.s.01", "ball.n.01"}


def test_a_point_of_one_word_is_said_with_one():
    assert [f.sense for f in take_apart(blend(["dog.n.01"]), sayable("en"), Apart())] == ["dog.n.01"]


def test_it_is_said_in_its_place_and_the_tree_given_stays_as_it_was():
    ball = Node("OBJECT", "", 1, "", "NOUN", point=named(["fn.en.the.1", "red.s.01", "ball.n.01"]))
    tree = Tree("", Node(REL_ROOT, "saw", 2, "see", "VERB", senses=["see.v.01"], form={"BEFORE": 1.0, "NOW": 1.0}, children=[Node("SUBJECT", "anna", 0, "anna", "PROPN", kind=KIND_NAME), ball]))
    assert Decoder().say(tree, "en")[0].text == "anna saw the red ball"
    assert ball.point and not ball.children
