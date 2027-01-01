"""Memory as one web of trees that meet in what they have in common (naomi.web). The points are drawn at random: there are no words here"""
import torch

from naomi.folding import turns
from naomi.web import FACTS, NOW, TALKS, Web

B, K = 6, 46


def things(n, seed=0):
    x = torch.randn(n, K, generator=torch.Generator().manual_seed(seed))
    x[:, :B] = 0
    return x / x.norm(dim=1, keepdim=True)


X = things(8)
BLUE, CAR, TOM, SKY, COLOR, ANNA, HAS, IS = range(8)


def tree(*nodes):
    """(thing or things, up, rel)"""
    at = torch.stack([X[list(a) if isinstance(a, tuple) else [a]].sum(0) for a, _u, _r in nodes])
    return at, torch.tensor([u for _a, u, _r in nodes]), torch.tensor([r for _a, _u, r in nodes])


def web():
    w = Web(K, B)
    w.add(*tree((HAS, -1, 0), (TOM, 0, 2), ((CAR, BLUE), 0, 3), (CAR, 2, 0), (BLUE, 2, 0)))       # Tom has a blue car
    w.add(*tree((IS, -1, 0), (BLUE, 0, 2), (COLOR, 0, 5)), FACTS)                                 # blue is a color
    w.add(*tree((IS, -1, 0), (SKY, 0, 2), (BLUE, 0, 5)), FACTS)                                   # the sky is blue
    w.add(*tree((HAS, -1, 0), (ANNA, 0, 2), (CAR, 0, 3)))                                         # Anna has a car
    return w


def knot(w, x):
    return w.knots_of(X[x:x + 1])[0]


def test_all_that_is_said_of_blue_branches_off_blue_in_whatever_part():
    w = web()
    at = w.meets(knot(w, BLUE))
    assert sorted(t for t, _i in at) == [0, 1, 2]
    assert {t: int(w.trees[t].rel[i]) for t, i in at} == {0: 0, 1: 2, 2: 5}         # part of a thing, what is spoken of, what is said of another


def test_the_trees_stay_apart():
    w = web()
    assert len(w) == 4 and len(w.meets(knot(w, CAR))) == 2
    assert torch.equal(w.trees[1].at, tree((IS, -1, 0), (BLUE, 0, 2), (COLOR, 0, 5))[0])


def test_a_way_leads_across_the_layers():
    w = web()
    way = w.way([knot(w, TOM)], 1)
    assert way == [(knot(w, TOM), 0), (knot(w, BLUE), 1)]       # Tom - his blue car - blue - is a color
    assert w.way([knot(w, TOM)], 1, layers=(NOW,)) is None


def test_what_is_told_again_is_kept_once_and_known_to_be_told_twice():
    w = web()
    t = w.add(*tree((IS, -1, 0), (SKY, 0, 2), (BLUE, 0, 5)), FACTS, who=3)
    assert t == 2 and len(w) == 4 and [who for who, _when in w.trees[2].told] == [-1, 3]
    assert w.add(*tree((IS, -1, 0), (BLUE, 0, 2), (SKY, 0, 5)), FACTS) == 4         # the same things the other way round say something else


def test_what_was_just_used_is_nearer_at_hand():
    w = web()
    assert w.meets(knot(w, BLUE))[0][0] == 2
    w.go(0)
    assert w.meets(knot(w, BLUE))[0][0] == 0


def test_a_conversation_that_is_over_is_one_of_those_there_were():
    w = web()
    w.over()
    t = w.add(*tree((HAS, -1, 0), (TOM, 0, 2), (SKY, 0, 3)))
    assert [x.layer for x in w.trees] == [TALKS, FACTS, FACTS, TALKS, NOW] and [x.talk for x in w.trees] == [0, 0, 0, 0, 1]
    assert [p[0] for p in w.meets(knot(w, TOM))] == [t, 0]


def test_what_has_no_meaning_of_its_own_is_no_knot():
    w, small = web(), torch.zeros(1, K)
    small[0, 2] = 1.0
    at, up, rel = tree((SKY, -1, 0), (SKY, 0, 7))
    at[1] = small
    t = w.add(at, up, rel)
    assert w.trees[t].knots[1] == -1


def test_a_tree_comes_out_as_the_objects_that_went_in():
    w, turn = web(), turns(K)
    o = w.whole(0, turn)
    assert torch.allclose(o[0, 1], X[TOM] @ turn[2] + (X[CAR] + X[BLUE]) @ turn[3], atol=1e-5) and torch.equal(o[4, 0], X[BLUE])


def test_it_is_the_same_after_it_was_put_away(tmp_path):
    w = web()
    w.go(1), w.over(), w.save(tmp_path / "web.npz")
    v = Web.load(tmp_path / "web.npz")
    assert v.places == w.places and v.clock == w.clock and v.talk == 1
    assert all(torch.equal(a.at, b.at) and a.knots == b.knots and a.told == b.told and a.used == b.used and a.layer == b.layer for a, b in zip(v.trees, w.trees))


def test_somebody_who_is_named_again_is_the_same_somebody_however_the_name_was_hung():
    from naomi.tree import names_joined, walk
    from naomi.types import KIND_NAME, KIND_WORD, Node
    n = (lambda rel, x, i, kind, pos, *kids: Node(rel, x, i, x, pos, kind, children=list(kids)))
    known = {"ada lune"}
    names = (lambda root: [x.lemma for x, _d, _p in walk(names_joined(root, known)) if x.kind == KIND_NAME])
    below = n("ROOT", "lives", 2, KIND_WORD, "VERB", n("SUBJECT", "ada", 0, KIND_NAME, "PROPN", n("DESCRIPTION", "lune", 1, KIND_NAME, "PROPN")))
    taken_for_a_word = n("ROOT", "is", 1, KIND_WORD, "AUX", n("OBJECT", "lune", 3, KIND_NAME, "PROPN", n("DESCRIPTION", "ada", 2, KIND_WORD, "ADJ")))
    side_by_side = n("ROOT", "have", 4, KIND_WORD, "VERB", n("SUBJECT", "ada", 2, KIND_NAME, "PROPN"), n("SUBJECT", "lune", 3, KIND_NAME, "PROPN"))
    assert names(below) == names(taken_for_a_word) == names(side_by_side) == ["ada lune"]
    two = n("ROOT", "met", 1, KIND_WORD, "VERB", n("SUBJECT", "ada", 0, KIND_NAME, "PROPN"), n("OBJECT", "bo", 2, KIND_NAME, "PROPN"))
    assert sorted(names(two)) == ["ada lune", "bo"]


def test_whoever_tells_something_is_somebody_in_the_web():
    w = web()
    tom = w.somebody(X[TOM])
    assert tom == knot(w, TOM)                                  # he who is spoken of, and he who speaks
    t = w.add(*tree((IS, -1, 0), (SKY, 0, 2), (COLOR, 0, 5)), who=tom)
    w.add(*tree((IS, -1, 0), (SKY, 0, 2), (BLUE, 0, 5)), FACTS, who=tom)
    assert w.from_(tom) == [2, t] and w.from_(tom, (FACTS,)) == [2]
    assert [p[0] for p in w.meets(tom)] == [0]                  # what is said of him is another thing than what he says
    new = w.somebody(things(1, seed=5)[0])
    assert new == len(w.places) - 1 and w.meets(new) == [] and w.somebody(things(1, seed=5)[0]) == new
