"""Going from sentence to sentence (naomi.seek), what sentences share (scripts/shared.py), names of several words"""
import numpy as np
import torch

from naomi.clause import PARTS, SLOTS, ClauseNet
from naomi.seek import KIND, SAME, Seek, loss
from shared import Kinds, share, spoken

D = 40


def nets():
    torch.manual_seed(0)
    return ClauseNet(D, wide=48, narrow=8, places=5, basic=6, words=7), Seek(48, 8, 5, size=32, passed=8)


def test_it_goes_only_where_it_may_and_any_number_of_sentences_will_do():
    n, k = nets()
    s = n.start(torch.randn(2, SLOTS, PARTS, D))
    for M in (1, 40):
        of, which = torch.arange(2).repeat_interleave(M), torch.arange(M).repeat(2)
        open_ = torch.ones(2, M, dtype=torch.bool)
        open_[1] = False
        z = k(n, s, torch.randn(2 * M, SLOTS, PARTS, D), of, which, open_, torch.zeros(2, M, 2, dtype=torch.long), torch.tensor([-1, -1]))
        assert z.shape == (2, M + 1) and (z[1, :M] < -1e3).all() and z[1].argmax() == M and (z[0, :M] > -1e3).all()


def test_what_is_said_after_it_bears_on_what_a_sentence_is_worth():
    n, k = nets()
    s, x = n.start(torch.randn(1, SLOTS, PARTS, D)), torch.randn(3, SLOTS, PARTS, D)
    z = (lambda which, m: k(n, s, x[which], torch.zeros(len(which), dtype=torch.long), torch.arange(len(which)), torch.ones(1, len(which), dtype=torch.bool), torch.zeros(1, len(which), 2, dtype=torch.long), torch.tensor([-1]))[0, m])
    assert not torch.equal(z([0, 1], 0), z([0], 0)) and not torch.equal(z([1, 0], 1), z([0, 1], 0))


def test_whichever_of_the_right_ones_it_takes_is_right():
    z = torch.tensor([[9.0, -9.0, -9.0], [-9.0, 9.0, -9.0]])
    both = torch.tensor([[True, True, False]] * 2)
    assert loss(z, both) < 1e-4 and loss(z, torch.tensor([[False, False, True]] * 2)) > 10


def test_a_sentence_about_a_seed_is_found_when_a_fruit_is_asked_about():
    up = 1 + __import__("build_facts").KINDS.index("is a kind of")
    kinds = Kinds(np.array([[0, up, 1], [1, up, 2], [2, up, 0]]))       # 0 seed, 1 fruit, 2 thing; and a ring in the links does no harm
    assert {1, 2} <= kinds(0)
    kinds = Kinds(np.array([[0, up, 1], [1, up, 2]]))
    word = np.array([0, 1, 5, -1])                          # which meaning each point is
    rows = [(0, 0, 0, 0, 0, -1, 0), (0, 0, 0, 0, 3, 4, 0), (0, 0, 0, 0, 2, -1, 1)]
    said, asked = spoken(rows, word, kinds), ({1}, {2})
    assert said[0][0] == {0, -5} and share(asked, said[0]) == KIND and share(asked, said[1]) == 0 and share(({5}, set()), said[1]) == SAME


def test_a_net_that_knew_fewer_slots_goes_on_as_it_was():
    import train_clause as T
    n, _k = nets()
    now = {k: v.clone() for k, v in n.state_dict().items()}
    assert T.grown(now, n.config, n.state_dict()) is now


def test_a_name_of_two_words_is_one_somebody():
    from naomi.tree import names_joined
    from naomi.types import KIND_NAME, KIND_WORD, Node
    name = (lambda t, i, rel="SUBJECT", kind=KIND_NAME: Node(rel=rel, token=t, token_index=i, lemma=t, pos="PROPN", kind=kind))
    x = name("marie", 0)
    x.children = [name("curie", 1, "DESCRIPTION"), name("tall", 2, "DESCRIPTION", KIND_WORD)]
    x = names_joined(x)
    assert x.lemma == "marie curie" and [c.token for c in x.children] == ["tall"]
    assert names_joined(name("curie", 0), {"marie curie", "anna"}).lemma == "marie curie"
    assert names_joined(name("curie", 0), {"marie curie", "irene curie"}).lemma == "curie"     # it could be either


def test_three_things_in_one_slot_are_ordered_one_beside_the_other():
    from clauses import cut, where
    from naomi.folding import BESIDE
    from naomi.mind import REL_ID
    O = REL_ID["OBJECT"]
    got = cut(range(4), np.array([-1, 0, 0, 0]), np.array([0, O, O, O]), lambda x: False)
    assert where(got) == {1: (0, O), 2: (1, BESIDE)} and [h for h, _i in got] == [2, 1, 0]


def test_a_drill_goes_up_the_links_from_one_of_the_meanings_of_a_word():
    from naomi.facts import Facts
    from shared import LONG, MEANINGS, UP, drills
    senses = ["gold.n.01", "gold.n.03", "wealth.n.01", "metal.n.01", "stuff.n.01"]
    f = Facts([(0, UP, 2), (1, UP, 3), (3, UP, 4)], 5)
    d = drills(f, senses, 400)
    way = d[:, 2 + MEANINGS:2 + MEANINGS + 3 * LONG].reshape(-1, LONG, 3)
    seen = set()
    for x, w in zip(d.tolist(), way.tolist()):
        steps = [s for s in w if s[0] >= 0]
        assert steps[-1][2] == x[1] and all(a[2] == b[0] for a, b in zip(steps, steps[1:])) and steps[0][0] in (x[0], *x[2:2 + MEANINGS])
        seen.add((senses[x[0]], senses[x[1]]))
    assert ("gold.n.01", "stuff.n.01") in seen and ("gold.n.01", "wealth.n.01") in seen       # asked as "gold", whichever gold it is


def test_when_it_went_astray_it_learns_to_turn_back():
    """A cat is a machine in one of its meanings: it went there, and from there it is to go back to the word and up by the other"""
    from naomi.facts import Facts
    from naomi.follow import Follow, Links
    from shared import ASTRAY, LONG, MEANINGS, UP, drills
    senses = ["cat.n.01", "cat.n.02", "feline.n.01", "machine.n.01", "animal.n.01", "thing.n.01"]
    f = Facts([(0, UP, 2), (2, UP, 4), (1, UP, 3), (3, UP, 5), (4, UP, 5)], 6)
    d = drills(f, senses, 300)
    lo = 2 + MEANINGS + 3 * LONG
    off = d[:, lo:].reshape(-1, ASTRAY, 3)
    gone = [(x, [s for s in w if s[0] >= 0]) for x, w in zip(d.tolist(), off.tolist()) if w[0][0] >= 0]
    assert gone and all(steps[0][0] in (0, 1) and x[1] not in [s[2] for s in steps] for x, steps in gone)
    torch.manual_seed(0)
    points, n = torch.randn(6, 20), Follow(26, 6, 3, 16)
    way, astray = torch.tensor([[[0, UP, 2], [2, UP, 4], [-1, -1, -1]]]), torch.tensor([[[1, UP, 3], [3, UP, 5]]])
    mind, asked, stand, links = torch.randn(1, 16), torch.zeros(1, 15, 20), torch.tensor([[0, 1, 4]]), Links(f, "cpu")
    asked[0, 3] = points[4]
    opt = torch.optim.Adam(n.parameters(), 5e-3)
    for _ in range(60):
        loss, hit = n.loss(mind, asked, stand, way, links, points, n=16, astray=astray)
        opt.zero_grad(), loss.backward(), opt.step()
    assert hit == 1.0
