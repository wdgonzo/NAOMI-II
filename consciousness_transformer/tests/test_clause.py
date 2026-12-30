"""The net that resolves one clause at a time (naomi.clause), and how talks are cut into clauses (scripts/clauses.py)"""
import numpy as np
import torch

from clauses import BESIDE, cut
from naomi.clause import PARTS, SLOTS, ClauseNet
from naomi.mind import REL_ID

S, O, M = (REL_ID[x] for x in ("SUBJECT", "OBJECT", "MODIFICATION"))
D = 40


def net():
    torch.manual_seed(0)
    return ClauseNet(D, wide=48, narrow=8, places=5)


def test_the_innermost_clause_comes_first_and_is_in_its_slot_too():
    #   0 says( 1 who, 2 is( 3 what, 4 how ) )
    up, rel = np.array([-1, 0, 0, 2, 2]), np.array([0, S, O, S, M])
    got = cut(range(5), up, rel, lambda x: False)
    assert [h for h, _i in got] == [2, 0]
    assert sorted(got[1][1]) == [(0, 0, ()), (1, S, ()), (2, O, ()), (3, O, (S,)), (4, O, (M,))]


def test_the_second_in_a_slot_stands_beside_the_first():
    up, rel = np.array([-1, 0, 0, 0]), np.array([0, O, O, O])
    items = cut(range(4), up, rel, lambda x: x == 1)[0][1]          # 1 is a small word: it comes last
    assert sorted(items) == [(0, 0, ()), (1, O, (BESIDE, BESIDE)), (2, O, ()), (3, O, (BESIDE,))]


def test_what_describes_a_thing_goes_into_its_vector():
    up, rel = np.array([-1, 0, 1]), np.array([0, S, M])
    assert (2, S, ()) in cut(range(3), up, rel, lambda x: False, {2})[0][1]


def test_a_clause_of_any_size_and_any_number_of_them_go_through():
    n = net()
    s = n.start(torch.randn(3, SLOTS, PARTS, D))
    for _ in range(30):
        s = n.read(s, torch.randn(3, SLOTS, PARTS, D), torch.zeros(3, dtype=torch.long))
    r = n.say(s)
    assert s.kept.shape == (3, 5, PARTS, D) and r.clause.shape == (3, SLOTS, PARTS, D) and torch.isfinite(r.clause).all()
    r.clause.sum().backward()
    assert n.go_on.weight_ih.grad.abs().sum() > 0


def test_who_is_not_reading_is_left_as_he_was():
    n = net()
    s = n.start(torch.randn(2, SLOTS, PARTS, D))
    t = n.read(s, torch.randn(2, SLOTS, PARTS, D), torch.zeros(2, dtype=torch.long), torch.tensor([True, False]))
    assert not torch.equal(t.mind[0], s.mind[0]) and torch.equal(t.mind[1], s.mind[1]) and torch.equal(t.kept[1], s.kept[1])


def test_a_whole_clause_as_one_thing_is_what_cutting_would_make_of_it():
    n, x = net(), torch.zeros(1, SLOTS, PARTS, D)
    a, b, c = torch.randn(3, D)
    x[0, 0, 0], x[0, S, 0], x[0, S, 1] = a, b, c
    w = n.whole(x)[0]
    assert torch.allclose(w[0], a) and torch.allclose(w[1], (b + c) @ n.turn[S], atol=1e-5)


def test_the_words_are_not_copied_for_every_talk():
    from types import SimpleNamespace as N

    import train_clause as T
    rows = torch.tensor([[0, 0, 0, 0, 1, 0, 0, 1, 0], [1, 0, 0, 0, 2, 0, 0, 1, 0]])
    d = N(code=torch.zeros(1), rows=[rows] * 3, at=[torch.tensor([0, 1, 2])] * 3, c=N(space=N(at=torch.randn(3, 4))), somebody=lambda who, mix: torch.zeros(len(who), 4))
    words = torch.randn(5, 2), torch.randn(2, 2), torch.randn(3, 2)
    assert all(T.sayable(d, t, None, words).big is words[0] for t in (0, 1))


def test_a_phrase_is_read_by_itself_before_what_it_stands_in():
    #   0 went( 1 she, 2 to( 3 hill( 4 the ) ) )
    P = REL_ID["PREPOSITION"]
    up, rel = np.array([-1, 0, 0, 2, 3]), np.array([0, S, M, P, REL_ID["SPECIFICATION"]])
    got = cut(range(5), up, rel, lambda x: x in (2, 4))
    assert [h for h, _i in got] == [2, 0] and (3, P, ()) in got[0][1] and (3, M, (P,)) in got[1][1]


def test_the_tag_is_one_of_four_and_unknown_before_anything_is_read():
    from naomi.clause import UNKNOWN
    n = net()
    s = n.start(torch.randn(3, SLOTS, PARTS, D))
    assert s.tag.tolist() == [UNKNOWN] * 3
    x, src = torch.randn(3, SLOTS, PARTS, D), torch.zeros(3, dtype=torch.long)
    t = n.read(s, x, src, torch.tensor([True, True, False]))
    assert not torch.equal(t.judged[0], s.judged[0]) and torch.equal(t.judged[2], s.judged[2])
    assert torch.equal(n.read(t, x, src, judge=False).judged, t.judged)      # what it said itself settles nothing


def test_what_is_said_depends_on_the_tag():
    n = net()
    s = n.start(torch.randn(1, SLOTS, PARTS, D))
    a, b = (n.say(s, tag=torch.tensor([k])).clause for k in (0, 1))
    assert torch.equal(a, b)                    # nothing learned of it yet
    torch.nn.init.normal_(n.told.weight)
    a, b = (n.say(s, tag=torch.tensor([k])).clause for k in (0, 1))
    assert not torch.allclose(a, b)


def test_the_right_tag_is_read_off_the_right_reply():
    from types import SimpleNamespace as N

    from naomi.clause import NOT_SO, OTHER, SO, UNKNOWN
    from train_clause import tags
    w, aim = torch.linalg.qr(torch.randn(20, 20))[0][:4], torch.zeros(4, SLOTS, PARTS, 25)
    aim[0, 0, 0, 5:], aim[1, 3, 0, 5:], aim[2, 0, 0, 5:], aim[3, 2, 0, 5:] = w[0] + w[3], w[1], w[2], w[2]
    assert tags(N(c=N(space=N(basic=5))), aim, w[:3]).tolist() == [SO, NOT_SO, UNKNOWN, OTHER]
