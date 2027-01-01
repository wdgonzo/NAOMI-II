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
    n = ClauseNet(D, wide=48, narrow=8, places=5, basic=6, words=7)
    n.forms.copy_(torch.randn(7, 6))
    n.tagged[:2] = torch.randn(2, D - 6)
    return n


def test_the_innermost_clause_comes_first_and_is_in_its_slot_too():
    #   0 says( 1 who, 2 is( 3 what, 4 how ) )
    up, rel = np.array([-1, 0, 0, 2, 2]), np.array([0, S, O, S, M])
    got = cut(range(5), up, rel, lambda x: False)
    assert [h for h, _i in got] == [2, 0]
    assert sorted(got[1][1]) == [(0, 0, ()), (1, S, ()), (2, O, ()), (3, O, (S,)), (4, O, (M,))]


def test_the_second_in_a_slot_stands_beside_the_first():
    up, rel = np.array([-1, 0, 0, 0]), np.array([0, O, O, O])
    first, items = cut(range(4), up, rel, lambda x: x == 1)          # 1 is a small word: it comes last
    assert first == (2, [(2, 0, ()), (3, BESIDE, ()), (1, BESIDE, (BESIDE,))])     # what has one beside it is a phrase too, so that it can be said
    items = items[1]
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
    assert s.kept.shape == (3, 5, PARTS, D) and r.mixed().shape == (3, SLOTS, PARTS, D) and torch.isfinite(r.mixed()).all()
    assert n.picked(r, s.tag).shape == (3, SLOTS, PARTS, D)
    r.mixed().sum().backward()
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
    a, b = (n.say(s, tag=torch.tensor([k])).form for k in (0, 1))
    assert torch.equal(a, b)                    # nothing learned of it yet
    torch.nn.init.normal_(n.told.weight)
    a, b = (n.say(s, tag=torch.tensor([k])).form for k in (0, 1))
    assert not torch.allclose(a, b)


def test_the_right_tag_is_read_off_the_right_reply():
    from types import SimpleNamespace as N

    from naomi.clause import NOT_SO, OTHER, SO, UNKNOWN
    from train_clause import tags
    w, aim = torch.linalg.qr(torch.randn(20, 20))[0][:4], torch.zeros(4, SLOTS, PARTS, 25)
    aim[0, 0, 0, 5:], aim[1, 3, 0, 5:], aim[2, 0, 0, 5:], aim[3, 2, 0, 5:] = w[0] + w[3], w[1], w[2], w[2]
    assert tags(N(c=N(space=N(basic=5))), aim, w[:3]).tolist() == [SO, NOT_SO, UNKNOWN, OTHER]


def test_a_word_is_put_together_from_what_was_picked():
    from naomi.clause import NOT_SO
    n, src, own = net(), torch.randn(1, PARTS, 9, D), torch.randn(1, PARTS, D)
    at = (lambda w, f, a: n.put_together(src, own, torch.tensor([w]), torch.tensor([f]), torch.tensor([a]), torch.tensor([NOT_SO]))[0])
    y = at([4, 9], 2, True)
    assert torch.allclose(y[0, :6], n.forms[2]) and torch.allclose(y[0, 6:], src[0, 0, 4, 6:] + n.tagged[NOT_SO]) and torch.equal(y[1], own[0, 1])
    assert torch.equal(at([4, 0], 7, False)[0], src[0, 0, 4])           # the form as it is there


def test_a_smaller_clause_is_ordered_inside_a_smaller_clause():
    """Told for each slot whether there is anything, and whether that is to be a clause: two levels down it ends, and all of it lies in the slot, folded"""
    n = net()
    s = n.start(torch.randn(1, SLOTS, PARTS, D))
    level, within = [0], n.within

    def parts(r):
        k = level[0]
        level[0] += 1
        r.there[:], r.smaller[:] = -1, -1
        r.there[:, 0] = r.there[:, S] = 1
        if k < 2:
            r.there[:, O] = r.smaller[:, O] = 1
        return r
    n.within = lambda r, a, b: parts(within(r, a, b))
    y = n.picked(parts(n.say(s)), s.tag)[0]
    assert level[0] == 3 and (y[O, 0] ** 2).sum() > 0
    inner = y[O, 1] @ n.turn[O].T @ n.turn[S].T         # who does it, in the clause within the clause
    assert (y[O, 1] ** 2).sum() > (y[S, 1] ** 2).sum() * 0 and torch.isfinite(inner).all()


def test_a_net_that_orders_without_end_comes_to_one():
    n = net()
    torch.nn.init.constant_(n.smaller.bias, 50.0)
    torch.nn.init.constant_(n.there.bias, 50.0)
    s = n.start(torch.randn(2, SLOTS, PARTS, D))
    assert torch.isfinite(n.picked(n.say(s), s.tag)).all()


def test_what_is_kept_by_choice_is_one_thing_as_it_was_read():
    torch.manual_seed(0)
    n = ClauseNet(D, wide=48, narrow=8, places=5, basic=6, words=7, chooses=True).eval()
    torch.nn.init.normal_(n.keep.bias, std=3.0)
    x = torch.randn(2, SLOTS, PARTS, D)
    s = n.read(n.start(torch.randn(2, SLOTS, PARTS, D)), x, torch.zeros(2, dtype=torch.long))
    every = torch.cat([torch.zeros(2, 1, PARTS, D), x, n.whole(x)[:, None]], 1)
    for r in range(5):
        for p in range(PARTS):
            far = ((every[:, :, p] - s.kept[:, r, None, p]) ** 2).sum(-1)
            assert (far.min(1).values < 1e-6).all()
    n.train()
    n.read(n.start(x), x, torch.zeros(2, dtype=torch.long)).kept.square().sum().backward()
    assert n.keep.weight.grad.abs().sum() > 0           # and it can still be learned


def doubter():
    torch.manual_seed(0)
    n = ClauseNet(D, wide=48, narrow=8, places=5, basic=6, words=7, doubts=True)
    n.forms.copy_(torch.randn(7, 6))
    return n.eval()


def test_what_makes_no_sense_is_said_again_for_as_long_as_it_gets_better():
    n = doubter()
    s = n.start(torch.randn(3, SLOTS, PARTS, D))
    near = lambda x: (None, torch.ones(len(x)))
    marks = iter([torch.tensor([1.0, -3.0, -3.0]), torch.tensor([9.0, -2.0, -4.0]), torch.tensor([9.0, 2.0, 9.0])])
    n.sense = lambda s, y, off: next(marks)
    y, _more, _s, much, again = n.spoken(s, near, torch.ones(3, dtype=torch.bool))
    assert again.tolist() == [0, 2, 0] and much.tolist() == [1.0, 2.0, -3.0]        # the first was content, the second got there, the third got no better and says what it had
    assert torch.equal(y[0], n.picked(n.say(s), s.tag)[0]) and torch.equal(y[2], n.picked(n.say(s), s.tag)[2])


def test_who_does_not_speak_does_not_doubt():
    n = doubter()
    s = n.start(torch.randn(2, SLOTS, PARTS, D))
    n.sense = lambda s, y, off: torch.full((2,), -1.0)
    assert n.spoken(s, lambda x: (None, torch.ones(len(x))), torch.zeros(2, dtype=torch.bool))[4].tolist() == [0, 0]


def test_it_is_told_how_far_from_any_word_the_things_lie_that_it_made():
    n = doubter()
    r = n.say(n.start(torch.randn(3, SLOTS, PARTS, D)))
    r.there[:], r.smaller[:] = 1.0, -1.0
    near = lambda x: (None, torch.full((len(x),), 7.0))
    r.whence[..., -1] = -99.0
    assert (n.attempt(r, torch.zeros(3, dtype=torch.long), near)[1] == 0).all()
    assert (n.attempt(r, torch.zeros(3, dtype=torch.long), near, 1.0)[1] == 7).all()


def test_a_sentence_is_right_if_it_has_the_right_words():
    import train_clause as T
    a = torch.zeros(3, SLOTS, PARTS, 2)
    a[:, 0, 0, 0] = 1.0
    y = a.clone()
    y[0, 0, 0, 0], y[1, 0, 0, 0], y[2, 3, 0, 1] = 0.8, -1.0, 1.0                    # a little off, another word, one word too many
    assert T.as_right(y, a, lambda x: (x[:, 0].round(),)).tolist() == [True, False, False]


def test_what_it_makes_lies_no_farther_out_than_the_farthest_word():
    n = doubter()
    s = n.start(torch.randn(3, SLOTS, PARTS, D))
    before = n.say(s).own[:, :, 0, 6:]
    n.reach.fill_(float(before.norm(dim=-1).median()))
    after = n.say(s).own[:, :, 0, 6:]
    assert after.norm(dim=-1).max() <= n.reach + 1e-4
    near = before.norm(dim=-1) < n.reach
    assert torch.allclose(before[near], after[near]) and near.any() and not near.all()


def test_what_was_too_far_out_learns_its_way_back():
    n = doubter()
    with torch.no_grad():
        s = n.start(torch.randn(3, SLOTS, PARTS, D))
        n.point.weight *= 5.0
        n.point.bias *= 5.0
    to = torch.zeros(D - 6)
    to[0] = 1.0

    def size():                                                 # of what it makes, before it is set back
        n.reach.fill_(1e6)
        with torch.no_grad():
            return float(n.say(s).own[:, :, 0, 6:].norm(dim=-1).mean())
    before, opt = size(), torch.optim.SGD([n.point.weight, n.point.bias], lr=0.1)
    for _ in range(60):
        n.reach.fill_(1.7)
        opt.zero_grad()
        ((n.say(s).own[:, :, 0, 6:] - to) ** 2).sum(-1).mean().backward()
        opt.step()
    assert before > 3.4 and size() < 0.8 * before, (before, size())


def test_a_sentence_in_a_sentence_in_a_sentence_comes_to_an_end():
    from naomi.clause import MOST
    n = doubter()
    s, deep = n.start(torch.randn(40, SLOTS, PARTS, D)), []
    with torch.no_grad():
        n.smaller.weight.zero_(), n.smaller.bias.fill_(-5.0), n.there.weight.zero_(), n.there.bias.fill_(-5.0)
        n.smaller.bias[3], n.there.bias[3] = 5.0, 5.0           # in every clause there is one more
    within = n.within
    n.within = lambda r, i, slot: (deep.append(1), within(r, i, slot))[1]
    r = n.say(s)
    r.smaller[1:] = -5.0                                        # in one talk of many: there is room for thousands
    n.picked(r, s.tag)
    assert len(deep) == MOST
