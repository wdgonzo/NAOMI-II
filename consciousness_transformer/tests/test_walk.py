"""Going back into what was read while speaking, and building on it (naomi.walk). All points are drawn at random: no word lies anywhere near them"""
import torch

from naomi.folding import ROLES, turns
from naomi.walk import Build, Objects, Walk, nothing, of_clauses

K, SLOTS, WIDE = 48, ROLES, 32


def point(n=1):
    x = torch.randn(n, K)
    return x / x.norm(dim=1, keepdim=True)


def story():
    """Two sentences in talk 0, one in talk 1. 0 has( 1 who, 2 car = 3 itself + 4 blue ), 5 is( 6 car ); 7 runs( 8 dog )"""
    at = torch.zeros(9, 2, K)
    at[:, 0] = point(9)
    at[2, 0] = at[3, 0] + at[4, 0]
    return Objects(at, torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1]), torch.tensor([-1, 0, 0, 2, 2, -1, 5, -1, 7]), torch.tensor([0, 2, 3, 0, 0, 0, 2, 0, 2]), torch.tensor([0, 0, 0, 0, 0, 1, 1, 0, 0]), torch.zeros(9, dtype=torch.long))


def walk():
    torch.manual_seed(0)
    return Walk(K, WIDE, SLOTS)


def test_it_ends_somewhere_for_sure_and_only_in_its_own_talk():
    w, o = walk(), story()
    asked, h, of = torch.zeros(2, SLOTS, K), torch.randn(5, WIDE), torch.tensor([0, 1, 0, 1, 0])
    q, k, lp = w(o, w.look(o, asked), h, of, torch.arange(5))
    assert torch.equal(o.of[k], of[q])
    assert torch.allclose(torch.zeros(5).index_add(0, q, lp.exp()), torch.ones(5), atol=1e-5)


def test_it_learns_to_take_what_is_a_part_of_another_object():
    """Of the blue car it takes the blue, as it was said: the object itself and not something near it"""
    w, o = walk(), story()
    asked, h, of, place = torch.zeros(2, SLOTS, K), torch.randn(2, WIDE), torch.tensor([0, 1]), torch.tensor([10, 4])
    opt = torch.optim.Adam(w.parameters(), 1e-2)
    for _ in range(60):
        q, k, lp = w(o, w.look(o, asked), h, of, place)
        loss = -(lp[(q == 0) & (k == 4)] + lp[(q == 1) & (k == 8)]).sum()
        opt.zero_grad(), loss.backward(), opt.step()
    end = w.go(o, w.look(o, asked), h, of, place)
    assert end.tolist() == [4, 8]
    assert torch.equal(o.at[end[0], 0], o.at[4, 0])


def test_where_nothing_was_read_it_goes_nowhere():
    w, o = walk(), nothing(K, torch.zeros(1))
    assert w.go(o, w.look(o, torch.zeros(1, SLOTS, K)), torch.randn(1, WIDE), torch.tensor([0]), torch.tensor([0])).tolist() == [-1]


def test_a_clause_as_objects():
    x = torch.zeros(2, SLOTS, 2, K)
    x[1, 0, 0], x[1, 2, 0], x[1, 5, 1], x[1, 5, 0] = point(), point(), point(), point()
    o = of_clauses(x, torch.randn(2, 2, K), torch.tensor([False, True]), 3, 2)
    assert o.of.tolist() == [1, 1, 1] and o.up.tolist() == [-1, 0, 0] and o.rel.tolist() == [0, 2, 5] and torch.equal(o.at[2], x[1, 5])
    both = o.and_(o)
    assert both.up.tolist() == [-1, 0, 0, -1, 3, 3]
    assert both.only(torch.tensor([False] * 3 + [True] * 3)).up.tolist() == [-1, 0, 0]


def test_what_was_never_said_as_a_whole_is_put_together_exactly_from_any_number_of_things():
    """A ball; that it is blue, light and hers was said in three places. The object is new, and nothing in it is a guess"""
    torch.manual_seed(0)
    turn, b = turns(K), Build(WIDE, 6, 4)
    things = point(10)[None]
    to = things[0, 1] @ turn[5] + things[0, 4] @ turn[5] + things[0, 8] @ turn[9]
    steps = b.steps(to[None], things, turn)
    assert sorted((int(w), int(k) + 1) for w, k in steps) == [(1, 5), (4, 5), (8, 9)]
    h, slot = torch.randn(1, WIDE), torch.tensor([3])
    opt = torch.optim.Adam(b.parameters(), 1e-2)
    for _ in range(60):
        loss = b.loss(h, slot, steps, things).sum()
        opt.zero_grad(), loss.backward(), opt.step()
    assert torch.allclose(b.make(h, slot, things, turn)[0], to, atol=1e-4)


def test_what_cannot_be_put_together_is_not_practised_as_if_it_could():
    torch.manual_seed(0)
    turn, b = turns(K), Build(WIDE, 6, 4)
    steps = b.steps(point(), point(10)[None], turn)
    assert not steps or all(int(w) == -2 for w, _k in steps)


def speaker():
    from naomi.clause import ClauseNet
    torch.manual_seed(0)
    n = ClauseNet(K, wide=WIDE, narrow=8, places=5, basic=6, words=7, chooses=True, doubts=True, walks=True)
    n.forms.copy_(torch.randn(7, 6))
    return n


def test_what_it_fetches_while_it_speaks_is_the_object_and_no_word_near_it():
    """It only kept the car; the blue of it is fetched from the tree, number for number, though no word lies there"""
    n, o = speaker().eval(), story()
    s = n.start(torch.randn(2, SLOTS, 2, K))
    s.trees = o
    r = n.say(s)
    walk = r.whence.shape[-1] - 2
    r.whence[:] = -99.0
    r.whence[..., walk] = 0.0
    r.there[:], r.smaller[:], r.answers[:], r.form[:] = 1.0, -1.0, -1.0, 0.0
    r.form[..., -1] = 9.0                                       # in the form in which it was said
    n.walk.go = lambda o, look, h, of, place: torch.where(of == 0, 4, 8)
    with torch.no_grad():
        n.walk.more[-1].weight.zero_(), n.walk.more[-1].bias.fill_(-1.0)        # that is all of it
    y = n.picked(r, s.tag)
    assert torch.equal(y[0, 3, 0], o.at[4, 0]) and torch.equal(y[1, 3, 0], o.at[8, 0])


def test_what_it_said_is_one_more_sentence_to_go_back_to():
    from dataclasses import replace

    from train_clause import tells
    n, o = speaker().eval(), story()
    s = replace(n.start(torch.randn(2, SLOTS, 2, K)), trees=o)
    y = torch.zeros(2, SLOTS, 2, K)
    y[0, 0, 0], y[0, 5, 0] = point(), point()
    t = tells(n, s, y, torch.tensor([True, False])).trees
    assert len(t) == len(o) + 2 and t.of[-2:].tolist() == [0, 0] and int(t.when[-1]) > int(o.when.max()) and torch.equal(t.at[-1], y[0, 5])


def test_it_learns_through_all_of_it():
    n, o = speaker(), story()
    s = n.start(torch.randn(2, SLOTS, 2, K))
    s.trees = o
    r = n.say(s)
    i, slot = torch.tensor([0, 1]), torch.tensor([3, 2])
    got, own, (q, k, lp) = n.fetch(r, i, slot, learn=True)
    r.blend(i, slot, got, torch.stack([own, torch.zeros_like(own)], 1)).pow(2).sum().backward()
    assert n.walk.worth[-1].weight.grad.abs().sum() > 0 and n.start_from.weight.grad.abs().sum() > 0


def test_one_thing_that_was_told_here_and_there_is_added_up():
    """A ball; it is small; it is blue: in three places. The small blue ball was never said, and it is their sum, number for number"""
    from naomi.walk import sums
    w, o = walk(), story()
    to = (o.at[1, 0] + o.at[4, 0] + o.at[6, 0])[None]
    sets = sums(to, torch.tensor([0]), o, 0)[0]
    assert sorted(int(x[0]) for x in sets) == [1, 4, 6]
    assert sums(point(), torch.tensor([0]), o, 0) == [None]     # what does not add up from what was read is not taught as if it did
    asked, h, of, place = torch.zeros(2, SLOTS, K), torch.randn(1, WIDE), torch.tensor([0]), torch.tensor([6])
    opt = torch.optim.Adam(w.parameters(), 1e-2)
    for _ in range(120):
        loss = w.gathering(o, w.look(o, asked), h, of, place, [sets]).sum()
        opt.zero_grad(), loss.backward(), opt.step()
    with torch.no_grad():
        assert torch.allclose(w.gather(o, w.look(o, asked), h, of, place), to, atol=1e-5)


def test_from_what_it_read_it_may_go_on_along_what_is_known():
    """Rex is a dog: from the dog it can go on, and only if it read that"""
    from types import SimpleNamespace

    from clauses import Clauses
    D = Clauses.__new__(Clauses)
    D.word = torch.tensor([-1, 7, 8, 9])
    row = lambda t, turn, point, who=-1: [t, 0, 0, 0, point, who, turn, 1, 0]
    D.rows = [None, torch.tensor([row(0, 0, 1), row(0, 0, 2), row(0, 1, 3), row(0, 1, 3), row(0, 1, 2, 5), row(1, 0, 0)])]
    D.at = [None, torch.tensor([0, 5, 6])]
    told = D.told_of(torch.tensor([0, 1]), torch.tensor([[True, False], [True, True]]))
    assert sorted(told[0].tolist()) == [7, 8] and (told[1] == -1).all()
    told = D.told_of(torch.tensor([0]), torch.tensor([[False, True]]))
    assert [m for m in told[0].tolist() if m >= 0] == [9]       # each once, and nobody among them
