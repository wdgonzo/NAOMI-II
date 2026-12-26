"""The mind that writes: its free points are what it says they are, it cannot see ahead, and it can learn."""
import random
from dataclasses import replace

import numpy as np
import pytest
import torch

import train_thinker as T
from naomi.thinker import AHEAD, Batch, Space, Thinker
from talks import Maker
from naomi.trees import TAGS


@pytest.fixture(scope="module")
def made():
    m, rng, num = Maker(), random.Random(0), T.Numbers()
    talks = [t for _ in range(4) for t in m.pair(rng)]
    got = [num.talk([x for s in (*t.said, t.asked) for x in T.read(s)], T.read(t.reply)) for t in talks]
    assert all(got)
    space = Space.of(num.points, np.ones(len(num.usvs.axes), dtype=np.float32), ~np.array(num.names_only))
    return num, space, {k: torch.from_numpy(v) for k, v in T.together(got).items()}, talks


def net_of(num, **kw):
    torch.manual_seed(0)
    return Thinker(len(num.usvs.axes), len(TAGS), width=48, heads=4, layers=2, drop=0.0, **kw)


def test_how_far_a_free_point_lies_is_what_the_dimensions_say(made):
    num, space, d, _t = made
    net, b = net_of(num).eval(), T.batch(d)
    torch.nn.init.normal_(net.out, std=0.01)
    begun = net.begin(b, space)
    m = net.step(b, begun, None)
    m = net.step(b, begun, m)
    far, own = net.far(m.of, m.free, b, space, begun.seen_out, torch.arange(len(num.points)))
    full = torch.zeros(len(num.points), len(num.usvs.axes))
    full[space.row, space.at] = space.value
    v = m.of[0] @ full[b.row[0]] + m.free[0] @ net.out.T
    assert torch.allclose(((v[:, None] - full[None]) ** 2).sum(-1), far[0], rtol=1e-3, atol=1e-2)


def test_a_reply_is_not_seen_before_it_is_said(made):
    num, space, d, _t = made
    net, b = net_of(num).eval(), T.batch(d)
    begun = net.begin(b, space)
    one = net.reply(b, begun, None)["kind"]
    b.say_row[:, 3:] = 1
    b.say_rel[:, 3:] = 2
    assert torch.allclose(one[:, :4], net.reply(b, begun, None)["kind"][:, :4], atol=1e-5)


def test_time_up_is_no_answer(made):
    num, space, d, _t = made
    net = net_of(num).eval()
    said = iter([[k - 3.0, k - 3.0 + AHEAD] for k in range(5)])            # surer with every step, as much as it expected, and expecting more
    net.sure = lambda m: torch.tensor([next(said)])
    assert net.answer(T.batch(d, slice(0, 1)), space, budget=4) == (None, 4)


def test_it_stops_when_thinking_on_did_not_make_it_surer(made):
    num, space, d, _t = made
    net = net_of(num).eval()
    net.sure = lambda m: torch.tensor([[-1.0, 5.0]])
    nodes, steps = net.answer(T.batch(d, slice(0, 1)), space, budget=50)
    assert nodes is not None and steps == AHEAD


def test_it_can_learn_a_few_talks(made):
    num, space, d, _t = made
    net, b = net_of(num), T.batch(d)
    opt, seen = torch.optim.Adam(net.parameters(), lr=3e-3), []
    for k in range(240):
        loss, right, _m = net.learn(b, space, 4)
        opt.zero_grad(), loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(), seen.append(float(loss.detach()))
    assert seen[-1] < 0.25 * seen[0]


def test_it_works_with_numbers_of_half_the_size(made):
    """As on a GPU, where they are."""
    num, space, d, _t = made
    net, b = net_of(num), T.batch(d)
    net.half = torch.float16
    loss, _r, _m = net.learn(b, space, 2, on=2)
    (loss * 128).backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())


def test_what_it_did_not_write_down_it_cannot_say(made):
    """Speaking from its thoughts alone, the conversation makes no difference but through them."""
    num, space, d, _t = made
    net, b = net_of(num).eval(), T.batch(d)
    begun = net.begin(b, space)
    m = net.step(b, begun, None)
    one = net.reply(b, begun, m)
    other = replace(begun, keys=begun.keys.flip(0), kept=[tuple(x.flip(0) for x in k) for k in begun.kept])
    assert torch.allclose(one["kind"], net.reply(b, other, m)["kind"], atol=1e-6)


@pytest.mark.parametrize("hands", [1, 3])
def test_looking_twice_changes_nothing_and_a_thought_does(made, hands):
    num, space, d, _t = made
    net, b = net_of(num, hands=hands).eval(), T.batch(d)
    begun = net.begin(b, space)
    m = net.look(b, begun, net.step(b, begun, None))
    assert net.look(b, begun, m) is m and m.states.shape[1] == hands
    more = net.look(b, begun, net.step(b, begun, m))
    assert more.states.shape[1] == 2 * hands and torch.equal(more.states[:, :hands], m.states) and not torch.allclose(more.me, m.me, atol=1e-4)


@pytest.fixture(scope="module")
def direct(made):
    """Without a row for every dimension: (net, space, batch)"""
    num, _space, d, _t = made
    kind, rows, wide = T.kinds_of(num.usvs.axes)
    space = Space.of(num.points, np.ones(len(num.usvs.axes), dtype=np.float32), ~np.array(num.names_only), kind=kind)

    def make(read):
        net = net_of(num, hands=2, rows=rows, kinds=int(kind.max()) + 1, wide=wide, read=read).eval()
        torch.nn.init.normal_(net.out, std=0.01)
        return net
    return num, space, T.batch(d), make


def test_without_a_table_a_free_point_is_still_what_the_dimensions_say(direct):
    num, space, b, make = direct
    net = make("all")
    begun = net.begin(b, space)
    m = net.step(b, begun, net.step(b, begun, None))
    far, _own = net.far(m.of, m.free, b, space, begun.seen_out, torch.arange(len(num.points)))
    for k in range(m.of.shape[1]):
        p = net.point_of(dict(free=m.free[0, k], of=m.of[0, k]), b, num.points)
        q = num.points[int(b.row[0, 1])]
        want = sum((p.get(a, 0.0) - q.get(a, 0.0)) ** 2 for a in {*p, *q})
        assert abs(want - float(far[0, k, int(b.row[0, 1])])) < 0.05 * want + 0.02
    assert net.point.numel() + net.out.numel() < 0.01 * 2 * 48 * len(num.usvs.axes)


@pytest.mark.parametrize("read, sees_below", [("own", True), ("down", False)])
def test_a_statement_read_by_itself_is_the_same_whatever_else_is_said(direct, read, sees_below):
    _num, space, b, make = direct
    net = make(read)
    one = net.begin(b, space).keys
    c = replace(b, row=b.row.clone(), mix=b.mix.clone())
    last = b.turn == b.turn.max(1, keepdim=True).values
    leaf = last & ~torch.stack([torch.isin(torch.arange(b.up.shape[1]), u) for u in b.up])            # change what hangs lowest in the last statement
    c.row[leaf], c.mix[leaf] = 1, 1
    two = net.begin(c, space).keys
    told = (b.turn >= 0) & ~last
    assert torch.allclose(one[told], two[told], atol=1e-5)
    top = last & (b.up < 0) & ~leaf
    assert torch.allclose(one[top], two[top], atol=1e-5) != sees_below


def test_a_reply_hangs_together_by_its_own_links_only(made):
    """In one batch each conversation comes out as it does alone."""
    num, space, d, _t = made
    net, b = net_of(num).eval(), T.batch(d)
    begun = net.begin(b, space)
    every = net.reply(b, begun, net.step(b, begun, None))["kind"]
    for i in range(3):
        one = T.batch(d, slice(i, i + 1))
        g = net.begin(one, space)
        assert torch.allclose(net.reply(one, g, net.step(one, g, None))["kind"][0], every[i], atol=1e-4)


def test_opposites_do_not_make_a_number_that_is_none():
    from naomi.thinker import LINKS, See
    torch.manual_seed(0)
    see = See(16, 2, 0.0)
    links = torch.zeros(1, len(LINKS), 2, 2)
    links[0, 9] = torch.tensor([[0.0, -1.0], [-1.0, 0.0]])
    assert torch.isfinite(see(torch.randn(1, 2, 16), links, torch.ones(1, 2, 2, dtype=torch.bool))[0]).all()


def test_from_a_thought_it_gets_to_what_is_like_it(direct):
    _num, space, b, make = direct
    net = make("down")
    with torch.no_grad():
        begun = net.begin(b, space)
        m = net.step(b, begun, None)
        m.of[:] = 0.0
        m.of[:, 0, 1] = 1.0                      # a thought of the second word only
        m.reach = torch.einsum("bkm,blmn->bkln", m.of, begun.links)
        assert torch.allclose(m.reach[:, 0], begun.links[:, :, 1], atol=1e-6)
        net.along.weight[:], net.along.bias[:] = 0.0, 0.0
        before = net.step(b, begun, replace(m, me=None)).of[:, -1]
        net.along.bias[9] = 50.0                 # along "close" in meaning
        after = net.step(b, begun, replace(m, me=None)).of[:, -1]
    like = (begun.links[:, 9, 1] > 0.99) & (b.row > 0)
    known = like.any(1)                         # a word without a meaning is like nothing
    assert known.any() and ((after * like).sum(1) > (before * like).sum(1))[known].all()


def test_without_a_table_it_can_learn_a_few_talks(direct):
    _num, space, b, make = direct
    net, seen = make("down").train(), []
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(240):
        loss, _right, _m = net.learn(b, space, 4)
        opt.zero_grad(), loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(), seen.append(float(loss.detach()))
    assert seen[-1] < 0.25 * seen[0]
