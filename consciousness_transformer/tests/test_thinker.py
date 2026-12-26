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
