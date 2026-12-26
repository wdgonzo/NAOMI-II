"""The mind that writes: its free points are what it says they are, it cannot see ahead, and it can learn."""
import random

import numpy as np
import pytest
import torch

import train_thinker as T
from naomi.thinker import Batch, Space, Thinker
from talks import Maker
from naomi.trees import TAGS


@pytest.fixture(scope="module")
def made():
    m, rng, num = Maker(), random.Random(0), T.Numbers()
    talks = [t for _ in range(4) for t in m.pair(rng)]
    got = [num.talk([T.read(s) for s in (*t.said, t.asked)], T.read(t.reply)) for t in talks]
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
    m, _r = net.step(b, begun, None)
    m, _r = net.step(b, begun, m)
    far, own = net.far(m.of, m.free, b, space, begun[1])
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
    torch.nn.init.zeros_(net.ready.weight), torch.nn.init.constant_(net.ready.bias, -5.0)
    assert net.answer(T.batch(d, slice(0, 1)), space, budget=3) == (None, 3)


def test_it_can_learn_a_few_talks(made):
    num, space, d, _t = made
    net, b = net_of(num), T.batch(d)
    opt, seen = torch.optim.Adam(net.parameters(), lr=3e-3), []
    for k in range(100):
        loss, right, _m = net.learn(b, space, 2)
        opt.zero_grad(), loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(), seen.append(float(loss.detach()))
    assert seen[-1] < 0.25 * seen[0]


def test_it_works_with_numbers_of_half_the_size(made):
    """As on a GPU, where they are."""
    num, space, d, _t = made
    net, b = net_of(num), T.batch(d)
    net.half = torch.float16
    loss, _r, _m = net.learn(b, space, 3)
    (loss * 128).backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
