"""The mind that builds a draft: the deeds that are shown build the right one, everything it goes by is on the desk, and it can tell what it has to tell apart."""
import copy

import numpy as np
import pytest
import torch

import steps as P
import train_builder as T
from naomi.builder import DEEDS, DONE, FILL, JUMP, SAY, TAKE, WORK, Builder, act, begin, may
from naomi.thinker import Space
from train_thinker import kinds_of


@pytest.fixture(scope="module")
def made():
    told, sets = P.Told(), P.make(28, 56, seed=3)
    pairs = [x for ps in sets.values() for x in ps]
    got = [told(t) for *_x, p in pairs for t in p]
    num, most = told.num, max(len(g["deeds"]) for g in got)
    d = P.together([{f: v for f, v in g.items() if f not in ("way", "side", "deeds", "slot")} for g in got])
    d.update({f: np.array([[x[i] for x in g["deeds"]] + [-1] * (most - len(g["deeds"])) for g in got]) for i, f in enumerate(("deed", "to"))}, slot=np.array([g["slot"][0] for g in got]))
    kind, rows, wide = kinds_of(num.usvs.axes)
    space = Space.of(num.points, np.ones(len(rows), dtype=np.float32), ~np.array(num.names_only), kind=kind)
    torch.manual_seed(0)
    net, d = Builder(rows, wide, int(kind.max()) + 1, width=32), {k: torch.from_numpy(v) for k, v in d.items()}
    b = T.heard(d, slice(None))
    with torch.no_grad():
        m = net.remember(b, space)
    return pairs, d, space, net, b, m


def test_the_deeds_that_are_shown_are_allowed_and_build_the_right_draft(made):
    _p, d, _s, _n, b, m = made
    desks, end = T.shown(m, d["deed"], d["to"])
    for t, x in enumerate(desks):
        deed = d["deed"][:, t]
        assert may(m, x).gather(1, deed.clamp(min=0)[:, None])[deed >= 0].all()
    right, said = T.rightly(m, end, b, d["slot"])
    assert right.all() and said.all()


def test_a_wrong_or_unsaid_draft_is_not_right(made):
    _p, d, _s, _n, b, m = made
    desks, _end = T.shown(m, d["deed"], d["to"])
    assert not T.rightly(m, desks[-1], b, d["slot"])[0][d["deed"][:, len(desks) - 1] == SAY].any()          # one deed before the last
    other = act(m, act(m, act(m, begin(m), torch.full((len(b.row),), WORK), torch.zeros(len(b.row), dtype=torch.long)), torch.full((len(b.row),), TAKE), torch.full((len(b.row),), -1)), torch.full((len(b.row),), DONE), torch.full((len(b.row),), -1))
    other = act(m, other, torch.full((len(b.row),), SAY), torch.full((len(b.row),), -1))
    assert other.said.all() and not T.rightly(m, other, b, d["slot"])[0].any()                               # the question given back


def test_a_piece_can_be_done_again(made):
    _p, _d, _s, _n, b, m = made
    n = len(b.row)
    do = (lambda x, deed, to=-1: act(m, x, torch.full((n,), deed), torch.full((n,), to) if isinstance(to, int) else to))
    x = do(do(do(do(begin(m), WORK, 0), JUMP, 1), FILL), DONE)
    y = do(do(do(do(x, WORK, 0), JUMP, 2), FILL), DONE)
    assert (x.of[:, 0] == 1).all() and (y.of[:, 0] == 2).all() and ((y.how >= 0).sum(1) == 1).all()


def test_the_draft_grows_as_far_as_it_has_to(made):
    _p, _d, _s, _n, b, m = made
    n = len(b.row)
    x = begin(m)
    for _ in range(6):                                                          # the whole question put into its own last leaf, again and again
        leaf = (x.how >= 0).long().cumsum(1).argmax(1)
        x = act(m, act(m, act(m, x, torch.full((n,), WORK), leaf), torch.full((n,), TAKE), torch.full((n,), -1)), torch.full((n,), DONE), torch.full((n,), -1))
    size = m.below[torch.arange(n), m.start].sum(1)
    assert ((x.how >= 0).sum(1) >= size).all() and (x.of.max(1).values < b.row.shape[1]).all()


def test_all_that_it_goes_by_is_on_the_desk(made):
    """The same desk among others, or alone, is dealt with in the same way."""
    _p, d, space, net, b, m = made
    desks, _end = T.shown(m, d["deed"], d["to"])
    i = torch.tensor([5])
    alone = T.heard(d, i)
    with torch.no_grad():
        m1 = net.eval().remember(alone, space)
        one, all_ = T.shown(m1, d["deed"][i], d["to"][i])[0][6], desks[6]
        a, c = net.look(m1, one), net.look(m, all_)
    assert torch.allclose(a[0][0].exp(), c[0][5].exp(), atol=1e-4) and torch.allclose(a[2][0].exp(), c[2][5, :a[2].shape[1]].exp(), atol=1e-4)


def test_what_needs_different_deeds_looks_different(made):
    _p, d, _s, net, _b, m = made
    seen, got = {}, {}
    hook = net.all.register_forward_hook(lambda _m, x, _y: got.__setitem__("g", x[0]))
    with torch.no_grad():
        for t, x in enumerate(T.shown(m, d["deed"], d["to"])[0]):
            net.look(m, x)
            for g, deed in zip(got["g"], d["deed"][:, t].tolist()):
                if deed >= 0:
                    seen.setdefault(tuple((g * 1e4).round().int().tolist()), set()).add(deed)
    hook.remove()
    assert all(len(x) == 1 for x in seen.values())


def test_it_learns_from_what_is_shown_and_time_up_is_no_answer(made):
    _p, d, space, net, b, m = made
    n = copy.deepcopy(net).train()
    opt, losses, gen = torch.optim.AdamW(n.parameters(), lr=3e-3), [], torch.Generator().manual_seed(0)
    at = torch.nonzero(d["deed"] >= 0)
    for _ in range(12):
        m2 = n.remember(b, space)
        desks, _end = T.shown(m2, d["deed"], d["to"])
        i, t = at[torch.randint(len(at), (96,), generator=gen)].T
        loss = -n.of_deed(n.look(T.pick(m2, i), T.join(desks, (t, i))), d["deed"][i, t], d["to"][i, t]).mean()
        opt.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in n.parameters() if p.grad is not None)
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.8 * losses[0]
    end, took, _s = net.go(m, 2)
    assert not T.rightly(m, end, b, d["slot"])[0].any() and int(took.max()) <= 2


def test_opposed_and_left_open_follow_from_usvs():
    assert P.common("big", "small") < -0.1 and P.common("big", "little") < -0.1 and P.common("big", "large") > 0.9 and abs(P.common("big", "wet")) < 0.1
