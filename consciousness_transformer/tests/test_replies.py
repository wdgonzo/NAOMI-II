"""Whole replies: the way that is shown is allowed and builds just the right one, a reply that is nearly right is not right, and the mind can learn to put in and to take away."""
import copy
import gzip
import pickle
import random

import pytest
import torch

import replies as R
import train_builder as T
from naomi.builder import ADD, DONE, DROP, FILL, JUMP, OPEN, SAY, TAKE, TOP, WORK, Builder, act, begin, may, tree
from worlds import N, P, S, Talk


def talks():
    """Pairs that need every sort of mending: exchanged, put in, taken away, a second sentence."""
    A, x, p, q = P("Anna", "she", "she"), N("lamp", "thing"), N("garden", "place"), N("barn", "place")
    at = lambda f, **k: S(f, tuple(sorted(k.items())))
    is_in = lambda r: at("{A} is in the {p}.", A=A, p=r)
    ask = at("Is {A} in the {p}?", A=A, p=p)
    return [(Talk([is_in(p)], ask, at("Yes, {A.s} is in the {p}.", A=A, p=p), "in"), Talk([is_in(q)], ask, at("No, {A.s} is in the {p}.", A=A, p=q), "in")),
            (Talk([is_in(p)], at("Who has the {x}?", x=x), at("I don't know."), "who"), Talk([at("{A} has the {x}.", A=A, x=x)], at("Who has the {x}?", x=x), at("{A} has the {x}.", A=A, x=x), "who")),
            (Talk([is_in(p)], at("Does {A} have the {x}?", A=A, x=x), at("I don't know. You only said that {A.s} is in the {p}.", A=A, p=p), "two"), Talk([is_in(p)], at("Where is {A}?", A=A), at("{A.s} is in the {p}.", A=A, p=p), "two"))]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    path, sets = tmp_path_factory.mktemp("r") / "p.gz", {"train": talks(), "new words": talks()}
    keep = R.drawn_from
    R.drawn_from = lambda *_a: sets
    try:
        R.pack(str(path), 3, 3, "", "", 1, least=1)
    finally:
        R.drawn_from = keep
    pack = pickle.load(gzip.open(path))
    c = T.Course(str(path), False, "cpu")
    kind, rows, wide = T.kinds_of(pack["axes"])
    torch.manual_seed(0)
    net = Builder(rows, wide, int(kind.max()) + 1, width=32)
    b = T.heard(c.train, slice(None))
    with torch.no_grad():
        return pack, c, net, b, net.remember(b, c.space)


def test_what_is_shown_is_allowed_and_ends_in_the_right_reply(made):
    _p, c, _n, b, m = made
    d = c.train
    desks, end = T.shown(m, d["deed"].long(), d["to"].long())
    for t, x in enumerate(desks):
        deed = d["deed"][:, t].long()
        assert may(m, x).gather(1, deed.clamp(min=0)[:, None])[deed >= 0].all()
    assert T.ended_well(m, end, b, d, slice(None))[0].all()
    assert {ADD, DROP} <= set(d["deed"].flatten().tolist())
    words = c.pack["tests"]["new words"]["words"]
    assert sorted(T.drawn(m, end.pick(slice(1, 2)), words[1]).lower().replace("(", " ").replace(")", " ").split()) == sorted("no she is in the barn".split())
    assert len(T.drawn(m, end.pick(slice(4, 5)), words[4]).split(" said")) == 2                             # two sentences


def test_nearly_right_is_not_right(made):
    _p, c, _n, b, m = made
    d, n = c.train, len(b.row)
    desks, end = T.shown(m, d["deed"].long(), d["to"].long())
    goal = tree(m, end)
    assert len({tuple(x) for x in goal.tolist()}) == 6                                                      # "she is in the garden" and "Yes, she is ..." differ; no two different replies are the same
    for i in range(n):
        real = torch.nonzero(end.how[i] >= 0)[:, 0].tolist()
        for k in real:
            for change in ("of", "rel", "how"):
                x = end.pick(slice(None))
                x = copy.deepcopy(x)
                if change == "of":
                    x.of[i, k] = next(j for j in range(m.says.shape[1]) if m.says[i, j] not in (-1, m.says[i, end.of[i, k]]))
                elif change == "rel":
                    x.rel[i, k] = x.rel[i, k] % 12 + 1
                else:
                    x.how[i, k] = -1
                assert not (tree(m, x)[i] == goal[i]).all()
    order = torch.arange(end.of.shape[1])
    order[1], order[2] = 2, 1                                                                               # which of them was written first is all the same
    x = copy.deepcopy(end)
    x.of, x.rel, x.how, x.up = end.of[:, order], end.rel[:, order], end.how[:, order], end.up[:, order]
    x.up = torch.where(x.up == 1, 2, torch.where(x.up == 2, 1, x.up))
    assert torch.equal(tree(m, x), goal)
    assert not T.ended_well(m, desks[-1], b, d, slice(None))[0][d["deed"][:, len(desks) - 1] == SAY].any()  # not said yet


def test_putting_in_and_taking_away(made):
    _p, _c, _n, b, m = made
    n = len(b.row)
    do = lambda x, deed, to=-1: act(m, x, torch.full((n,), deed), torch.full((n,), to))
    x = do(do(do(begin(m), WORK, 0), JUMP, 1), ADD, 2)
    assert (x.hand == 1).all() and (x.up[:, 1] == 0).all() and (x.rel[:, 1] == 2).all() and (x.how[:, 1] == OPEN).all() and (x.at == 1).all()
    y = do(do(do(x, FILL), DONE), ADD, TOP)                                                                  # another sentence
    assert (y.up[:, 2] == -1).all() and (y.hand == 2).all() and (y.at == m.start).all() and (y.been.sum(1) == 1).all()
    z = do(do(do(y, DONE), WORK, 0), DROP)                                                                   # and all that hung below it
    assert ((z.how >= 0).sum(1) == 1).all() and (z.how[:, 2] == OPEN).all() and (z.hand == -1).all()
    e = do(do(z, WORK, 2), DROP)
    ok = may(m, e)
    assert not ok[:, WORK].any() and not ok[:, SAY].any() and ok[:, ADD].all()                               # nothing left: only to begin anew
    for _ in range(m.up.shape[1] + 3):                                                                       # a draft is as large as it has to be
        e = do(do(e, ADD, TOP), DONE)
    assert ((e.how >= 0).sum(1) == m.up.shape[1] + 3).all()


def test_it_learns_to_put_in_and_to_take_away(made):
    _p, c, net, b, m = made
    n, d = copy.deepcopy(net).train(), c.train
    deed, to = d["deed"].long(), d["to"].long()
    at, gen, opt, losses = torch.nonzero(deed >= 0), torch.Generator().manual_seed(0), torch.optim.AdamW(n.parameters(), lr=3e-3), []
    for _ in range(12):
        m2 = n.remember(b, c.space)
        desks, _e = T.shown(m2, deed, to)
        i, t = at[torch.randint(len(at), (96,), generator=gen)].T
        loss = -n.of_deed(n.look(T.pick(m2, i), T.join(desks, (t, i))), deed[i, t], to[i, t]).mean()
        opt.zero_grad()
        loss.backward()
        assert n.new.weight.grad.abs().sum() > 0 and n.as_.weight.grad.abs().sum() > 0 and all(torch.isfinite(p.grad).all() for p in n.parameters() if p.grad is not None)
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.8 * losses[0]
    end, took, _s = n.eval().go(m, 40, torch.Generator().manual_seed(1))                                     # trying things out breaks nothing
    assert int(took.max()) <= 40


def test_ways_are_right_for_all_kinds_of_talks():
    """``Replies.finish`` checks every way against the reply; here that it finds one for all kinds."""
    sets = {"train": R.drawn_from(24, 1)["train"]}
    _make, out, left = R.numbered(sets, R.trees_of(sets, "", 1), least=1)
    assert left["train"][1] == 0 and len(out["train"]) >= 22
