"""The step puzzles are true and can be walked; the walker goes only along what is there, keeps nothing to itself, and learns."""
import random

import numpy as np
import pytest
import torch

import steps as P
import train_walker as W
from naomi.thinker import Space
from naomi.walker import Walker
from train_thinker import kinds_of


@pytest.fixture(scope="module")
def made():
    told, sets = P.Told(), P.make(28, 56)
    pairs = [x for ps in sets.values() for x in ps]
    got = [told(t) for *_x, p in pairs for t in p]
    num, steps = told.num, max(len(g["way"]) for g in got)
    d = P.together([{f: v for f, v in g.items() if f not in (*W.FIELDS, "deeds", "slot")} for g in got])
    d.update({f: np.array([g[f] + [-1] * (steps - len(g[f])) for g in got]) for f in W.FIELDS})
    kind, rows, wide = kinds_of(num.usvs.axes)
    space = Space.of(num.points, np.ones(len(rows), dtype=np.float32), ~np.array(num.names_only), kind=kind)
    torch.manual_seed(0)
    return told, pairs, {k: torch.from_numpy(v) for k, v in d.items()}, space, Walker(rows, wide, int(kind.max()) + 1, width=32)


def solved(t) -> str:
    """The answer worked out from the sentences alone, the last word on every thing being what holds."""
    asked = t["asked"][1]
    if "s" in asked:
        is_, = [s["s"] for _f, s in t["told"] if "s" in s and s["x"] == asked["x"]]
        c = P.common(is_, asked["s"])
        return "yes" if c > 0.9 else "no" if c < -0.1 else "unknown"
    if "x" in asked:
        where, owner, like = {}, {}, {}
        for _f, s in t["told"]:
            x = (s["x"], s.get("c"))
            like.setdefault(s["x"], set()).add(s.get("c"))
            (where if "y" in s else owner)[x] = s.get("y", s.get("A"))
            (owner if "y" in s else where).pop(x, None)
        if asked["x"] not in like:
            x, = [w for w in like if P.kind_of(w, asked["x"])]          # just one thing in the story is of that kind
        else:
            x = asked["x"]
        x = (x, asked.get("c"))
        while x in where:
            x = (where[x], None)
        return owner.get(x, "unknown")
    if "m" in asked:
        below, seen = [asked["A"]], set()
        while below:
            a = below.pop()
            if a not in seen:
                seen.add(a)
                below += [s["B"] for _f, s in t["told"] if s["A"] == a]
        return "yes" if asked["B"] in seen else "no"
    who = asked["A"]
    for i in reversed(range(sum(k[0] == "r" for k in asked))):
        who, = [s["A"] for _f, s in t["told"] if s["r"] == asked[f"r{i}"] and s["B"] == who]
    return who


def test_the_answers_are_true_and_differ_within_a_pair():
    for ps in P.make(400, 400, seed=5).values():
        for kind, _k, p in ps:
            assert [solved(t) for t in p] == [t["answer"] for t in p], kind
            assert p[0]["answer"] != p[1]["answer"] and len(p[0]["told"]) == len(p[1]["told"])


def test_no_word_of_the_test_is_met_in_training():
    sets = P.make(400, 400)
    words = {k: {w for _k, _n, p in ps for t in p for s in (*t["told"], t["asked"]) for w in s[1].values()} for k, ps in sets.items()}
    assert not words["train"] & (words["1 to 3 steps"] | words["4 to 6 steps"])


def test_words_in_place_of_others_are_read_as_the_encoder_reads_them(made):
    """Where the encoder takes every word for what it is (it does not always know a rarer name for one), it reads what the puzzle takes it to read."""
    from naomi.tree import walk
    told, pairs, _d, _s, _n = made
    rng, n = random.Random(0), 0
    for s in rng.sample([s for *_x, p in pairs for t in p for s in (*t["told"], t["asked"])], 40):
        tree, = P.read(P.text_of(s))
        got, want = [x for x, _d2, _p in walk(tree.root)], told.frames(s)
        if len(got) == len(want) and all((x.pos, x.rel) == (y[0].pos, y[0].rel) for x, y in zip(got, told.frames.read(s[0], s[1].get("m", "")))):
            n += 1
            assert [told.num.point(x) for x in got] == [r for r, *_x in want]
    assert n >= 20


def test_the_way_leads_there_along_what_is_there(made):
    _t, _p, d, space, net = made
    b, way = W.heard(d, torch.nonzero(d["way"][:, 1] >= 0)[:, 0])           # from "animal" to "dog" no link leads
    g = net.ground(b, space)
    assert torch.allclose(g.start.gather(1, way[:, 0, :1]), torch.ones(len(way), 1))
    link = g.ways.amax(1)
    for h in range(2):
        a, c = way[:, h, :-1], way[:, h, 1:]
        go = link.gather(1, a.clamp(min=0)[..., None].expand(-1, -1, link.shape[-1])).gather(-1, c.clamp(min=0)[..., None])[..., 0]
        assert (go[c >= 0] > 0.99).all()
    end = way[:, 0].gather(1, (way[:, 0] >= 0).sum(1, keepdim=True) - 1)
    assert Walker.rightly(b).gather(1, end).all()


def test_it_goes_nowhere_but_along_a_way(made):
    _t, _p, d, space, net = made
    b, _w = W.heard(d, slice(0, 8))
    g = net.ground(b, space)
    p, last, been = net.begin(g)
    new, _logs = net.step(g, p, net._state(g, p, last, been))
    out = torch.einsum("bhx,blxy->bhy", p, g.ways) <= 0
    assert new[out].max() < 1e-6 and torch.allclose(new.sum(-1), torch.ones(8, 2))


def test_what_was_said_in_another_talk_changes_nothing(made):
    _t, _p, d, space, net = made
    net.eval()
    one, many = (torch.stack(net.walk(net.ground(W.heard(d, ids)[0], space), 6).at, 1) for ids in (slice(3, 4), slice(0, 8)))
    n = one.shape[-1]
    assert torch.allclose(one[0].exp(), many[3, ..., :n].exp(), atol=1e-4) and many[3, ..., n:].exp().sum() < 1e-6


def test_without_an_end_there_is_no_answer(made):
    _t, _p, d, space, net = made
    b, _w = W.heard(d, slice(0, 4))
    net.stopping = lambda *_a: torch.full((4,), -50.0)
    right, took, _way, _says = net.answers(b, space, budget=5)
    del net.stopping
    assert not right.any() and (took == -1).all()


def test_not_to_stop_is_no_answer_while_learning_either(made):
    import copy
    _t, _p, d, space, net = made
    b, _w = W.heard(d, slice(0, 4))
    n = copy.deepcopy(net)
    n.stopping = lambda _s: torch.full((4,), -50.0)
    assert float(n.learn(b, space, 5)[0]) > 40


def test_it_learns_with_and_without_being_shown(made):
    import copy
    _t, _p, d, space, net = made
    b, way = W.heard(d, slice(0, 8))
    for shown in (1.0, 0.0):
        n = copy.deepcopy(net).train()
        opt, losses = torch.optim.AdamW(n.parameters(), lr=3e-3), []
        for _ in range(12):
            loss, _m = n.learn(b, space, 12, way, shown)
            opt.zero_grad()
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in n.parameters() if p.grad is not None)
            opt.step()
            losses.append(float(loss))
        assert losses[-1] < 0.9 * losses[0]
