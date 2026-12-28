"""The builder that is given the meanings number by number: it gets them as they are, what it compares by and what it seeks can be learned, and nothing else about it changed."""
import numpy as np
import pytest
import torch

import steps as P
import train_builder as T
from naomi.builder import DONE, JUMP, WORK
from naomi.direct import Direct, direct_space
from naomi.thinker import Space
from train_thinker import kinds_of


@pytest.fixture(scope="module")
def made():
    told, sets = P.Told(), P.make(14, 14, seed=5)
    got = [told(t) for ps in sets.values() for *_x, p in ps for t in p]
    num, most = told.num, max(len(g["deeds"]) for g in got)
    d = P.together([{f: v for f, v in g.items() if f not in ("way", "side", "deeds", "slot")} for g in got])
    d.update({f: np.array([[x[i] for x in g["deeds"]] + [-1] * (most - len(g["deeds"])) for g in got]) for i, f in enumerate(("deed", "to"))}, slot=np.array([g["slot"][0] for g in got]))
    kind, rows, _wide = kinds_of(num.usvs.axes)
    rng, n = np.random.default_rng(0), len(num.points)          # any numbers will do here: what they say is no matter of this file
    place = torch.from_numpy(rng.normal(size=(n, 24)).astype(np.float32))
    place[0] = 0
    near = torch.nn.functional.normalize(place, dim=-1)
    s = direct_space(Space.of(num.points, np.ones(len(rows), dtype=np.float32), ~np.array(num.names_only), kind=kind), place, near, (near @ near.T).clamp(min=0))
    d = {k: torch.from_numpy(v) for k, v in d.items()}
    torch.manual_seed(0)
    return d, s, T.heard(d, slice(None)), place, near


def test_as_wide_as_a_meaning_it_takes_the_numbers_as_they_are(made):
    _d, s, b, place, _near = made
    net = Direct(24, width=24)
    assert torch.allclose(net.meaning(b, s), place[b.mix].half().float()) and not any(k.startswith("take_in") for k in net.state_dict())


@pytest.mark.parametrize("width,inner", [(32, 0), (24, 10)])
def test_it_does_what_is_shown_and_all_of_it_learns(made, width, inner):
    d, s, b, *_ = made
    net = Direct(24, width, inner)
    m = net.remember(b, s)
    desks, end = T.shown(m, d["deed"], d["to"])
    assert T.rightly(m, end, b, d["slot"])[0].all()
    t, i = [x.flatten() for x in torch.meshgrid(torch.arange(3, len(desks)), torch.arange(len(b.row)), indexing="ij")]
    ok = d["deed"][i, t] >= 0
    t, i = t[ok], i[ok]
    loss = -net.of_deed(net.look(T.pick(m, i), T.join(desks, (t, i))), d["deed"][i, t], d["to"][i, t]).mean()
    loss.backward()
    assert torch.isfinite(loss)
    shares = ("under.bias", "which.bias")          # the same is added to all that is chosen among: it changes no share, and so learns nothing; "new": the puzzles put nothing in (test_replies.py does)
    still = [k for k, p in net.named_parameters() if k not in shares and not k.startswith("new.") and (p.grad is None or not p.grad.abs().sum() > 0)]
    assert not still, still


def test_the_point_that_it_makes_can_pull_it_anywhere(made):
    """Held against memory, a point like one node picks that node: jumping by meaning, with no link."""
    d, s, b, _place, near = made
    net = Direct(24, width=32).eval()
    with torch.no_grad():
        m = net.remember(b, s)
        desks, _e = T.shown(m, d["deed"], d["to"])
        t = next(t for t in range(len(desks)) if d["deed"][0, t] == WORK and d["deed"][0, t + 1] == JUMP)
        desk, goal = desks[t + 1], int(d["to"][0, t + 1])
        if goal < 0 or b.mix[0, goal] == 0 or b.who[0, goal] >= 0:
            pytest.skip("this one starts from a name")
        net.add.bias.copy_(1e4 * near[b.mix[0, goal]]), net.sharp.fill_(4.0)
        best = int(net.look(m, desk)[2][0].argmax())
    assert b.mix[0, best] == b.mix[0, goal]


def test_two_that_stand_on_two_sides_of_one_number_clash(made):
    _d, s, *_ = made
    place = torch.zeros(3, 5)
    place[1, 2], place[2, 2] = 3.0, -3.0
    near = torch.nn.functional.normalize(place, dim=-1)
    s2 = direct_space(Space(*[torch.zeros(1)] * 5, torch.zeros(3, 3), torch.zeros(3, 3), torch.zeros(1)), place, near, torch.zeros(3, 3))
    assert s2.alike[1, 2, 0] < -0.9 and s2.alike[1, 1, 1] > 0.9 and s2.close[1, 2] < -0.9
