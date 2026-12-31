"""Which link to follow (naomi.follow): only what goes out from where it stands is open to it, it can learn to go two steps and stop, and what it took is read as a statement"""
import torch

from naomi.clause import PARTS, SLOTS
from naomi.facts import Facts
from naomi.follow import Follow, Links, told
from naomi.folding import turns
from naomi.mind import REL_ID

Q, K, V = 24, 4, 40
UP, OTHER = 1, 2
S, O, P = (REL_ID[x] for x in ("SUBJECT", "OBJECT", "PREPOSITION"))


def world(seed=0):
    """Things 0-19, each of a sort (20-29), each sort of one of two kinds (30, 31); beside that links that lead astray"""
    g = torch.Generator().manual_seed(seed)
    links = [(i, UP, 20 + i % 10) for i in range(20)] + [(20 + i, UP, 30 + i % 2) for i in range(10)] + [(i, OTHER, (i + 7) % 20) for i in range(20)]
    return Facts(links, V), torch.nn.functional.normalize(torch.randn(V, Q, generator=g), dim=1)


def test_only_what_goes_out_from_where_it_stands_is_seen():
    f, _p = world()
    links, stand = Links(f, "cpu"), torch.tensor([[3, -1], [25, 7]])
    b, frm, kind, to = links.every(stand)
    assert {(x, y, z) for n, x, y, z in zip(b.tolist(), frm.tolist(), kind.tolist(), to.tolist()) if n == 1} == {(m, k, t) for m in (25, 7) for k, t in f.of(m)}
    m, kind, to, some = links.some(stand, 50)
    assert some.all() and all((k, t) in f.of(x) for x, k, t in zip(m.flatten().tolist(), kind.flatten().tolist(), to.flatten().tolist()))


def test_it_learns_to_go_two_steps_and_to_stop():
    torch.manual_seed(0)
    f, points = world()
    links, net = Links(f, "cpu"), Follow(Q + K, K, 2, wide=8)
    way = torch.full((21, 3, 3), -1)
    for i in range(20):                                         # the last asks for nothing
        way[i, 0], way[i, 1] = torch.tensor([i, UP, 20 + i % 10]), torch.tensor([20 + i % 10, UP, 30 + i % 2])
    stand, mind = torch.arange(21)[:, None].clamp(max=19), torch.zeros(21, 8)
    mind[20] = 1.0
    asked = torch.zeros(21, SLOTS, Q)
    asked[:, S] = points[stand[:, 0]]
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(150):
        opt.zero_grad()
        loss, _hit = net.loss(mind, asked, stand, way, links, points, 16)
        loss.backward()
        opt.step()
    got = net.go(mind, asked, stand, links, points)
    assert (got[:20, :2] == way[:20, :2]).all() and (got[:, 2:] == -1).all() and (got[20] == -1).all()


def test_what_it_took_is_a_statement_like_any_other():
    _f, points = world()
    turn, is_ = turns(Q + K), torch.zeros(Q + K)
    is_[0] = 1.0
    says = {UP: (is_, S, O, -1, P), OTHER: (is_, S, O, 39, P)}
    x = told(torch.tensor([[[1, UP, 21], [21, -UP, 1]], [[2, OTHER, 9], [-1, -1, -1]]]), says, points, turn, K)
    assert x.shape == (2, 2, SLOTS, PARTS, Q + K) and torch.equal(x[0, 0], x[0, 1]) and (x[1, 1] == 0).all()       # the way back says the same
    assert torch.equal(x[0, 0, S, 0, K:], points[1]) and torch.equal(x[0, 0, O, 0, K:], points[21])
    assert torch.equal(x[1, 0, S, 0, K:], points[39]) and torch.allclose((x[1, 0, S, 1] @ turn[P].T)[K:], points[2], atol=1e-5)


def test_it_may_go_to_what_is_asked_about():
    """"Is a hawk a bird?": both are in the question, and the way ends at one of them"""
    f, points = Facts([(0, UP, 1)], V), world()[1]
    net = Follow(Q + K, K, 2, wide=8)
    torch.nn.init.constant_(net.stop[-1].bias, -99.0)
    got = net.go(torch.zeros(1, 8), torch.zeros(1, SLOTS, Q), torch.tensor([[0, 1]]), Links(f, "cpu"), points, most=1)
    assert got[0, 0].tolist() in ([0, UP, 1], [1, -UP, 0])


def test_it_does_not_go_back_to_where_it_stood():
    f, points = Facts([(0, OTHER, 1), (1, OTHER, 0)], V), world()[1]
    net = Follow(Q + K, K, 2, wide=8)
    torch.nn.init.constant_(net.stop[-1].bias, -99.0)
    got = net.go(torch.zeros(1, 8), torch.zeros(1, SLOTS, Q), torch.tensor([[0]]), Links(f, "cpu"), points)
    assert got[0].tolist() == [[0, OTHER, 1]]
