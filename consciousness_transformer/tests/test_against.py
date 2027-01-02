"""How two things are set against each other: what they share, how they clash, and what turns a thing over"""
import torch

from naomi.clause import PARTS, SLOTS, ClauseNet, alike


def test_an_opposite_is_told_from_a_synonym():
    """Two pairs that are as near as each other: the one has little in common and nothing against it, the other much of both"""
    a = torch.zeros(1, 1, PARTS, 8)
    a[0, 0, 0] = torch.tensor([1., 1, 1, 1, 0, 0, 0, 0])
    b, c = a.clone(), a.clone()
    b[0, 0, 0] = torch.tensor([1., 1, 1, -1, 0, 0, 0, 0])      # the same but for one thing, and there the opposite
    c[0, 0, 0] = torch.tensor([1., 1, 0, 0, 1, 1, 0, 0])       # shares half, and says nothing against the rest
    (near_b, clash_b), (near_c, clash_c) = alike(a, b), alike(a, c)
    assert torch.allclose(near_b[0, 0], near_c[0, 0]) and clash_b[0, 0] > 0.2 and clash_c[0, 0] < 1e-6


def test_what_is_turned_over_lies_by_its_opposite_and_comes_back():
    a, b = torch.zeros(1, 1, PARTS, 8), torch.zeros(1, 1, PARTS, 8)
    a[0, 0, 0], b[0, 0, 0] = torch.tensor([1., 1, 1, -1, 0, 0, 0, 0]), torch.tensor([-1., -1, 1, 1, 0, 0, 0, 0])
    one, no = torch.ones(1, 1), -torch.ones(1, 1)
    near = (lambda x, y, s, t: float(alike(x, y, (s, t))[0][0, 0]))
    assert near(a, b, one, one) < 0 < near(a, b, no, one)       # not tall lies by short
    assert near(a, a, no, one) < 0                              # and against tall
    assert near(a, b, no, no) == near(a, b, one, one)           # both turned over: as it was


def test_it_learns_alone_what_turns_over():
    """From yes and no alone: "not" among forty things that may hang on another, for things that it never met"""
    torch.manual_seed(0)
    K = 64
    net = ClauseNet(K, wide=32, narrow=4, places=2, basic=8, words=0)
    small = torch.nn.functional.normalize(torch.randn(40, K), dim=1)
    opt = torch.optim.Adam([net.turns_over.weight, net.turns_over.bias], 3e-2)

    def some(n, g):
        x = torch.nn.functional.normalize(torch.randn(n, K, generator=g), dim=1)
        other, hung = torch.rand(n, generator=g) < 0.5, torch.randint(40, (n,), generator=g)
        hung = torch.where(torch.rand(n, generator=g) < 0.4, 0, hung)                # number 0 is "not"
        said, asked = torch.zeros(n, 1, PARTS, K), torch.zeros(n, 1, PARTS, K)
        said[:, 0, 0], said[:, 0, 1] = x, small[hung]
        asked[:, 0, 0] = torch.where(other[:, None], -x, x)
        return said, asked, other == (hung == 0)
    g = torch.Generator().manual_seed(1)
    for _ in range(400):
        said, asked, yes = some(64, g)
        z = 4 * net.against(said, asked)[0][:, 0]
        opt.zero_grad(), torch.nn.functional.binary_cross_entropy_with_logits(z, yes.float()).backward(), opt.step()
    said, asked, yes = some(500, torch.Generator().manual_seed(9))
    with torch.no_grad():
        assert ((net.against(said, asked)[0][:, 0] > 0) == yes).float().mean() > 0.97
        t = net.turned(torch.stack([torch.zeros_like(small), small], 1))
    assert t[0] < -0.8 and (t[1:] > 0).all()


def test_a_net_of_before_goes_on_as_it_was():
    from train_clause import clashing
    torch.manual_seed(0)
    now = ClauseNet(32, wide=32, narrow=4, places=2, basic=8, words=0, doubts=True, walks=True)
    more = PARTS * (SLOTS * SLOTS + SLOTS * 2)
    old = {k: v[:, :-more] if k in ("take_in.0.weight", "judge.0.weight") else v for k, v in now.state_dict().items() if not k.startswith("turns_over")}
    new = clashing(old, now.state_dict())
    assert all(new[k].shape == v.shape for k, v in now.state_dict().items())
    assert (new["take_in.0.weight"][:, -more:] == 0).all() and torch.equal(new["judge.0.weight"][:, :-more], old["judge.0.weight"])
