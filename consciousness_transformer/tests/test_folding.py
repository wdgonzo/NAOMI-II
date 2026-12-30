"""A clause in one vector and out of it again (naomi.folding)"""
import torch

from naomi.folding import BESIDE, Sayable, bind, same, turns, unfold


def toy(seed=0, K=24, Q=160):
    g = torch.Generator().manual_seed(seed)
    unit = (lambda n, k: torch.nn.functional.normalize(torch.randn(n, k, generator=g), dim=1))
    big, forms, small = unit(60, Q), torch.cat([torch.zeros(1, K), unit(4, K)]), unit(30, K)
    return Sayable(big, forms, small, torch.cat([unit(3, K), unit(3, Q)], 1)), turns(K + Q)


def put(s, turn, items, blur=0.0):
    K, out = s.small.shape[1], []
    for path, (kind, k) in items:
        v = torch.zeros(K + s.big.shape[1])
        if kind == 3:
            v = s.somebody[k].clone()
        elif kind == 0:
            v[K:] = s.big[k]
        else:
            v[:K] = (s.forms if kind == 1 else s.small)[k]
        out.append(v)
    paths = torch.tensor([list(p) + [0] * (3 - len(p)) for p, _w in items])
    x = bind(torch.stack(out), turn, paths).sum(0)
    e = torch.randn(len(x), generator=torch.Generator().manual_seed(1))
    return x + blur * e / e.norm()


ITEMS = [((3,), (0, 7)), ((3,), (1, 1)), ((3, 7), (2, 1)), ((3, 9), (2, 4)), ((2,), (3, 2)), ((3, BESIDE), (0, 9))]


def test_what_was_folded_is_read_out_again():
    s, turn = toy()
    for blur in (0.0, 0.2):
        assert sorted(unfold(put(s, turn, ITEMS, blur), turn, s)) == sorted(ITEMS)


def test_who_does_it_to_whom_is_kept():
    s, turn = toy()
    a, b = [((2,), (0, 1)), ((3,), (0, 2))], [((2,), (0, 2)), ((3,), (0, 1))]
    assert same(unfold(put(s, turn, a), turn, s)) != same(unfold(put(s, turn, b), turn, s))


def test_the_order_of_what_stands_beside_does_not_matter():
    a, b = [((3,), (0, 1)), ((3, BESIDE), (0, 2))], [((3,), (0, 2)), ((3, BESIDE), (0, 1))]
    assert same(a) == same(b) != same([((3,), (0, 1)), ((3, BESIDE), (0, 3))])


def test_a_turn_can_be_undone():
    t = turns(40)
    assert torch.allclose(t @ t.transpose(1, 2), torch.eye(40).expand_as(t), atol=1e-5)
