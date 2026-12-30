"""One vector may hold a thing and all that describes it, and the decoder takes it apart again (naomi.objects)."""
import math

import torch

from naomi.maker import FILLED, NOBODY, Desk, Meanings
from naomi.mind import REL_ID
from naomi.objects import apart, held, meant, whole
from naomi.rethink import TAKE, Rethinker, act, begin, draft, sight
from naomi.thinker import ASKED, TOLD, Batch
from naomi.words_near import Near

K, Q, V = 4, 60, 40
SUBJ, OBJ, DESC, TOP = (REL_ID[x] for x in ("SUBJECT", "OBJECT", "DESCRIPTION", "ROOT"))


def space():
    torch.manual_seed(0)
    big = torch.nn.functional.normalize(torch.randn(V, Q), dim=1)
    forms = torch.cat([torch.zeros(1, K), torch.eye(K)[:2]])
    small = torch.eye(K)[2:] * 1.0
    return Near(big, forms, small)


def thing(near, *ids, form=0):
    return torch.cat([near.forms[form], near.big[list(ids)].sum(0)])


def test_it_is_taken_apart_however_many_it_holds():
    near = space()
    want = [(3,), (3, 7), (30, 2, 11), (5, 6, 7, 8)]
    x = torch.stack([thing(near, *w, form=k % 3) for k, w in enumerate(want)] + [torch.cat([near.small[1], torch.zeros(Q)])])
    for blur in (0.0, 0.3):
        e = torch.randn_like(x)
        parts, form = apart(x + blur * e / e.norm(dim=1, keepdim=True), near)
        assert [sorted(p[p >= 0].tolist()) for p in parts] == [*map(sorted, want), []] and form.tolist() == [0, 1, 2, 0, -2]


def desk(points, up, rel, who=None):
    n = len(points)
    t = torch.zeros(1, dtype=torch.long)
    return Desk(torch.stack(points)[None], torch.tensor([who or [-1] * n]), torch.tensor([up]), torch.tensor([rel]), torch.full((1, n), FILLED), t, t, t, torch.zeros(1, n), t)


def test_one_vector_and_two_pieces_say_the_same():
    near = space()
    a, b, c, says = thing(near, 3), thing(near, 7), thing(near, 9), thing(near, 20, form=1)
    two = meant(desk([says, a, b], [-1, 0, 1], [TOP, OBJ, DESC]), near, K)
    one = meant(desk([says, a + b], [-1, 0], [TOP, OBJ]), near, K)
    assert torch.equal(one, two)
    for other in (desk([says, a], [-1, 0], [TOP, OBJ]), desk([says, a + c], [-1, 0], [TOP, OBJ]), desk([says, a + b], [-1, 0], [TOP, SUBJ]), desk([says + b, a], [-1, 0], [TOP, OBJ])):
        assert not torch.equal(meant(other, near, K), one)       # less, another, as something else, and describing something else
    # who did what to whom stays in the branches: a thing that has a part to play is not put into another
    assert not torch.equal(meant(desk([says, a, b], [-1, 0, 1], [TOP, OBJ, SUBJ]), near, K), one)
    assert not torch.equal(meant(desk([says, a, b], [-1, 0, 0], [TOP, OBJ, SUBJ]), near, K), meant(desk([says, b, a], [-1, 0, 0], [TOP, OBJ, SUBJ]), near, K))


def talk(near):
    """Told: 20(3 which 7 describes). Asked: 20?"""
    at = torch.stack([torch.zeros(K + Q), thing(near, 20, form=1), thing(near, 3), thing(near, 7)])
    t = (lambda *x: torch.tensor([x]))
    row = t(1, 2, 3, 1)
    return Meanings(at, K, K, near), Batch(row=row, who=t(-1, -1, -1, -1), rel=t(TOP, OBJ, DESC, TOP), up=t(-1, 0, 1, -1), turn=t(0, 0, 0, 1), source=t(TOLD, TOLD, TOLD, ASKED), mix=row)


def test_who_takes_a_tree_over_takes_things():
    near = space()
    s, b = talk(near)
    g = begin(b, s)
    g.at[0, 4] = 0
    one = torch.tensor([0])
    g = act(g, one, torch.tensor([4]), torch.tensor([TAKE]), torch.tensor([-1]), torch.zeros(1, K + Q))
    d = draft(g)
    assert int((d.how >= 0).sum()) == 2                         # the thing and what describes it came as one
    k = int((d.up[0] == 0).nonzero()[0])
    assert torch.allclose(d.point[0, k], thing(near, 3, 7)) and torch.allclose(g.point[0, 1], thing(near, 3))       # and memory is as it was
    into = held(g.up, g.rel, g.layer >= 0, g.who, g.point, K)
    assert into[0, :4].tolist() == [False, False, True, False] and torch.allclose(whole(g.point, g.up, into)[0, 1], thing(near, 3, 7))


def test_the_mind_can_make_a_thing_that_was_never_said():
    """What it writes is a sum of what is in sight with weights of its own: something is put in, and something else taken out."""
    near = space()
    s, b = talk(near)
    g = begin(b, s)
    g.at[0, 4] = 2                                              # it looks at what describes, and so sees the thing as well
    net = Rethinker(K + Q, K, 16, 2)
    with torch.no_grad():                                       # nothing else in it for now
        for x in (net.keep, net.lean, net.open):
            x.weight.zero_(), x.bias.fill_(-30.0 if x is net.open else 0.0)
    seen = []
    net.part.register_forward_hook(lambda _m, x, _y: seen.append(x[0][0].detach()))
    net.look(g, s)
    want = {0: 0.0, 1: 1.0, 2: -0.5}                            # of the points it sees: the thing whole, and half of the other taken out
    flat = sight(g, torch.tensor([0]), torch.tensor([4])).flatten(1).float()
    near_ = flat.topk(int(flat.sum()), dim=1).indices[0] % g.up.shape[1]                 # in the order in which the net has them
    aim = sum(w * g.point[0, k] for k, w in want.items())
    with torch.no_grad():
        first, put = set(), []
        for k in near_.tolist():
            put.append(0.0 if k in first else math.atanh(want.get(k, 0.0) / 1.5) * 16 ** 0.5)
            first.add(k)
        net.part.weight.copy_(torch.eye(16)), net.part.bias.zero_(), net.give.weight.zero_()
        net.give.bias.copy_(torch.linalg.lstsq(seen[0][:len(put)], torch.tensor(put)[:, None]).solution[:, 0])
    made = net.look(g, s).made[0].detach()
    assert float((made - aim).norm()) < 0.05 and float((made - thing(near, 3)).norm()) > 0.4


def test_somebody_is_not_a_word():
    near = space()
    a = thing(near, 20, form=1)
    x, y = (meant(desk([a, a], [-1, 0], [TOP, SUBJ], [-1, w]), near, K) for w in (1, 2))
    assert not torch.equal(x, y) and NOBODY > len(near.big) * len(near.forms)
