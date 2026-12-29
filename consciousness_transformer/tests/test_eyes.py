"""The eyes land on a statement, all together, and only where a link leads (naomi.eyes)."""
import numpy as np
import torch

import repair
from naomi.eyes import Eyes
from naomi.maker import Meanings
from naomi.mind import REL_ID
from naomi.rethink import begin
from naomi.thinker import ASKED, TOLD, Batch
from train_eyes import right

K, SUBJ, OBJ, TOP = 12, REL_ID["SUBJECT"], REL_ID["OBJECT"], REL_ID["ROOT"]
# points: 0 nobody, 1 has, 2 key, 3 lamp, 4 sees, 5 dog
SAID = [([1, 0, 2], [-1, 7, -1]), ([4, 0, 5], [-1, 8, -1]), ([1, 0, 3], [-1, 7, -1]), ([1, 0, 2], [-1, 7, -1])]


def talk():
    """7 has a key. 8 sees a dog. 7 has a lamp. What has 7?"""
    row = [x for r, _w in SAID for x in r]
    who = [x for _r, w in SAID for x in w]
    up = [y for k in range(4) for y in (-1, 3 * k, 3 * k)]
    t = (lambda x: torch.tensor([x]))
    return dict(row=t(row), mix=t(row), who=t(who), up=t(up), rel=t([TOP, SUBJ, OBJ] * 4), turn=t([k for k in range(4) for _ in range(3)]), source=t([TOLD] * 9 + [ASKED] * 3))


def scene(d=None):
    torch.manual_seed(0)
    at = torch.randn(6, K)
    at[0] = 0
    s = Meanings(at, 4, 4, lambda p: None)
    d = d or talk()
    net = Eyes(K, 16, 8).eval()
    g = begin(Batch(**{f: d[f] for f in Batch.__dataclass_fields__ if f in d}), s, 1)
    return net, net.scene(g, 4), g


def test_one_eye_for_each_part():
    _net, s, _g = scene()
    assert s.top[0, :12].tolist() == [0, 0, 0, 3, 3, 3, 6, 6, 6, 9, 9, 9] and int(s.top[0, 12]) == -1
    assert s.eye[0, :3].tolist() == [0, SUBJ, OBJ] and s.asked[0].nonzero()[:, 0].tolist() == [9, 10, 11]


def test_they_go_only_where_a_link_leads():
    net, s, _g = scene()
    none = torch.zeros_like(s.asked)
    can = net.can(s, none)
    assert can[0].nonzero()[:, 0].tolist() == [0, 6]             # both speak of 7; nothing in the question leads to 8
    found = none.clone()
    found[0, 6] = True
    assert net.can(s, found)[0].nonzero()[:, 0].tolist() == [0, 3]          # said just before what was found
    lp = net(s, none)[0].exp()
    assert abs(float(lp.sum()) - 1) < 1e-4 and float(lp[[0, 6, -1]].sum()) > 0.999
    got, story = net.go(s)
    assert not got[0, [1, 2, 4, 5, 7, 8, 9, 10, 11, 12]].any() and len(story) <= 3


def test_what_is_right_to_do_next():
    need, alike = torch.zeros(1, 9, dtype=torch.bool), torch.tensor([[0, -1, -1, 3, -1, -1, 0, -1, -1]])
    need[0, 0] = True                                           # the third says the same as the first
    found, can = torch.zeros_like(need), torch.zeros_like(need)
    can[0, [3, 6]] = True
    good, known = right(need, alike, found, can)
    assert known.all() and good[0].nonzero()[:, 0].tolist() == [6]
    found[0, 6] = True
    good, known = right(need, alike, found, can & ~found)
    assert known.all() and good[0].nonzero()[:, 0].tolist() == [9]           # enough
    can[0, 6] = False
    assert not right(need, alike, torch.zeros_like(need), can)[1].any()      # it is needed and nothing leads there: nothing to learn


def test_what_a_reply_rests_on():
    d = {k: v.numpy() for k, v in talk().items()}
    say = np.arange(6)
    g = {"say": np.array([[1, 7 + repair.NOBODY, 3]]), "free": np.zeros((1, 3), bool), "way": np.array([[[9, -1], [10, -1], [6, 8]]]), "long": np.array([[1, 1, 2]]), "peeks": np.zeros((1, 3), bool)}
    top, need, alike = repair.needed(d, say, g)
    assert need[0].nonzero()[0].tolist() == [6] and alike[0].tolist() == [0, -1, -1, 3, -1, -1, 6, -1, -1, -1, -1, -1]
    d["row"][0, 8] = 2                                          # said twice
    assert repair.needed(d, say, g)[1][0].nonzero()[0].tolist() == [0] and repair.needed(d, say, g)[2][0, 6] == 0


def test_a_newer_one_is_told_from_an_older_one():
    net, s, _g = scene()
    assert s.age[0, 1, 1] == 1 and s.age[0, 7, 0] > s.age[0, 1, 0]           # 7 is spoken of again later, and which is newer is seen
    with torch.no_grad():
        d = talk()
        d["turn"] = torch.tensor([[2] * 3 + [1] * 3 + [0] * 3 + [3] * 3])
        assert not torch.allclose(net(s, torch.zeros_like(s.asked)), net(scene(d)[1], torch.zeros_like(s.asked)))
