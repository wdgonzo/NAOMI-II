"""The teacher of the mind that rewrites its workspace: whatever state things are in, it leads to the right reply, and never says to write what is not in sight."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import repair  # noqa: E402
import train_rethink as T  # noqa: E402
from naomi.builder import DONE, JUMP, SAY, TAKE, UP, WORK  # noqa: E402
from naomi.maker import ADD, DROP, NAME, WRITE  # noqa: E402
from naomi.objects import meant  # noqa: E402
from naomi.mind import REL_ID  # noqa: E402
from naomi.rethink import ADD as ADD_, DEEDS, LOOK, NAME as SAY_WHO, Rethinker, WRITE as SAY_THIS, act, begin, draft, linked  # noqa: E402
from naomi.thinker import ASKED, TOLD  # noqa: E402

TOP, SUB, OBJ, MOD = (REL_ID[x] for x in ("ROOT", "SUBJECT", "OBJECT", "MODIFICATION"))
K, P = 24, 12


def lessons(other_top=False):
    """Told: 1(2 somebody 0, 3). Told: 1(2 somebody 1, 6). Asked: 1(4 who, 6)? -> 1(somebody 1, 6). And: is it 1(somebody 0, 6)? -> 1(somebody 0, 3, 5 'no'), 7."""
    torch.manual_seed(0)
    place = torch.randn(P, K).numpy() * 3
    place[0], place[1:, :4] = 0, 0
    row = [1, 2, 3, 1, 2, 6, 1, 4, 6]
    who = [[-1, 0, -1, -1, 1, -1, -1, -1, -1], [-1, 0, -1, -1, 1, -1, -1, 0, -1]]
    ways = [[(WORK, 0), (TAKE, -1), (DONE, -1), (WORK, 1), (JUMP, 5), (UP, -1), (JUMP, 4), (NAME, -1), (DONE, -1), (SAY, -1)],
            [(WORK, 0), (TAKE, -1), (DONE, -1), (WORK, 2), (JUMP, 1), (UP, -1), (JUMP, 2), (WRITE, 3), (DONE, -1), (WORK, 0), (JUMP, 0), (ADD, MOD), (WRITE, 5), (DONE, -1), (ADD, TOP), (JUMP, 0), (WRITE, 7), (DONE, -1), (SAY, -1)]]
    if other_top:                                               # nothing of the second question is left: only the 3 that was told
        ways[1] = [(WORK, 0), (TAKE, -1), (DONE, -1), (WORK, 1), (DROP, -1), (WORK, 2), (DROP, -1), (WORK, 0), (JUMP, 2), (WRITE, 3), (DONE, -1), (SAY, -1)]
    deed, to = np.full((2, 20), -1), np.full((2, 20), -1)
    for t, w in enumerate(ways):
        for k, (a, b) in enumerate(w):
            deed[t, k], to[t, k] = a, b
    two = (lambda x: np.array([x, x], dtype=np.int16))
    d = {"row": two(row), "mix": two(row), "who": np.array(who, np.int16), "rel": two([TOP, SUB, OBJ] * 3), "up": two([-1, 0, 0, -1, 3, 3, -1, 6, 6]), "turn": two([0] * 3 + [1] * 3 + [2] * 3), "source": two([TOLD] * 6 + [ASKED] * 3), "deed": deed.astype(np.int16), "to": to.astype(np.int16)}
    words = {"big": place[1:, 4:].astype(np.float32) / 16, "forms": np.zeros((1, 4), np.float32), "small": np.full((1, 4), 50.0, np.float32)}
    return T.Lessons({"train": d, "tests": {}, "kinds": ["x"], "train kinds": [0, 0], "said": np.arange(1, P), "plain": {"place": place.astype(np.float32), "basic": 4, "kinds": 16, "words": words}}, "cpu")


def led(g, c, b, goal, rounds=60, first=None):
    ways = [{int(w[n - 1]) for w, n in zip(goal["way"][t], goal["long"][t]) if n} for t in range(2)]
    for _ in range(rounds):
        t, i = torch.nonzero(g.piece & ~g.ended[:, None], as_tuple=True)
        if not len(t):
            break
        good, look, news, point, known, ready = T.lesson(g, c, goal, b.row, (t, i))
        assert (good.any(1) | ~known).all() and not (~known & (good[:, SAY_THIS] | good[:, SAY_WHO])).any()
        writes = good[:, SAY_THIS] | good[:, SAY_WHO]
        for x, y in zip(t[writes].tolist(), i[writes].tolist()):         # only with what it rests on before its eyes
            assert int(g.at[x, y]) in ways[x]
        far = linked(g)[t, g.at[t, i]]
        assert (far.gather(1, look.clamp(min=0)[:, None])[:, 0] > 0)[good[:, LOOK]].all()       # it is only ever sent along a link
        deed, to = T.taught_deed(good, look, news, 0.0)
        if first is not None:                                   # of all that is right, what comes first in this order
            deed = (good * (1 + first)).argmax(1)
            to = torch.where(deed == LOOK, look, torch.where(deed == ADD_, news.long().argmax(1), -1))
        g = act(g, t, i, deed, to, c.point(point), ready)
    return g


def test_it_leads_to_the_right_reply_from_anywhere():
    c = lessons()
    assert c.goals["fine"].all() and not c.goals["peeks"].any()
    free = c.goals["free"][1]
    assert free.any() and (c.goals["way"][1][free, 0] == 6).any()            # two statements have as much to do with the second question: what it says of its own accord, it says by the question
    assert (c.goals["say"][1] >= 0).sum() == 4 and repair.BLEND <= c.goals["say"][1][0] < repair.HOLE and (c.goals["up"][1][c.goals["say"][1] >= 0] < 0).sum() == 2       # the second sentence stands beside the first, and what describes the first is in it
    ids = torch.arange(2)
    b, goal = T.heard(c.train, ids), c.goals
    want = T.goal_tree(c.train, ids, c.space)
    right = (lambda g: bool(((meant(draft(g), c.space.near, c.space.basic) == want).all(1) & g.ended).all()))
    assert right(led(begin(b, c.space), c, b, goal))
    assert right(led(T.right_one(b, c, goal), c, b, goal, 2))
    net = Rethinker(K, 4, 16, 2).eval()
    for seed in range(12):
        torch.manual_seed(seed)
        g = T.right_one(b, c, goal)
        for _ in range(3):
            g = T.damage(g, c, torch.full((2,), 0.5))
        assert right(led(g, c, b, goal))
        g = begin(b, c.space)
        for _ in range(3):
            ch = net.look(g, c.space)
            deed, to, _end = net.choose(ch, torch.Generator().manual_seed(seed))
            g = act(g, ch.b, ch.i, deed, to, ch.made.detach())
        if g.piece.any(1).all():
            assert right(led(g, c, b, goal))


def test_it_can_be_learned_from():
    c = lessons()
    ids = torch.arange(2)
    b = T.heard(c.train, ids)
    net, g = Rethinker(K, 4, 16, 2), begin(b, c.space)
    ch = net.look(g, c.space)
    got = T.losses(ch, *T.lesson(g, c, c.goals, b.row, (ch.b, ch.i)), c, g)
    sum(got).backward()
    assert all(torch.isfinite(x) for x in got) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())


def test_whatever_is_right_leads_there():
    """Every deed that is called right has to be: whichever is chosen each time, it must not go round in circles."""
    for c in (lessons(), lessons(True)):
        ids = torch.arange(2)
        b, goal = T.heard(c.train, ids), c.goals
        want = T.goal_tree(c.train, ids, c.space)
        for seed in range(12):
            torch.manual_seed(seed)
            g = begin(b, c.space)
            if seed % 2:
                g = T.damage(T.right_one(b, c, goal), c, torch.full((2,), 0.5))
            g = led(g, c, b, goal, first=torch.rand(DEEDS) if seed else torch.arange(DEEDS).float())
            assert ((meant(draft(g), c.space.near, c.space.basic) == want).all(1) & g.ended).all()


def test_what_describes_a_thing_goes_into_its_one_piece():
    """1 bears 2, which 3 describes; and 4 at 1. Three forms, and the first says nothing."""
    F, V, D = 3, 100, 6
    mod = REL_ID["MODIFICATION"]
    n = (lambda x: x * F)
    g = {"say": np.array([[n(1) + 1, n(2), n(3), n(4) + 2, -1, -1]]), "up": np.array([[-1, 0, 1, 0, -1, -1]]), "rel": np.array([[TOP, OBJ, mod, SUB, 0, 0]]), "free": np.zeros((1, D), bool), "peeks": np.zeros((1, D), bool), "fine": np.ones(1, bool),
         "way": np.array([[[0, -1, -1, -1], [5, -1, -1, -1], [6, 8, -1, -1], [1, -1, -1, -1], [-1] * 4, [-1] * 4]]), "long": np.array([[1, 1, 2, 1, 0, 0]])}
    d = {"up": np.array([[-1, 0, 0, -1, 3, 3, -1, 6, 7]])}
    seen = []
    made = repair.fold(g, d, F, V, 0, (mod,), 4, lambda parts, forms: seen.append((parts, forms)) or [repair.BLEND + 5])
    assert seen == [([[3, 2]], [0])] and made == {repair.BLEND + 5: ([3, 2], 0)}
    assert g["say"][0].tolist() == [n(1) + 1, repair.BLEND + 5, n(4) + 2, -1, -1, -1] and g["up"][0, :3].tolist() == [-1, 0, 0] and g["rel"][0, :3].tolist() == [TOP, OBJ, SUB]
    assert g["way"][0, 1].tolist() == [6, 8, 5, -1] and g["long"][0, :3].tolist() == [1, 3, 1]      # it was found elsewhere: there first, and then where the thing is
