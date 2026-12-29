"""The workspace that rewrites itself: what each deed does, that a piece sees only what is in sight, and that any machine can be run on it."""
import torch

from naomi.maker import Meanings
from naomi.mind import REL_ID
from naomi.rethink import ADD, ALL, APART, BLANK, CORRECT, DRAFT, DROP, FULL, KEEP, KEPT, LOOK, NAME, NOTHING, OPEN, SPOT_UNDER, TAKE, THOUGHT, TOP, UNDER, WRITE, Rethinker, act, back, begin, draft, linked, looks, may, outgrown, sight, without
from naomi.thinker import ASKED, TOLD, Batch

SUB, OBJ = REL_ID["SUBJECT"], REL_ID["OBJECT"]
K, P = 24, 12


def space():
    torch.manual_seed(0)
    place = torch.randn(P, K)
    place[0] = 0
    return Meanings.of(place.numpy(), 4, 16, place[:, 4:].numpy(), place[1:3, :4].numpy(), place[1:3, :4].numpy())


def talk():
    """Told: 1(2 somebody 0, 3). Asked: 1(4, 3)."""
    n = 6
    t = (lambda x: torch.tensor([x]))
    return Batch(**{**{f: torch.zeros(1, n, dtype=torch.long) for f in Batch.__dataclass_fields__}, "row": t([1, 2, 3, 1, 4, 3]), "mix": t([1, 2, 3, 1, 4, 3]), "who": t([-1, 0, -1, -1, -1, -1]), "up": t([-1, 0, 0, -1, 3, 3]), "rel": t([TOP, SUB, OBJ, TOP, SUB, OBJ]),
                    "turn": t([0, 0, 0, 1, 1, 1]), "source": t([TOLD] * 3 + [ASKED] * 3)})


def one(g, i, deed, to=-1, made=None):
    return act(g, torch.tensor([0]), torch.tensor([i]), torch.tensor([deed]), torch.tensor([to]), torch.zeros(1, K) if made is None else made[None])


def test_deeds():
    s = space()
    g = begin(talk(), s)
    assert g.at[0, 6] == 3 and g.how[0, 6] == BLANK and g.layer[0, 6] == DRAFT
    g = one(g, 6, TAKE)
    d = draft(g)
    assert (d.how >= 0).sum() == 3 and torch.equal(d.point[0, 0], s.at[1])
    x = int(torch.nonzero((g.up[0] == 6) & (g.rel[0] == SUB))[0])
    assert g.at[0, x] == 4                                      # a copy looks at what it was copied from
    g = one(one(g, x, LOOK, 1), x, NAME)
    assert g.who[0, x] == 0 and g.been[0, x, 1]
    g = one(g, x, WRITE, made=s.at[7])
    assert g.who[0, x] == -1 and torch.equal(g.point[0, x], s.at[7])
    g = one(g, x, OPEN)
    assert g.how[0, x] == BLANK and not g.point[0, x].any() and not g.been[0, x].any()
    g = one(g, x, ADD, OBJ)
    assert int(((g.up[0] == x) & (g.how[0] == BLANK)).sum()) == 1
    g = one(g, x, DROP)
    assert int((g.layer[0] == DRAFT).sum()) == 2                # with what hung on it
    g = one(g, 6, ADD, TOP)
    assert int(((g.layer[0] == DRAFT) & (g.up[0] < 0)).sum()) == 2


def test_what_is_kept_and_what_is_put_right():
    s = space()
    g = one(begin(talk(), s), 6, TAKE)
    k = one(g, 6, KEEP)
    assert int((k.layer[0] == KEPT).sum()) == 3 and int((k.by[0] >= 0).sum()) == 0 and (k.turn[0][k.layer[0] == KEPT] > 1).all()
    k = one(one(g, 6, LOOK, 0), 6, CORRECT)
    new = int(k.by[0, 0])
    assert k.layer[0, new] == KEPT and k.up[0, new] == -1 and k.layer[0, 0] == TOLD and torch.equal(k.point[0, 0], g.point[0, 0])      # the old one is still there


def test_all_at_once_and_talks_do_not_mix():
    s = space()
    b = talk()
    two = Batch(**{f: torch.cat([getattr(b, f)] * 2) for f in Batch.__dataclass_fields__})
    g = begin(two, s)
    i = torch.tensor([6, 6])
    g = act(g, torch.tensor([0, 1]), i, torch.tensor([TAKE, ADD]), torch.tensor([-1, OBJ]), torch.zeros(2, K))
    assert (g.layer == DRAFT).sum(1).tolist() == [3, 2]
    b_, p = torch.nonzero(g.piece, as_tuple=True)
    h = act(g, b_, p, torch.full_like(p, ADD), torch.full_like(p, SUB), torch.zeros(len(p), K))
    assert (h.layer == DRAFT).sum(1).tolist() == [6, 4]
    for t in range(2):
        for x in p[b_ == t].tolist():
            assert int(((h.up[t] == x) & (h.how[t] == BLANK) & (h.rel[t] == SUB) & (h.turn[t] == h.turn[t].max())).sum()) == 1
    # who drops itself takes along what those below were about to do
    drops = torch.where(g.up[b_, p] < 0, DROP, ADD)
    assert (act(g, b_, p, drops, torch.full_like(p, SUB), torch.zeros(len(p), K)).layer == DRAFT).sum() == 0


def test_a_piece_sees_only_what_is_in_sight():
    s = space()
    net = Rethinker(K, 4, 16, 2).eval()
    g = begin(talk(), s)
    a = net.look(g, s, ALL)
    far = begin(talk(), s)
    far.point[0, 1:3] = s.at[9]                                 # what was told is out of sight: the piece looks at the question
    far.heard[0, 2] = s.at[9]
    b = net.look(far, s, ALL)
    for f in ("deed", "rel", "made", "end"):
        assert torch.allclose(getattr(a, f), getattr(b, f), atol=1e-5), f
    assert not torch.allclose(a.look, b.look, atol=1e-5)        # but a search may find it
    near = begin(talk(), s)
    near.heard[0, 4] = s.at[9]
    assert not torch.allclose(a.made, net.look(near, s, ALL).made, atol=1e-5)
    c = net.look(g, s)
    assert (c.deed[:, [APART, KEEP, CORRECT]] < -100).all()     # not taught yet, not chosen


# ---- any machine that can be written down: a tape of thoughts, each cell a meaning, the state of the machine written on the cell where its head is

BEAVER = {("A", 0): (1, 1, "B"), ("A", 1): (1, -1, "B"), ("B", 0): (1, -1, "A"), ("B", 1): (0, -1, "C"), ("C", 0): (1, 1, "H"), ("C", 1): (1, -1, "D"), ("D", 0): (1, 1, "D"), ("D", 1): (0, 1, "A")}       # the busy beaver of four states


def reference(rules, state, limit=10 ** 4):
    tape, at, n = {}, 0, 0
    while state != "H" and n < limit:
        write, move, state = rules[state, tape.get(at, 0)]
        tape[at] = write
        at, n = at + move, n + 1
    return n, sum(tape.values())


def test_any_machine_runs_on_it():
    """Every cell goes by its own meaning and by those that ``sight`` shows it, nothing else. The tape grows as it is needed, at both ends."""
    torch.manual_seed(1)
    marks = {}                                                  # a meaning is a sum: what is written, and the state if the head is here

    def mark(symbol, state=None):
        return marks.setdefault((symbol, state), torch.randn(K))
    for q in (None, *"ABCDH"):
        for x in (0, 1):
            mark(x, q)
    keys, table = list(marks), torch.stack(list(marks.values()))

    def read(p):
        return keys[int(((table - p) ** 2).sum(1).argmin())]
    s = space()
    g = one(begin(talk(), s), 6, APART)
    cell = int(torch.nonzero(g.layer[0] == THOUGHT)[0])
    # the left end of the tape hangs on the first cell as SUB, the right end as OBJ: a cell knows by its link which way lies outward
    g = one(g, cell, WRITE, made=mark(0, "A"))
    rounds = 0
    while True:
        p = torch.nonzero(g.layer[0] == THOUGHT)[:, 0]
        seen = sight(g, torch.zeros_like(p), p)
        deed, to, made = torch.full_like(p, NOTHING), torch.full_like(p, -1), torch.zeros(len(p), K)
        halted = False
        for n, i in enumerate(p.tolist()):
            if g.how[0, i] == BLANK:                            # a cell that was just added
                deed[n], made[n] = WRITE, mark(0)
                continue
            symbol, state = read(g.point[0, i])
            over = torch.nonzero(seen[n, 1])[:, 0].tolist()
            under = torch.nonzero(seen[n, UNDER])[:, 0].tolist()
            sides = {-1: [j for j in under if g.rel[0, j] == SUB], 1: [j for j in under if g.rel[0, j] == OBJ]}
            if over:
                sides[1 if g.rel[0, i] == SUB else -1] = over
            if state == "H":
                halted = True
            elif state:
                write, move, _next = BEAVER[state, symbol]
                if not sides[move]:                             # first there has to be somewhere to go
                    deed[n], to[n] = ADD, OBJ if move > 0 else SUB
                elif g.how[0, sides[move][0]] == FULL:
                    deed[n], made[n] = WRITE, mark(write)
            else:
                for side, js in sides.items():
                    for j in js:
                        if g.how[0, j] == FULL and read(g.point[0, j])[1] not in (None, "H"):
                            sj, qj = read(g.point[0, j])
                            _w, move, nxt = BEAVER[qj, sj]
                            if move == -side:                   # the head comes here
                                deed[n], made[n] = WRITE, mark(symbol, nxt)
        if halted:
            break
        g = act(g, torch.zeros_like(p), p, deed, to, made)
        rounds += 1
        assert rounds < 1000
    p = torch.nonzero(g.layer[0] == THOUGHT)[:, 0].tolist()
    steps, ones = reference(BEAVER, "A")
    assert (steps, ones) == (107, 13)
    assert sum(read(g.point[0, i])[0] for i in p) == ones and rounds >= steps
    assert SPOT_UNDER != UNDER


def test_a_note_is_made_of_what_was_seen_and_says_what_comes_next():
    s = space()
    net = Rethinker(K, 4, 16, 2)
    g = begin(talk(), s)
    a = net.look(g, s)
    seen = sight(g, a.b, a.i)[0].any(0)
    says = torch.where((g.who[0] >= 0)[:, None], g.point[0], g.heard[0])[seen]
    left = a.note[0] - says.T @ torch.linalg.lstsq(says.T, a.note[0][:, None].detach()).solution[:, 0]
    assert a.note[0].abs().sum() > 0 and left.abs().max() < 1e-4       # nothing in it but what was in sight
    look = (lambda note: one_noted(g, note))

    def one_noted(g, note):
        return act(g, a.b, a.i, torch.tensor([ADD]), torch.tensor([OBJ]), torch.zeros(1, K), None, note)
    h = look(a.note)
    new = int(torch.nonzero(h.up[0] == 6)[0])
    assert torch.equal(h.note[0, 6], a.note[0]) and torch.equal(h.note[0, new], a.note[0])       # who is made knows what for
    after = net.look(h, s)
    assert not torch.allclose(after.deed, net.look(look(-a.note.detach()), s).deed, atol=1e-6)
    net.zero_grad()
    after.deed[:, LOOK].sum().backward()                        # and what comes of it teaches what to note
    assert net.jot.weight.grad.abs().sum() > 0 and net.hold.weight.grad.abs().sum() > 0
    assert not act(h, torch.tensor([0]), torch.tensor([6]), torch.tensor([DROP]), torch.tensor([-1]), torch.zeros(1, K)).note[0, new].any()


def test_who_outgrows_the_machine_has_not_answered():
    s = space()
    net = Rethinker(K, 4, 16, 2).eval()
    with torch.no_grad():
        net.deed.weight.zero_(), net.deed.bias.zero_(), net.ready[-1].weight.zero_()
        net.deed.bias[ADD], net.ready[-1].bias[0] = 9.0, -9.0
    g, _n, _s = net.go(begin(talk(), s), s, 30, room=40)
    assert not g.ended.any() and g.up.shape[1] < 100 and not g.piece.any()


def test_the_largest_go_first():
    s = space()
    b = talk()
    g = begin(Batch(**{f: torch.cat([getattr(b, f)] * 3) for f in Batch.__dataclass_fields__}), s)
    for _ in range(3):                                          # the second grows
        t, i = torch.nonzero(g.piece, as_tuple=True)
        k = t == 1
        g = act(g, t[k], i[k], torch.full_like(i[k], ADD), torch.full_like(i[k], OBJ), torch.zeros(int(k.sum()), K))
    assert outgrown(g, 12, 10 ** 6).tolist() == [False, True, False] == outgrown(g, 100, 60).tolist() and not outgrown(g, 100, 10 ** 6).any()
    h = without(g, outgrown(g, 12, 10 ** 6))
    assert h.piece.sum(1).tolist() == [1, 0, 1] and h.up.shape[1] == 7 == h.been.shape[2] and torch.equal(h.point[1, :6], g.point[1, :6])


def test_a_word_is_taken_as_it_is():
    s = space()
    g = one(begin(talk(), s), 6, LOOK, 2)
    assert may(g, torch.tensor([0]), torch.tensor([6]), ALL)[0, NAME]
    g = one(g, 6, NAME)
    assert torch.equal(g.point[0, 6], g.point[0, 2]) and g.who[0, 6] == -1 and int(g.piece.sum()) == 1 and torch.equal(g.point[0, 6], g.heard[0, 6])


def test_who_goes_in_circles_tries_something_else():
    """A mind that would look to and fro for ever: its first choice is always to look, its second to add."""
    s = space()
    g = begin(talk(), s)
    a, b = one(g, 6, LOOK, 0), one(one(g, 6, LOOK, 0), 6, LOOK, 3)
    assert back(looks(b), [looks(g)]).all() and not back(looks(a), [looks(g)]).any() and not back(looks(one(g, 6, ADD, OBJ)), [looks(g), looks(a)]).any()
    net = Rethinker(K, 4, 16, 2).eval()
    c = net.look(g, s)
    c.deed[:] = torch.log(torch.tensor([1e-9] * len(c.deed[0])))
    c.deed[0, LOOK], c.deed[0, ADD] = -0.5, -0.9
    first = {int(net.choose(c)[0]) for _ in range(20)}
    again = {int(net.choose(c, None, torch.tensor([True]))[0]) for _ in range(40)}
    assert first == {LOOK} and again == {LOOK, ADD}


def test_it_only_looks_where_a_link_leads():
    s = space()
    g = begin(talk(), s)
    far = linked(g)[0]
    real, up = g.layer[0] >= 0, g.up[0]
    assert not far[~real].any() and not far[:, ~real].any() and not far.diagonal().any()
    for x in torch.nonzero(real)[:, 0].tolist():
        if up[x] >= 0:
            assert far[x, up[x]] == far[up[x], x] == 2              # up and down
    c = Rethinker(K, 4, 16, 2).look(g, s)
    can = c.look[0] > -1e3
    assert torch.equal(can, far[g.at[0, 6]] > 0) and can.any() and not can.all()
    # a word that stands everywhere leads less than a rare one
    b = Batch(**{f: getattr(talk(), f) for f in Batch.__dataclass_fields__})
    h = begin(b, s)
    h.heard[0, [0, 1, 2, 3]] = h.heard[0, 0].clone()
    h.heard[0, [4, 5]] = torch.ones(K)
    h.who[0, :6] = -1
    h.up[0, :6] = -1
    assert linked(h)[0, 0, 1] > linked(h)[0, 4, 5] > 0


def test_nobody_looks_at_what_goes_in_the_same_round():
    s = space()
    g = one(one(begin(talk(), s), 6, ADD, OBJ), 6, ADD, OBJ)
    a, b = [x for x in torch.nonzero(g.piece[0])[:, 0].tolist() if x != 6]
    for deed, to in ((LOOK, b), (TAKE, -1)):                    # one turns to the other, or copies it, while that one goes
        h = one(g, a, LOOK, b) if deed == TAKE else g
        h = act(h, torch.tensor([0, 0]), torch.tensor([a, b]), torch.tensor([deed, DROP]), torch.tensor([to, -1]), torch.zeros(2, K))
        at = h.at[0][h.piece[0]]
        assert int(h.piece.sum()) == 2 and (h.layer[0, at] >= 0).all()
        assert not (h.been[0].any(0) & (h.layer[0] < 0)).any()
