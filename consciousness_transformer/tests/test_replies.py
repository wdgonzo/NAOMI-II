"""Whole replies written by the mind itself: the way that is shown ends in the right reply, a reply that is nearly right is not right, it need not pick from what is in view, and it can learn to write."""
import copy
import gzip
import pickle

import numpy as np
import pytest
import torch

import replies as R
import train_maker as T
from naomi.builder import DONE, JUMP, OPEN, SAY, TAKE, WORK
from naomi.maker import ADD, DROP, NAME, TOP, WRITE, Maker, act, begin, may, says, tree
from naomi.thinker import ASKED
from worlds import N, P, S, Talk


def talks():
    """Pairs that need every sort of mending: exchanged, put in, taken away, a second sentence, a word that nobody has said."""
    A, x, p, q = P("Anna", "she", "she"), N("lamp", "thing"), N("garden", "place"), N("barn", "place")
    at = lambda f, **k: S(f, tuple(sorted(k.items())))
    is_in = lambda r: at("{A} is in the {p}.", A=A, p=r)
    ask, opp = at("Is {A} in the {p}?", A=A, p=p), lambda a, b: Talk([], at("What is the opposite of {j}?", j=N(a, "state")), at("The opposite of {j} is {i}.", j=N(a, "state"), i=N(b, "state")), "opposite")
    return [(Talk([is_in(p)], ask, at("Yes, {A.s} is in the {p}.", A=A, p=p), "in"), Talk([is_in(q)], ask, at("No, {A.s} is in the {p}.", A=A, p=q), "in")),
            (Talk([is_in(p)], at("Who has the {x}?", x=x), at("I don't know."), "who"), Talk([at("{A} has the {x}.", A=A, x=x)], at("Who has the {x}?", x=x), at("{A} has the {x}.", A=A, x=x), "who")),
            (Talk([is_in(p)], at("Does {A} have the {x}?", A=A, x=x), at("I don't know. You only said that {A.s} is in the {p}.", A=A, p=p), "two"), Talk([is_in(p)], at("Where is {A}?", A=A), at("{A.s} is in the {p}.", A=A, p=p), "two")),
            (opp("hot", "cold"), opp("wet", "dry"))]


def space_file(path):
    """A small stand-in for the readable space, which is too big for the repository: every word somewhere at random, opposites opposed."""
    from naomi.blend import sayable
    rng, names = np.random.default_rng(0), sorted(s for s in sayable("en").called if not s.startswith(("fn.", "new.")))[::12]
    names = sorted({*names, *(f"{w}.01" for w in ("know.v", "say.v", "lamp.n", "garden.n", "barn.n", "antonym.n", "hot.a", "cold.a", "wet.a", "dry.a", "opposition.n"))} & set(sayable("en").called))
    place = np.zeros((len(names), 48), np.float16)
    place[:] = rng.normal(size=place.shape) * 5
    for a, b in (("hot.a.01", "cold.a.01"), ("wet.a.01", "dry.a.01")):
        place[names.index(b), :40] = -place[names.index(a), :40]
    np.savez(path, meanings=np.array(names), names=np.array([f"d{i}" for i in range(48)]), place=place, near=place, kind=np.zeros((len(names), 1), np.int8), qualities=np.int64(40))


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("r")
    sets, keep = {"train": talks(), "new words": talks()}, R.drawn_from
    space_file(d / "space.npz")
    R.drawn_from = lambda *_a, **_k: sets
    try:
        R.pack(str(d / "p.gz"), 3, 3, "", str(d / "space.npz"), 1)
    finally:
        R.drawn_from = keep
    pack = pickle.load(gzip.open(d / "p.gz"))
    c = T.Course(pack, "cpu")
    torch.manual_seed(0)
    net = Maker(len(pack["plain"]["dims"]), pack["plain"]["basic"], width=32)
    with torch.no_grad():
        return c, net, net.remember(T.heard(c.train, slice(None)), c.space), c.train["deed"].long(), c.train["to"].long()


def test_what_is_shown_is_allowed_and_ends_in_the_right_reply(made):
    c, _n, m, deed, to = made
    desks, end = T.shown(m, c.space, deed, to)
    for t, x in enumerate(desks):
        assert may(m, x).gather(1, deed[:, t].clamp(min=0)[:, None])[deed[:, t] >= 0].all()
    assert end.said.all() and {ADD, DROP, WRITE, NAME, TAKE} <= set(deed.flatten().tolist())
    got = (end.how >= 0).sum(1).tolist()
    assert got[0] == 6 and got[1] == 6 and got[3] == 4 and got[5] == 5 and len({tuple(x) for x in tree(end, c.space.near).tolist()}) == 8


def test_points_may_be_a_little_off_and_names_are_no_points(made):
    c, _n, m, deed, to = made
    goal = tree(T.shown(m, c.space, deed, to)[1], c.space.near)
    torch.manual_seed(1)
    assert torch.equal(tree(T.shown(m, c.space, deed, to, blur=0.15)[1], c.space.near), goal)                # the decoder finds the word (in a space as small as this one more blur is too much)
    x = T.shown(m, c.space, deed, to)[1]
    named = x.who >= 0
    assert named.any() and x.point[named].any(-1).all() and (says(x, c.space.near)[named] >= T.NOBODY).all()   # what is known of Anna comes along, so that she can be "she"; she is said by who she is


def test_a_right_point_is_hardly_a_mistake(made):
    c, _n, _m, deed, to = made
    aim = c.space.at[to[deed == WRITE]]
    assert T.written(aim, aim, c.space, c.said).mean() < 0.5


def test_nearly_right_is_not_right(made):
    c, _n, m, deed, to = made
    near, end = c.space.near, T.shown(m, c.space, deed, to)[1]
    goal = tree(end, near)
    for i in range(len(goal)):
        for k in torch.nonzero(end.how[i] >= 0)[:, 0].tolist():
            for change in ("what", "rel", "how"):
                x = copy.deepcopy(end)
                if change == "what":
                    x.who[i, k], x.point[i, k] = -1, near(x.point[i, k][None] * -1 + 0.8)[2][0]
                    if says(x, near)[i, k] == says(end, near)[i, k]:
                        continue
                elif change == "rel":
                    x.rel[i, k] = x.rel[i, k] % 12 + 1
                else:
                    x.how[i, k] = -1
                assert not (tree(x, near)[i] == goal[i]).all()


def test_writing_naming_putting_in_and_taking_away(made):
    c, _n, m, *_ = made
    n, K = len(m.up), m.point.shape[-1]
    one = torch.ones(n, K)
    do = lambda x, deed, to=-1, made=one: act(m, x, torch.full((n,), deed), torch.full((n,), to), made)
    x = do(do(do(begin(m), WORK, 0), JUMP, 1), ADD, 2)
    assert (x.hand == 1).all() and (x.up[:, 1] == 0).all() and (x.rel[:, 1] == 2).all() and (x.how[:, 1] == OPEN).all() and (x.at == 1).all()
    y = do(do(x, WRITE), DONE)
    assert (y.point[:, 1] == 1).all() and not y.point[:, 0].any() and not begin(m).point.any()               # any point at all, and no desk is changed by what comes after it
    y = do(do(y, WORK, 0), WRITE, made=2 * one)
    assert (y.point[:, 0] == 2).all() and (y.how[:, 1] >= 0).all()                                           # what hangs on it stays
    z = do(do(y, DONE), ADD, TOP)
    assert (z.up[:, 2] == -1).all() and (z.at == m.start).all() and (z.been.sum(1) == 1).all()
    e = do(do(do(do(do(z, DONE), WORK, 0), DROP), WORK, 2), DROP)
    ok = may(m, e)
    assert not (e.how >= 0).any() and not e.point.any() and not ok[:, WORK].any() and not ok[:, SAY].any() and ok[:, ADD].all()
    for _ in range(30):                                                                                     # a draft is as large as it has to be
        e = do(do(e, ADD, TOP), DONE)
    assert ((e.how >= 0).sum(1) == 30).all()


def test_all_that_it_goes_by_is_on_the_desk(made):
    c, net, _m, deed, to = made
    i, s = torch.tensor([4]), c.space
    with torch.no_grad():
        m, m1 = (net.eval().remember(T.heard(c.train, k), s) for k in (slice(None), i))
        all_, one = (net.look(x, T.shown(x, s, deed[k], to[k])[0][9], s.kinds) for x, k in ((m, slice(None)), (m1, i)))
    n = m1.up.shape[1]
    for k in ("deed", "made", "new"):
        assert torch.allclose(getattr(all_, k)[4], getattr(one, k)[0], atol=2e-3), k
    assert torch.allclose(all_.jump[4, :n].exp(), one.jump[0].exp(), atol=1e-4)


def test_it_learns_to_write_what_nobody_has_said(made):
    c, net, _m, deed, to = made
    n, s = copy.deepcopy(net).train(), c.space
    at, gen, opt, deeds, off = torch.nonzero(deed >= 0), torch.Generator().manual_seed(0), torch.optim.AdamW(n.parameters(), lr=3e-3), [], []
    for _ in range(60):
        m = n.remember(T.heard(c.train, slice(None)), s)
        desks, _e = T.shown(m, s, deed, to, 0.3)
        i, t = at[torch.randint(len(at), (128,), generator=gen)].T
        o = n.look(T.pick(m, i), T.join(desks, (t, i)), s.kinds)
        w = deed[i, t] == WRITE
        a, b = -n.of_deed(o, deed[i, t], to[i, t]).mean(), T.written(o.made[w], s.at[to[i, t][w]], s, c.said).mean()
        opt.zero_grad()
        (a + b).backward()
        still = [k for k, p in n.named_parameters() if k not in ("under.bias", "which.bias", "first.bias") and (p.grad is None or not torch.isfinite(p.grad).all())]
        assert not still, still
        opt.step()
        deeds.append(float(a)), off.append(float(b))
    assert np.mean(deeds[-5:]) < 0.7 * np.mean(deeds[:5]) and np.mean(off[-5:]) < 0.5 * np.mean(off[:5])
    end, took, _s = n.eval().go(m, 30, s.kinds, torch.Generator().manual_seed(1))                            # trying things out breaks nothing
    assert int(took.max()) <= 30


def test_nothing_in_view_says_the_opposite_and_words_kept_back_are_nowhere_in_the_practice():
    train, test, (tr, te) = R.of_opposites(20, 20)
    met = {w for p in tr for w in p}
    assert len(te) >= 10 and not met & {w for p in te for w in p}
    make, out, left = R.numbered({"train": train[:2], "opposites nobody said": test[:3]}, R.trees_of({"a": train[:2] + test[:3]}, "", 1))
    for v in out.values():
        for p, got in v:
            for t, g in zip(p, got):
                word = dict(t.reply.fill)["i"].word
                assert g["deeds"] and word in g["say"] and word not in g["words"]
                want = g["want"][g["say"].index(word)][0]
                assert want - R.SOMEBODY not in g["row"]


def test_puzzles_are_turned_into_replies_of_its_own():
    import steps
    told, sets = steps.Told(), steps.make(14, 7, seed=3)
    gs = [(k, told(t)) for ps in sets.values() for k, _s, p in ps for t in p]
    most = max(len(g["deeds"]) for _k, g in gs)
    d = R.together([{f: g[f] for f in ("row", "mix", "who", "rel", "up", "turn", "source")} for _k, g in gs], None, 1)
    d.update({f: np.array([[x[i] for x in g["deeds"]] + [-1] * (most - len(g["deeds"])) for _k, g in gs], dtype=np.int16) for i, f in enumerate(("deed", "to"))})
    out = R.of_puzzles({"train": d, "tests": {}, "train kinds": []})["train"]
    assert not (out["turn"] >= R.FROM).any() and (out["turn"] >= 0).any() and ((out["source"] == ASKED) | (out["source"] == 0) | (out["turn"] >= 0)).all()
    for i, (kind, g) in enumerate(gs):
        deeds = [(x, y) for x, y in zip(out["deed"][i].tolist(), out["to"][i].tolist()) if x >= 0]
        assert deeds[-1][0] == SAY and all(out["turn"][i][y] >= 0 for x, y in deeds if x == JUMP)
        last = [x for x in deeds if x[0] in (WRITE, NAME)][-1]
        assert last[0] == NAME if g["say_who"][0] >= 0 else last == (WRITE, g["say_row"][0])


def test_ways_are_right_for_all_kinds_of_talks():
    """``Replies.finish`` checks every way against the reply; here that it finds one for all kinds."""
    sets = {"train": R.drawn_from(24, 1)["train"]}
    _make, out, left = R.numbered(sets, R.trees_of(sets, "", 1))
    assert left["train"] == (0, 0)


def test_what_was_made_ready_before_is_the_same_and_folded_right(made, tmp_path):
    """The clauses that the rented machine reads from a file, looked up where they were bound once, are those that binding each word where it hangs gives"""
    import train_clause as C
    from clauses import CODES, ROLES
    from naomi.clause import SLOTS, ClauseNet
    from naomi.folding import bind
    a = C.Talks(made[0].pack, "cpu")
    C.prepared([a, a], tmp_path / "ready.gz", [0, 1, 2], [])
    b = C.ready(pickle.load(gzip.open(tmp_path / "ready.gz")), "cpu")[1]
    ids, mix, D = torch.arange(len(a.train.fine)), torch.randperm(CODES), a.train
    names = list(D.paths)
    for part in range(3):
        x, y = D.folded(part, ids, mix)[0], b.train.folded(part, ids, mix)[0]
        assert torch.allclose(x, y, atol=1e-6)
        z = torch.zeros_like(x)
        for t, k, slot, path, row, who, _w, _n, src in D.rows[part].tolist():
            v = a.c.space.at[row] + D.code[mix[who]] if who >= 0 else a.c.point(torch.tensor([src]))[0] if part == 2 else a.c.lies[row]
            z[t, k, slot, int(path > 0)] += bind(v[None].float(), D.turn, torch.tensor([list(names[path]) or [0]]))[0]
        assert torch.allclose(x, z, atol=1e-5) and x.shape[2] == ROLES
    net = C.begun(a.c.space.near, [0, 1, 2], a.c.space, wide=32)
    q = C.reading(D, ids, mix)
    assert torch.allclose(net.whole(q[0]), q[4], atol=1e-5) and torch.allclose(net.whole(q[1][:, -1]), q[5][:, -1], atol=1e-5)
    assert set(C.score(net, *b.tests["new words"])[0]) >= {"right", "both"}
    s = C.read(net, *q)
    assert net.picked(net.say(s), s.tag).shape == q[0].shape


def test_with_every_pick_right_the_right_reply_comes_out(made):
    """What is learned from is enough: from the parts that are to be picked, and the smaller clauses in their slots, each clause of each reply is put together as it was"""
    import train_clause as C
    from clauses import CODES
    from naomi.clause import SLOTS
    a = C.Talks(made[0].pack, "cpu")
    D, near = a.train, a.c.space.near
    net = C.begun(near, [0, 1, 2], a.c.space, wide=32)
    ids, mix = torch.arange(len(D.fine))[D.fine], torch.randperm(CODES)
    every = D.folded(3, ids, mix)[0][:, :, :SLOTS]
    stands, at = D.stands(ids, every.shape[1])
    inner = torch.zeros(*every.shape[:2], SLOTS, dtype=torch.bool)
    for b, c in (stands >= 0).nonzero().tolist():
        inner[b, stands[b, c], at[b, c]] = True
        assert torch.allclose(net.whole(every[b, c][None])[0], every[b, stands[b, c], at[b, c]], atol=1e-5)
    of, k = ((every[:, :, 0, 0] ** 2).sum(-1) > 1e-6).nonzero(as_tuple=True)
    tag = torch.full((len(ids),), 3)
    s = C.read(net, *C.reading(D, ids, mix))
    p = C.right(net, every[of, k], inner[of, k], net.say(s, tag).sources, of, tag)
    src = net.say(s, tag).sources[of[p["n"]]]
    whence = torch.where(p["fits"].any(-1), p["fits"].float().argmax(-1), src.shape[2])
    out = net.put_together(src, p["to"], whence, p["form"], p["answers"], p["tag"])
    assert len(out) and torch.allclose(out, every[of, k][p["n"], p["slot"]], atol=0.15)
    s = C.all_loss(net, D, ids, mix, s, tag, 0.2, near.big[:8].float())
    assert all(torch.isfinite(v) for v in s.values()) and {"form", "whence", "own", "smaller", "answers", "there"} <= set(s)


def test_a_word_that_is_another_is_the_same_other_all_through_a_talk(made):
    import train_clause as C
    from clauses import CODES
    from shared import words_free
    from train_clause import word_of
    a = C.Talks(made[0].pack, "cpu")
    D, V = a.train, len(a.c.space.near.big)
    word = word_of(D)
    words_free(D, word, lambda m: (), ["person.n.01"] + ["x.n.01"] * (V - 1))
    D.free[:] = True                                            # so few talks: all words are met too often
    D.ready("cpu")
    ids, mix = torch.nonzero(D.plain)[:, 0], torch.arange(CODES)
    before = [D.folded(p, ids, mix, p < 2) for p in range(3)]
    torch.manual_seed(0)
    D.others_for(len(ids), 1.0)
    after = [D.folded(p, ids, mix, p < 2) for p in range(3)]
    D.others_for(0)
    K, big, changed = a.c.space.basic, a.c.space.near.big.float(), 0
    for t in range(len(ids)):
        to = {}
        for p in range(3):
            x, y = before[p][0][t, :, :, 0, K:], after[p][0][t, :, :, 0, K:]
            for c, r in torch.nonzero((x ** 2).sum(-1) > 0.1).tolist():
                far, m = ((big - x[c, r]) ** 2).sum(1).min(0)
                far2, n = ((big - y[c, r]) ** 2).sum(1).min(0)
                if far < 1e-3:
                    assert far2 < 1e-3 and to.setdefault(int(m), int(n)) == int(n)
                    changed += int(m) != int(n)
    assert changed > 0 and all(torch.equal(x[0], D.folded(p, ids, mix)[0]) for p, x in enumerate(before))
