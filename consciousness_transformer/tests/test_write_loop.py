"""The WRITE loop: labels, pointers, thinking and saving. Small networks; no claim about what it learns."""
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from derive_problems import BREAKS, Generator, answer_nodes, next_moves  # noqa: E402
from naomi.memory import LAYER_CURRENT, Memory  # noqa: E402
from naomi.reader import _sense_space  # noqa: E402
from naomi.statements import STATUS_HYPOTHESIS, STATUS_VERIFIED, sense_of  # noqa: E402
from naomi.write_loop import (ABSTAIN, ANSWER, VEC_NO_OPERATORS, VEC_RANDOM, WRITE, Featurizer, SenseTable, WriteLoop,  # noqa: E402
                              answer_from_memory, collate, think, write_target)
from train_write_loop import RELATIONS, examples, without_rules  # noqa: E402


@pytest.fixture(scope="module")
def usvs():
    return _sense_space()


def small(usvs, **kw):
    torch.manual_seed(0)
    return WriteLoop(len(usvs.axes), len([a for a in usvs.axes if ":" not in a]), RELATIONS, width=32, layers=2, heads=4, drop=0.0, **kw)


def solve(p):
    n = 0
    while (m := next_moves(p))[0].kind == "WRITE":
        assert p.web.write(m[0].tree, m[0].premises).status == STATUS_VERIFIED
        n += 1
    return m[0].kind, n


@pytest.mark.parametrize("depth", [0, 1, 2, 3, 5])
def test_answerable_problems_need_exactly_their_depth(usvs, depth):
    g = Generator(usvs, seed=depth)
    for _ in range(10):
        p = g.problem(depth)
        assert bool(answer_nodes(p.web, p.question)) == (depth == 0)
        assert solve(p) == ("ANSWER", depth)
        sid, idx = answer_nodes(p.web, p.question)[0]
        assert len(p.web.trace(sid)) >= 1 + 2 * (depth > 0)


@pytest.mark.parametrize("kind", BREAKS)
def test_broken_problems_have_no_answer(usvs, kind):
    g = Generator(usvs, seed=3)
    for _ in range(10):
        assert solve(g.problem(2, kind))[0] == "ABSTAIN"
    assert solve(without_rules(g.problem(2)))[0] == "ABSTAIN"


def test_targets_rebuild_the_statement_they_came_from(usvs):
    g = Generator(usvs, seed=5)
    fz = Featurizer(SenseTable(usvs), RELATIONS)
    for _ in range(10):
        p = g.problem(2)
        move = next_moves(p)[0]
        a = fz(p.web, p.question)
        from naomi.write_loop import write_target
        t = write_target(a, move.tree, move.premises, fz)
        assert [a.sids[k] for k in t.premises] == list(move.premises)
        assert a.general[t.premises[0]] and not a.general[t.premises[1:]].any()
        assert sense_of(a.nodes[int(t.head.argmax())]) == sense_of(move.tree.root)
        assert all(w.any() and not w[0] for _r, w in t.args)


def _batch(usvs, fz, n=6, seed=0):
    g, r, pairs = Generator(usvs, seed=seed), random.Random(seed), []
    for i in range(n):
        pairs += examples(g.problem(i % 3, "missing_fact" if i % 4 == 3 else "answerable"), fz, r, False)
    return pairs


def test_loss_reaches_every_parameter(usvs):
    fz = Featurizer(SenseTable(usvs), RELATIONS)
    pairs = _batch(usvs, fz)
    assert {t.action for _a, t in pairs} == {WRITE, ANSWER, ABSTAIN}
    m = small(usvs)
    loss, _ = m.loss(collate([a for a, _ in pairs], [t for _, t in pairs]), fz.table)
    loss.backward()
    assert torch.isfinite(loss)
    assert not [n for n, p in m.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]


def test_padding_does_not_change_the_choice(usvs):
    fz = Featurizer(SenseTable(usvs), RELATIONS)
    arr = [a for a, _ in _batch(usvs, fz)]
    m = small(usvs).eval()
    whole = m.read(collate(arr), fz.table)[0]
    for i, a in enumerate(arr):
        torch.testing.assert_close(m.read(collate([a]), fz.table)[0][0], whole[i, :len(a.vec)], atol=2e-4, rtol=2e-3)


def test_overfits_and_then_thinks_its_way_to_the_answer(usvs):
    """The greedy loop follows what training taught: same states, same decoder path."""
    fz = Featurizer(SenseTable(usvs), RELATIONS)
    def fresh():
        g = Generator(usvs, seed=11)
        return [g.problem(d) for d in (0, 1, 2, 1)] + [g.problem(1, "missing_rule")]
    r = random.Random(0)
    pairs = [x for p in fresh() for x in examples(p, fz, r, False)]
    b = collate([a for a, _ in pairs], [t for _, t in pairs])
    m = small(usvs)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    for _ in range(500):
        opt.zero_grad()
        loss, _ = m.loss(b, fz.table)
        loss.backward()
        opt.step()
    ps = fresh()
    res = think(m, [p.web for p in ps], [p.question for p in ps], fz)
    assert [None if x.answer is None else sense_of(x.answer) for x in res] == [p.answer for p in ps]
    assert [len(x.written) for x in res[:4]] == [0, 1, 2, 1]
    assert not any(x.stalled for x in res)
    assert all(p.web.items[s].status == STATUS_VERIFIED for p, x in zip(ps, res) for s in x.written)


def test_an_answer_resting_on_a_guess_is_withheld(usvs):
    g = Generator(usvs, seed=2)
    p = g.problem(1)
    fz = Featurizer(SenseTable(usvs), RELATIONS)
    move = next_moves(p)[0]
    bad = p.web.write(move.tree, move.premises[:1])
    assert bad.status == STATUS_HYPOTHESIS
    a = fz(p.web, p.question)
    spot = next(i for i, n in enumerate(a.nodes) if n is not None and a.stmt[i] < len(a.sids) and a.sids[a.stmt[i]] == bad.sid and sense_of(n) == p.answer)

    class Fixed(WriteLoop):
        def act_greedy(self, b, table):
            one = torch.zeros(1, dtype=torch.long)
            return one + ANSWER, torch.zeros(1, 5).long(), one, torch.zeros(1, 4, 2).long(), one + spot

    m = Fixed(len(usvs.axes), 48, RELATIONS, width=32, layers=1, heads=4)
    (r,) = think(m, [p.web], [p.question], fz)
    assert r.guess and r.answer is None
    (r,) = think(m, [p.web], [p.question], fz, allow_guess=True)
    assert r.guess and sense_of(r.answer) == p.answer


@pytest.mark.parametrize("retries", [0, 1])
def test_a_thought_that_fails_the_check_can_be_drawn_again(usvs, retries):
    """With retries the failed thought is withdrawn and does not cost a step; without, it stays as a hypothesis."""
    p = Generator(usvs, seed=2).problem(1)
    fz = Featurizer(SenseTable(usvs), RELATIONS)
    move = next_moves(p)[0]

    class Scripted(WriteLoop):
        def act_greedy(self, b, table, loose=None):
            t = write_target(fz(p.web, p.question), move.tree, move.premises, fz)
            stop, good = b.spad.shape[1], loose is not None and bool(loose[0])
            prem = (t.premises if good else t.premises[:1]) + [stop] * 5
            args = [[r, int(w.argmax())] for r, w in t.args] + [[0, 0]] * 4
            return (torch.zeros(1).long() + WRITE, torch.tensor([prem[:5]]), torch.tensor([int(t.head.argmax())]),
                    torch.tensor([args[:4]]), torch.zeros(1).long())

    m = Scripted(len(usvs.axes), 48, RELATIONS, width=32, layers=1, heads=4)
    (r,) = think(m, [p.web], [p.question], fz, max_steps=1, retries=retries)
    assert [p.web.items[s].status for s in r.written] == [STATUS_VERIFIED if retries else STATUS_HYPOTHESIS]
    assert r.steps == 1


def test_an_answer_that_does_not_fit_the_question_is_withheld(usvs):
    p = Generator(usvs, seed=6).problem(2)
    fz = Featurizer(SenseTable(usvs), RELATIONS)
    a = fz(p.web, p.question)
    spots = [i for i, n in enumerate(a.nodes) if n is not None and a.stmt[i] < len(a.sids) and not a.general[a.stmt[i]]]

    class Fixed(WriteLoop):
        def act_greedy(self, b, table):
            one = torch.zeros(1, dtype=torch.long)
            return one + ANSWER, torch.zeros(1, 5).long(), one, torch.zeros(1, 4, 2).long(), one + self.spot

    m = Fixed(len(usvs.axes), 48, RELATIONS, width=32, layers=1, heads=4)
    for m.spot in spots:            # nothing given answers it directly
        assert think(m, [p.web], [p.question], fz)[0].answer is None


def test_answers_only_come_from_statements_never_the_question_or_a_general_one(usvs):
    fz = Featurizer(SenseTable(usvs), RELATIONS)
    p = Generator(usvs, seed=4).problem(2)
    a = fz(p.web, p.question)
    b = collate([a])
    for i in torch.nonzero(b.grounded[0]).flatten().tolist():
        assert a.stmt[i] < len(a.sids) and not a.general[a.stmt[i]]


def test_controls_keep_identity_and_drop_meaning(usvs):
    from naomi.types import Node
    n = lambda s: Node("OBJECT", s, 0, s, "NOUN", senses=[s])
    def cos(t, a, b):
        v = t.dense(torch.tensor([t.row(n(a)), t.row(n(b))]), "cpu")
        return float(v[0] @ v[1])
    real, rnd, ops = SenseTable(usvs), SenseTable(usvs, VEC_RANDOM), SenseTable(usvs, VEC_NO_OPERATORS)
    assert cos(real, "dog.n.01", "animal.n.01") > 0.1 > abs(cos(rnd, "dog.n.01", "animal.n.01"))
    assert cos(rnd, "dog.n.01", "dog.n.01") == pytest.approx(1.0, abs=1e-4)
    some, any_ = n("fn.en.someone.1"), n("fn.en.anyone.1")
    assert np.array_equal(ops.operator_dims(some), ops.operator_dims(some))
    assert real.operator_dims(some) @ real.operator_dims(any_) > 1.0 > ops.operator_dims(some) @ ops.operator_dims(any_) - 3
    assert not np.array_equal(ops.operator_dims(some), real.operator_dims(some))


def test_checkpoint_matches_axes_by_name(usvs, tmp_path):
    m = small(usvs)
    m.save(tmp_path / "m.pt", usvs)
    back, _ = WriteLoop.load(tmp_path / "m.pt", usvs)
    assert torch.equal(back.concept.weight, m.concept.weight)

    class Reordered:
        axes = usvs.axes[::-1][:-1] + ["new:axis"]
        fingerprint = "other"
    with pytest.warns(RuntimeWarning, match="by name"):
        back, _ = WriteLoop.load(tmp_path / "m.pt", Reordered)
    assert torch.equal(back.concept.weight[:, 0], m.concept.weight[:, -1])
    assert not back.concept.weight[:, -1].any()


def test_thoughts_are_kept_in_memory_with_their_trace(usvs):
    p = Generator(usvs, seed=8).problem(1)
    mem = Memory(usvs=usvs)
    for s in p.web.live():
        mem.store(s.tree, provenance={"confidence": s.confidence, "source_id": s.source_id})
    before = len(mem.trees())
    move = next_moves(p)[0]
    fz = Featurizer(SenseTable(usvs), RELATIONS)
    script = iter([WRITE, ANSWER])

    class Scripted(WriteLoop):
        """Plays the known right moves, so this tests the plumbing and not the learning."""
        def act_greedy(self, b, table):
            act = next(script)
            one, prem, args = torch.zeros(1).long(), torch.full((1, 5), 99), torch.zeros(1, 4, 2).long()
            a = seen[-1]
            if act == WRITE:
                from naomi.write_loop import write_target
                t = write_target(a, move.tree, move.premises, fz)
                prem[0, :len(t.premises)] = torch.tensor(t.premises)
                for j, (r, w) in enumerate(t.args):
                    args[0, j] = torch.tensor([r, int(w.argmax())])
                return one, prem, one + int(t.head.argmax()), args, one
            # The answer inside the thought just written: the same word may also stand in someone else's statement.
            hit = next(i for i, n in enumerate(a.nodes) if n is not None and a.stmt[i] == len(a.sids) - 1 and sense_of(n) == p.answer)
            return one + ANSWER, prem, one, args, one + hit

    seen = []
    class Spy(Featurizer):
        def __call__(self, web, q):
            seen.append(super().__call__(web, q))
            return seen[-1]
    spy = Spy(fz.table, RELATIONS)
    m = Scripted(len(usvs.axes), 48, RELATIONS, width=32, layers=1, heads=4)
    ans = answer_from_memory(m, mem, p.question, spy, limit=None)      # the script knows the statement numbers of the whole web
    assert ans.stated and sense_of(next(n for n in ans.support.root.children if n.rel != "SUBJECT")) == p.answer
    new = [r for r in mem.trees() if mem.trust_of(r.nid).premises]
    assert len(mem.trees()) == before + 1 and len(new) == 1 and new[0].layer == LAYER_CURRENT
    assert len(ans.trace) == 1 + len(move.premises)
    assert not answer_from_memory(m, Memory(usvs=usvs), p.question, spy).stated


def test_derived_thoughts_do_not_give_away_the_person_asked_about(usvs):
    """If only the person asked about ever had derived statements, "use the newest thought" would be a shortcut."""
    g = Generator(usvs, seed=21)
    others = 0
    for _ in range(60):
        p = g.problem(2)
        d = [s for s in p.web.live() if s.premises]
        assert all(s.status == STATUS_VERIFIED for s in d)
        subjects = {dict(s.clause(p.web.ops).args)["SUBJECT"].lemma for s in d}
        assert p.who not in subjects
        others += bool(subjects)
    assert others > 25
