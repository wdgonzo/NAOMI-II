"""The loop: it names no dimension, it only gets storage, and its answers are pointers."""
import ast
import json
import random
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from naomi import loop as L
from naomi.loop import Batch, Loop
from naomi.reader import _sense_space

ROOT = Path(__file__).resolve().parents[1]


def test_no_dimension_is_named_in_the_loop():
    """What NOT, MAYBE or BEFORE does is for training to find out. The only place their names may stand is data."""
    names = {a for a in _sense_space().axes if ":" not in a}
    tree = ast.parse((ROOT / "src" / "naomi" / "loop.py").read_text())
    doc = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body
           and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    said = {w for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc for w in re.findall(r"[A-Z_]+", n.value)}
    said |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not said & (names - {"I"}), said & names


def test_the_loop_imports_no_rules():
    src = (ROOT / "src" / "naomi" / "loop.py").read_text()
    assert set(re.findall(r"^\s*from \.(\w+) import", src, re.M)) <= {"tree", "types", "memory"}


@pytest.fixture(scope="module")
def made():
    from train_loop import USUAL, Maker
    mk = Maker(_sense_space())
    return mk, mk.many(12, 5, **USUAL)


def test_every_word_reaches_the_loop(made):
    from naomi.tree import token_nodes
    mk, items = made
    for p, g in items:
        trees = [mk.read(s)[0][0] for s in [*p.story, p.question]]
        least = 1 + len(mk.graph.answers) + sum(len(token_nodes(t)) for t in trees)
        assert len(g.words) >= least and (len(g.words) == least or len(g.weight) > len(trees))        # more only where readings differ


def test_answers_are_pointers_and_stopping_adds_up(made):
    mk, items = made
    u = _sense_space()
    m = L.Loop(len(u.axes), L.function_axes(u), width=32, heads=4).eval()
    b = L.Batch([g for _p, g in items], mk.graph.points)
    o = m(b, 4, len(mk.graph.answers))
    assert torch.allclose(o.stop.sum(0), torch.ones(len(items)), atol=1e-5)
    assert torch.allclose(o.how.exp().sum(-1), torch.ones(4, len(items)), atol=1e-4)
    n = b.n
    assert (o.what.exp()[:, :, : 1 + len(mk.graph.answers)] < 1e-6).all() and o.what.shape[-1] == n
    loss, _ = m.loss(o, b)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for k, p in m.named_parameters())
    assert m.part_q.weight.grad.abs().sum() > 0 and m.tone.weight.grad.abs().sum() > 0        # the thoughts are taught by the answer


@pytest.mark.parametrize("kw", [{}, {"thoughts": 3, "carry": False}])
def test_saved_and_loaded_it_answers_the_same(made, tmp_path, kw):
    mk, items = made
    u = _sense_space()
    m = L.Loop(len(u.axes), L.function_axes(u), width=32, heads=4, **kw).eval()
    m.save(tmp_path / "m.pt", u)
    m2, _ = L.Loop.load(tmp_path / "m.pt", u)
    b = L.Batch([g for _p, g in items], mk.graph.points)
    assert torch.allclose(m(b, 3, 4).how, m2(b, 3, 4).how, atol=5e-2)


# ------------------------------------------------------------------ the worlds that teach it
def test_worlds_are_right():
    from puzzles import MAYBE, NO, UNKNOWN, YES, Words, make, text_of
    rng, w = random.Random(0), Words()
    w.dress = None                              # said plainly, so that the frames can be compared
    seen = set()
    for _ in range(1500):
        p = make(rng, w)
        seen.add((p.kind, p.how))
        said, q = " ".join(text_of(s) for s in p.story), text_of(p.question)
        assert all(x in said or x + "s" in said for x in p.what)
        if p.how in (NO, UNKNOWN):
            assert not p.what
        if p.kind == "acts" and p.question.frame.startswith("Who"):
            v, x = p.question.get("v"), p.question.get("x")
            told = [s for s in p.story if dict(s.fill).get("v") == v and dict(s.fill).get("x") == x]
            assert len(told) == 1 and (p.how == YES) == (told[0].frame in w.frames["act"] + w.frames["pas"])
    assert {k for k, _h in seen} == {"things", "rules", "order", "acts", "deeds", "whom", "unclear"} and {h for _k, h in seen} == {YES, NO, MAYBE, UNKNOWN}


def test_new_words_are_new():
    from puzzles import Words
    a, b = Words("train"), Words("new")
    for f in ("names", "things", "places", "states"):
        assert not set(getattr(a, f)) & set(getattr(b, f)) and getattr(b, f)


def test_a_mistake_that_costs_more_makes_it_say_less():
    from types import SimpleNamespace
    from naomi.loop import worth_of
    p = torch.tensor([[.95, 0, 0, .05], [.7, 0, 0, .3], [.4, 0, 0, .6], [.1, 0, 0, .9], [0, 0, 1., 0]])
    o = SimpleNamespace(how=torch.log(p + 1e-9)[None], what=torch.zeros(1, 5, 3), stop=torch.ones(1, 5))
    say = (lambda kind: Loop.answers(None, o, worth_of(kind))[0].tolist())
    assert say("normal") == [0, 2, 2, 3, 2]             # claims, guesses, guesses, does not know; a real "maybe" stays one
    assert say("careful") == [0, 2, 3, 3, 2]


def test_reading_once_gives_the_same_shapes():
    from puzzles import ReadPuzzles
    from train_loop import USUAL, Maker
    import random
    mk = Maker(_sense_space())
    b = Batch([g for _p, g in mk.many(3, 5, **USUAL)], mk.graph.points)
    kw = dict(width=32, heads=4, thoughts=2, carry=False)
    from naomi.loop import function_axes
    n = len(mk.graph.points.usvs.axes), function_axes(mk.graph.points.usvs)
    o, r = Loop(*n, **kw)(b, 3, 4), Loop(*n, once=True, **kw)(b, 3, 4)
    assert [getattr(o, k).shape for k in ("how", "what", "stop", "parts", "tone")] == [getattr(r, k).shape for k in ("how", "what", "stop", "parts", "tone")]
    assert torch.allclose(r.stop.sum(0), torch.ones(3))


def test_every_reading_reaches_the_loop_and_it_can_choose():
    from naomi.loop import function_axes
    from naomi.reader import Reader
    from naomi.loop import Grapher, answers_of
    u, rd = _sense_space(), Reader()
    g = Grapher(u, answers_of("en"))
    r = rd.read("Anna saw the man with the telescope.")
    x = g([[(r.tree, r.sure), *r.others]], rd.read("Who has the telescope?").tree)
    assert x.words.count("telescope") == 2 and len(x.weight) == 1 + 1 + len(r.others)      # shared words are there once
    x.how = 0
    b = Batch([x], g.points)
    m = Loop(len(u.axes), function_axes(u), width=32, heads=4, thoughts=2, carry=False, once=True, back=2)
    up = m.tied(b.way_weight, b, m.rel)[0][0, 0]
    at = {w: float(up[x.words.index("with"), x.words.index(w)]) for w in ("see", "man")}
    assert abs(sum(at.values()) - 1) < 1e-4 and min(at.values()) > 0.1                      # both ways, by their weight
    o = m(b, 4, 4)
    assert len(o.ways) == 1 + len(o.redone) == 2
    for w in o.ways:
        assert abs(float(w[:len(r.others) + 1].sum()) - 1) < 1e-4
