"""The loop: it names no dimension, it only gets storage, and its answers are pointers."""
import ast
import json
import random
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from naomi import mind as L
from naomi.mind import Batch, Mind
from naomi.reader import _sense_space

ROOT = Path(__file__).resolve().parents[1]


def test_no_dimension_is_named_in_the_loop():
    """What NOT, MAYBE or BEFORE does is for training to find out. The only place their names may stand is data."""
    names = {a for a in _sense_space().axes if ":" not in a}
    tree = ast.parse((ROOT / "src" / "naomi" / "mind.py").read_text())
    doc = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body
           and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    said = {w for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc for w in re.findall(r"[A-Z_]+", n.value)}
    said |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not said & (names - {"I"}), said & names


def test_the_loop_imports_no_rules():
    src = (ROOT / "src" / "naomi" / "mind.py").read_text()
    assert set(re.findall(r"^\s*from \.(\w+) import", src, re.M)) <= {"tree", "types", "memory"}


@pytest.fixture(scope="module")
def made():
    from train_mind import USUAL, Maker
    mk = Maker(_sense_space())
    return mk, mk.many(12, 5, **USUAL)


def test_every_word_reaches_the_loop(made):
    from naomi.tree import token_nodes
    mk, items = made
    for p, g in items:
        trees = [mk.read(s) for s in [*p.story, p.question]]
        assert len(g.words) == 1 + len(mk.graph.answers) + sum(len(token_nodes(t)) for t in trees)


def test_answers_are_pointers_and_stopping_adds_up(made):
    mk, items = made
    u = _sense_space()
    m = L.Mind(len(u.axes), L.function_axes(u), width=32, heads=4).eval()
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
    m = L.Mind(len(u.axes), L.function_axes(u), width=32, heads=4, **kw).eval()
    m.save(tmp_path / "m.pt", u)
    m2, _ = L.Mind.load(tmp_path / "m.pt", u)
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
    assert {k for k, _h in seen} == {"things", "rules", "order", "acts", "deeds", "whom", "unclear", "settled"} and {h for _k, h in seen} == {YES, NO, MAYBE, UNKNOWN}


def test_new_words_are_new():
    from puzzles import Words
    a, b = Words("train"), Words("new")
    for f in ("names", "things", "places", "states"):
        assert not set(getattr(a, f)) & set(getattr(b, f)) and getattr(b, f)


def test_a_mistake_that_costs_more_makes_it_say_less():
    from types import SimpleNamespace
    from naomi.mind import worth_of
    p = torch.tensor([[.95, 0, 0, .05], [.7, 0, 0, .3], [.4, 0, 0, .6], [.1, 0, 0, .9], [0, 0, 1., 0]])
    o = SimpleNamespace(how=torch.log(p + 1e-9)[None], what=torch.zeros(1, 5, 3), stop=torch.ones(1, 5))
    say = (lambda kind: Mind.answers(None, o, worth_of(kind))[0].tolist())
    assert say("normal") == [0, 2, 2, 3, 2]             # claims, guesses, guesses, does not know; a real "maybe" stays one
    assert say("careful") == [0, 2, 3, 3, 2]


def test_reading_once_gives_the_same_shapes():
    from puzzles import ReadPuzzles
    from train_mind import USUAL, Maker
    import random
    mk = Maker(_sense_space())
    b = Batch([g for _p, g in mk.many(3, 5, **USUAL)], mk.graph.points)
    kw = dict(width=32, heads=4, thoughts=2, carry=False)
    from naomi.mind import function_axes
    n = len(mk.graph.points.usvs.axes), function_axes(mk.graph.points.usvs)
    o, r = Mind(*n, **kw)(b, 3, 4), Mind(*n, once=True, **kw)(b, 3, 4)
    assert [getattr(o, k).shape for k in ("how", "what", "stop", "parts", "tone")] == [getattr(r, k).shape for k in ("how", "what", "stop", "parts", "tone")]
    assert torch.allclose(r.stop.sum(0), torch.ones(3))


def test_every_reading_reaches_the_loop_and_it_can_choose():
    from naomi.mind import function_axes
    from naomi.reader import Reader
    from naomi.mind import Grapher, answers_of
    u, rd = _sense_space(), Reader()
    g = Grapher(u, answers_of("en"))
    r = rd.read("Anna saw the man with the telescope.")
    x = g([r.tree], rd.read("Who has the telescope?").tree)
    assert x.words.count("telescope") == 2 and len(x.weight) == len(x.edges) > len(x.words) - 5
    x.how = 0
    b = Batch([x], g.points)
    m = Mind(len(u.axes), function_axes(u), width=32, heads=4, thoughts=2, carry=False, once=True, back=2)
    up = m.tied(b.way_weight, b, m.rel)[0][0, 0]
    at = {w: float(up[x.words.index("with"), x.words.index(w)]) for w in ("see", "man")}
    assert sum(at.values()) > 0.9 and min(at.values()) > 0.1                      # both ways, by their weight, and a little for what is hardly possible
    o = m(b, 4, 4)
    assert len(o.ways) == 1 + len(o.redone) == 2
    for w in o.ways:
        assert torch.allclose(torch.zeros(b.n_choices).index_add(0, b.way_of, w)[b.way_of], torch.ones(len(w)), atol=1e-4)        # every word hangs somewhere, once


<<<<<<< HEAD
def test_stories_read_after_a_break_are_found_again(tmp_path):
    import pickle
    from stories import stories_read
    f = tmp_path / "x.part"
    f.write_bytes(pickle.dumps(("train", ("one",)), protocol=5) + pickle.dumps(("train", ("broken off", "x" * 200)), protocol=5)[:-50])
    assert [x[0] for _p, x in stories_read(str(f), mend=True)] == ["one"]
    with open(f, "ab") as g:
        pickle.dump(("train", ("two",)), g, protocol=5)
    assert [x[0] for _p, x in stories_read(str(f))] == ["one", "two"]
=======
def test_a_word_of_many_shares_is_compared_as_few_points():
    """All points are compared with all: the exact shares of its parts of speech must not make every single word of a story its own."""
    from naomi.mind import Grapher, answers_of
    from naomi.reader import make_node
    g = Grapher(_sense_space(), answers_of("en"))
    noun, verb = (make_node("OBJECT", "watch", 1, p, strict_pos=True) for p in ("NOUN", "VERB"))
    seen = set()
    for k in range(200):
        noun.also = [(0.001 + 0.002 * k, verb.lemma, list(verb.senses))]
        rows, share, mixed = g.meaning(noun)
        assert len(rows) == len(noun.senses) + len(verb.senses) and abs(sum(share) - 1) < 1e-6
        assert abs(sum(share[len(noun.senses):]) - noun.also[0][0]) < 1e-6          # what it is given to choose from is exact
        seen.add(mixed)
    assert len(seen) == 3 and 0 not in seen
    noun.senses, noun.form = [], {"BEFORE": 1.0}        # unknown as a noun, in a form that says something: what else it may be stays
    assert len(g.meaning(noun)[0]) == 1 + len(verb.senses)


def test_the_model_kept_is_not_the_most_silent():
    from train_mind import chosen
    silent, tries = ({"pick": {"right": .8, "word": .7}, "pick stories": {"right": r, "word": w}} for r, w in ((.33, .05), (.25, .30)))
    assert chosen(tries) > chosen(silent)


def test_a_story_says_the_same_of_a_thing_all_through():
    from puzzles import Words, data, make, text_of
    rng, w, likes = random.Random(2), Words(), "|".join(data()["dress"]["nouns"]["x"])
    for _ in range(1500):
        said = [text_of(s) for s in make(rng, w).story]
        like = {}
        for a, x in re.findall(rf"\b({likes}) (\w+)", " ".join(said)):
            assert like.setdefault(x, a) == a, said
        assert not any(re.match(r"((Then|Later|Afterwards|After that) )?(her|him)\b", s, re.I) for s in said), said


def test_what_the_question_says_is_no_answer():
    from naomi.reader import make_node
    from naomi.types import Tree
    from stories import not_said
    q = make_node("ROOT", "pretended", 0, "VERB")
    q.children = [make_node("SUBJECT", "queen", 1, "NOUN")]
    assert not_said(Tree("", q), ["pretend", "ill"]) == ["ill"] and not_said(Tree("", q), ["queen"]) == []


def test_a_word_of_a_puzzle_may_be_all_that_it_may_be(made):
    from naomi.tree import walk
    from puzzles import Who, say, Draw
    mk, _items = made
    t = mk.read(say(Draw(mk.words["train"], random.Random(1)), "alsodoes", A=Who("Anna", True), r="paints", z="hammer"))
    it = next(n for n, _d, _p in walk(t.root) if n.lemma == "hammer")
    assert it.also and sum(p for p, *_ in it.also) < 0.5
>>>>>>> Claude_Redemption
