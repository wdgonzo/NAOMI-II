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


@pytest.mark.parametrize("file", ["mind.py", "thinker.py"])
def test_no_dimension_is_named_in_the_loop(file):
    """What NOT, MAYBE or BEFORE does is for training to find out. The only place their names may stand is data."""
    names = {a for a in _sense_space().axes if ":" not in a}
    tree = ast.parse((ROOT / "src" / "naomi" / file).read_text())
    doc = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body
           and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    said = {w for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc for w in re.findall(r"[A-Z_]+", n.value)}
    said |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not said & (names - {"I"}), said & names


def test_the_loop_imports_no_rules():
    src = (ROOT / "src" / "naomi" / "mind.py").read_text()
    assert set(re.findall(r"^\s*from \.(\w+) import", src, re.M)) <= {"tree", "types", "memory", "words"}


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
            assert len(told) == 1 and (p.how == YES) == (told[0].frame in w.frames["act"] + w.frames["pas"]) or not told and p.how == UNKNOWN
    assert {k for k, _h in seen} == {"things", "rules", "order", "acts", "deeds", "whom", "unclear", "settled", "meant", "facts"} and {h for _k, h in seen} == {YES, NO, MAYBE, UNKNOWN}


def test_new_words_are_new():
    from puzzles import Words
    a, b = Words("train"), Words("new")
    for f in ("names", "things", "places", "states"):
        assert not set(getattr(a, f)) & set(getattr(b, f)) and getattr(b, f)


def test_a_mistake_that_costs_more_makes_it_say_less():
    from types import SimpleNamespace
    from naomi.mind import worth_of
    p = torch.tensor([[.95, 0, 0, .05], [.7, 0, 0, .3], [.4, 0, 0, .6], [.1, 0, 0, .9], [0, 0, 1., 0]])
    o = SimpleNamespace(how=torch.log(p + 1e-9)[None], what=torch.zeros(1, 5, 3), stop=torch.ones(1, 5), says=None)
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


def test_stories_read_after_a_break_are_found_again(tmp_path):
    import pickle
    from stories import stories_read
    f = tmp_path / "x.part"
    f.write_bytes(pickle.dumps(("train", ("one",)), protocol=5) + pickle.dumps(("train", ("broken off", "x" * 200)), protocol=5)[:-50])
    assert [x[0] for _p, x in stories_read(str(f), mend=True)] == ["one"]
    with open(f, "ab") as g:
        pickle.dump(("train", ("two",)), g, protocol=5)
    assert [x[0] for _p, x in stories_read(str(f))] == ["one", "two"]


def test_a_word_of_many_shares_is_compared_as_few_points():
    """The exact shares of its parts of speech must not make every single word of a story a point of its own."""
    from naomi.mind import Grapher, answers_of
    from naomi.reader import make_node
    g = Grapher(_sense_space(), answers_of("en"))
    noun, verb = (make_node("OBJECT", "watch", 1, p, strict_pos=True) for p in ("NOUN", "VERB"))
    seen = set()
    for k in range(200):
        noun.also = [(0.001 + 0.002 * k, verb.lemma, list(verb.senses), {})]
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


def test_dials_are_told_to_it_and_can_be_learned(made):
    """It begins by saying the likeliest. Paid by the dials, it learns to say less where a mistake costs more, with one set of weights."""
    from naomi.mind import function_axes, worth_of
    mk, items = made
    u, W = _sense_space(), torch.stack([worth_of("bold"), worth_of("careful")])
    torch.manual_seed(0)
    m = Mind(len(u.axes), function_axes(u), width=32, heads=4, thoughts=2, carry=False, once=True, back=2, dials=True)
    gs = [g for _p, g in items]
    for g in gs:
        g.guess = g.how == 3 or g.how == 0 and g.what is not None
    b = Batch(gs, mk.graph.points, dials=torch.rand(len(gs), 2))
    o = m(b, 4, 4)
    assert torch.allclose(o.says, o.how.exp(), atol=1e-4)
    m.loss(o, b, honest=(0, 3), worth=W)[0].backward()
    assert m.dial.weight.grad.abs().sum() > 0 and m.dare[2].weight.grad.abs().sum() > 0
    m.eval()
    assert torch.allclose(m(b, 4, 4).stop.sum(0), torch.ones(len(gs)), atol=1e-5)

    # what it says alone, on made-up beliefs (its word right with chance p, else not)
    opt, keys, me = torch.optim.Adam(m.dare.parameters(), 1e-2), torch.randn(1, 4, 32), torch.zeros(1, 32)

    def says(p, care):
        from types import SimpleNamespace
        n, belief = len(p), torch.stack([p, torch.zeros_like(p), torch.zeros_like(p), 1 - p], -1)
        return belief, m.dares(me.expand(n, -1), keys.expand(n, -1, -1), torch.log(belief + 1e-4), SimpleNamespace(dials=torch.stack([care, care * 0], -1)))
    for _ in range(300):
        p, c = torch.rand(512), torch.rand(512)
        belief, said = says(p, c)
        so = torch.where(torch.rand(512) < p, 0, 3)                 # what turns out to be so
        loss = (said - (W[0] + c[:, None, None] * (W[1] - W[0]))[torch.arange(512), :, so]).square().mean()
        opt.zero_grad(), loss.backward(), opt.step()
    p = torch.linspace(0.02, 0.98, 49)
    speaks = [float((says(p, torch.full((49,), c))[1].argmax(-1) != 3).float().mean()) for c in (0.0, 0.5, 1.0)]
    claims = [float((says(p, torch.full((49,), c))[1].argmax(-1) == 0).float().mean()) for c in (0.0, 0.5, 1.0)]
    assert speaks[0] > speaks[1] > speaks[2] and claims[0] > claims[1] > claims[2]
    with torch.no_grad():
        belief, said = says(p, torch.full((49,), 0.8))
        pay = torch.einsum("as,bs->ba", W[0] + 0.8 * (W[1] - W[0]), belief)
        assert float((pay.max(-1).values - pay.gather(1, said.argmax(-1, keepdim=True))[:, 0]).mean()) < 0.05        # nearly what a table would do


def test_what_people_marked_is_found_among_the_choices():
    """Places, relations, parts of speech and meanings: the marked one is right, its share is the sum of what stands for it, and it can be learned."""
    import marked as K
    from naomi.mind import Grapher, answers_of, function_axes
    from naomi.reader import Reader
    from naomi.trees import words_of
    from naomi.tree import token_nodes
    u, text = _sense_space(), "Anna saw the man with the telescope."
    tree = Reader()._get_encoder().readings(text, "en")[0].tree
    words, nodes = words_of(text, "en"), {n.token_index: n for n in token_nodes(tree) if n.implied is None}
    at = {w.token.lower(): i for i, w in enumerate(words)}
    gold = {at["with"]: {"place": at["man"]}, at["saw"]: {"part of speech": "VERB", "meaning": "see.v.01"}, at["man"]: {"relation": (at["saw"], "OBJECT")}}
    g = Grapher(u, answers_of("en"))
    (_d, x, found), = K.graphs([[(tree, gold, {i: K.kinds_of(n, words[i].options) for i, n in nodes.items()})]], g)
    assert len(found) == 4 and all(any(o in ok for o, _i in opts) for _w, opts, ok in found)
    for what, opts, _ok in found:
        assert abs(sum(float((x.weight if what in ("place", "relation") else x.share)[i]) for _o, i in opts) - 1) < 0.01
    assert dict((w, K.best(o, x.weight if w in ("place", "relation") else x.share)[0]) for w, o, _k in found)["part of speech"].count("VERB") == 1
    x.how = -1
    b = Batch([x], g.points)
    m = Mind(len(u.axes), function_axes(u), width=32, heads=4, thoughts=2, carry=False, once=True, back=2)
    o = m(b, 4, 4)
    assert len(o.means) == len(o.ways) == 2 and bool(b.told.any()) and bool(b.marked.any())
    m.loss(o, b)[0].backward()
    assert m.way_c.weight.grad.abs().sum() > 0 and m.which_q.weight.grad.abs().sum() > 0


def test_a_question_alone_is_answered_as_in_company(made):
    """Round 11 was asked one question at a time and took a way that it had never been trained on."""
    from naomi.mind import function_axes
    mk, items = made
    u, gs = _sense_space(), [g for _p, g in items][:6]
    torch.manual_seed(0)
    m = Mind(len(u.axes), function_axes(u), width=32, heads=4, thoughts=2, carry=False, once=True, back=2, dials=True).eval()
    torch.nn.init.constant_(m.redo.bias, -9.0), torch.nn.init.constant_(m.stop.bias, -6.0)
    torch.nn.init.zeros_(m.redo.weight)
    with torch.no_grad():
        m.redo.weight[0, 0] = 40.0                  # some want to choose again, some do not
        together = m(Batch(gs, mk.graph.points), 5, 4).how
        for i, g in enumerate(gs):
            assert torch.allclose(m(Batch([g], mk.graph.points), 5, 4).how[:, 0], together[:, i], atol=1e-3)


def test_only_names_and_unknown_words_are_told_apart_by_what_they_are_called():
    from naomi.mind import Grapher, answers_of
    from naomi.reader import Reader
    rd = Reader()
    g = Grapher(_sense_space(), answers_of("en"))([rd.read("Anna saw the dog and a glorp.").tree], rd.read("Did Anna see the dog and a glorp?").tree)
    at = (lambda w: [int(i) for i, x in zip(g.ident, g.words) if x == w])
    assert at("dog") == [-1, -1] and at("see") == [-1, -1]
    for w in ("anna", "glorp"):
        assert len(at(w)) == 2 and at(w)[0] == at(w)[1] >= 0


def test_no_answer_is_the_better_bet_for_any_form_of_question(made):
    from collections import Counter, defaultdict
    from train_mind import USUAL
    mk, _items = made
    had = defaultdict(Counter)
    for p, _g in mk.many(300, 8, **USUAL):
        had[p.question.frame][p.how] += 1
    assert sum(max(c.values()) for c in had.values()) < 0.55 * 300              # .38 of 20,000; more of a few, where some answers were not met yet
