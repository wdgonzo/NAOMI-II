"""Lookup finds what bears on a question in a large memory, says why, keeps up with changes, and rules nothing out."""
import random

import pytest

from derive_problems import Event, Generator
from naomi.lookup import WHY_ASKED, WHY_OPPOSITE
from naomi.memory import LAYER_LONG, Memory
from naomi.reader import Reader, _sense_space
from naomi.statements import ThoughtWeb, answer_nodes


@pytest.fixture(scope="module")
def usvs():
    return _sense_space()


@pytest.fixture(scope="module")
def reader():
    return Reader(use_encoder=False)


def fill(usvs, g, trees):
    m = Memory(usvs)
    return m, [m.store(t) for t in trees]


def any_event(g, r):
    return Event(r.choice(g.p["event_verbs"]["train"]), r.choice(g.members[r.choice(sorted(g.members))]), "thing")


@pytest.mark.parametrize("depth", [0, 1, 3, 5])
def test_everything_needed_is_found_among_thousands(usvs, depth):
    for seed in range(4):
        g, r = Generator(usvs, seed=seed), random.Random(seed)
        p = g.problem(depth)
        chain = [s.tree for s in p.web.live()]
        extra = [g.fact(f"person{k}", any_event(g, r)) for k in range(1500)]
        extra += [g.fact(p.who, Event("admire.v.01", e.filler, "thing")) for e in (any_event(g, r) for _ in range(300))]
        mem, _ids = fill(usvs, g, chain + extra)
        q, _ = mem.ground(p.question)
        found = mem.index.find(q, 32)
        assert len(found.nids) <= 32
        from check_memory import true_answers
        assert p.answer in true_answers([mem.get(n).tree for n in found.nids], p.who, q, g.ops)
        assert set(found.why) == set(found.nids) and all(found.why.values())


def test_a_statement_that_does_not_fit_is_ranked_lower_but_not_hidden(usvs):
    g = Generator(usvs, seed=1)
    lost = g.fact("anna", Event("lose.v.01", "poppy.n.01", "thing"))
    rules = [g.rule([Event("lose.v.01", c, "category")], Event("feel.v.01", s, "state"))
             for c, s in (("animal.n.01", "sad.a.01"), ("flower.n.01", "calm.a.01"))]
    mem, (f, animal, flower) = fill(usvs, g, [lost, *rules])
    q, _ = mem.ground(g.ask("anna", Event("feel.v.01", "sad.a.01", "state")))
    assert mem.index.find(q, 32).nids == [f, animal, flower]
    assert mem.index.find(q, 2).nids == [f, flower]


def test_the_opposite_is_brought_along(usvs):
    g = Generator(usvs, seed=1)
    e = Event("lose.v.01", "poppy.n.01", "thing")
    mem, (yes, no) = fill(usvs, g, [g.fact("anna", e), g.fact("anna", e, negated=True)])
    why = mem.index.find(mem.ground(g.ask("anna", e))[0], 8).why
    assert why == {yes: WHY_ASKED, no: WHY_OPPOSITE}


def test_index_follows_every_change(usvs):
    g = Generator(usvs, seed=2)
    e = Event("lose.v.01", "poppy.n.01", "thing")
    mem, (a, b) = fill(usvs, g, [g.fact("anna", e), g.fact("bob", e)])
    ask = lambda who: mem.index.find(mem.ground(g.ask(who, e))[0], 8).nids  # noqa: E731
    assert ask("anna") == [a] and ask("bob") == [b]
    mem.promote(a, LAYER_LONG, keep_soft_copy=True)
    assert ask("anna") == [a]                       # the soft copy is not a second statement
    c = mem.store(g.fact("anna", Event("lose.v.01", "daisy.n.01", "thing")))
    assert ask("anna") == [a, c]
    mem.retract(a)
    assert ask("anna") == [c]
    mem.demote(c)
    assert ask("anna") == []
    mem.clear()
    assert ask("bob") == [] and not mem.web_nodes and not mem.edges and not mem._lemma_senses


def test_storing_does_not_slow_down(usvs):
    import time
    g, r = Generator(usvs, seed=3), random.Random(3)
    mem, took = Memory(usvs), []
    for _ in range(4):
        trees = [g.fact(f"p{r.randrange(500)}", any_event(g, r)) for _ in range(500)]
        t = time.perf_counter()
        for x in trees:
            mem.store(x)
        took.append(time.perf_counter() - t)
    assert took[-1] < 4 * took[0]                   # it used to be more than 20 times


def test_question_uses_the_sense_that_memory_uses(usvs, reader):
    mem = Memory(usvs)
    mem.store(reader.read("Anna carries a basket.").tree)
    q, _ = mem.ground(reader.read("What does Anna carry?").tree)
    web = ThoughtWeb.from_memory(mem, only=mem.index.find(q, 8).nids)
    assert len(answer_nodes(web, q)) == 1


def test_trace_of_a_kept_thought_reaches_its_sources(usvs):
    g = Generator(usvs, seed=5)
    e, f = Event("lose.v.01", "poppy.n.01", "thing"), Event("feel.v.01", "sad.a.01", "state")
    mem = Memory(usvs)
    a = mem.store(g.fact("anna", e), provenance={"source_id": "story"})
    b = mem.store(g.rule([Event("lose.v.01", "flower.n.01", "category")], f), provenance={"source_id": "book"})
    d = mem.write(g.fact("anna", f), [a, b], status="verified", confidence=0.9)
    assert [r.nid for r in mem.trace(d)] == [d, a, b] and mem.sources(d) == {"story", "book"}
    web = ThoughtWeb.from_memory(mem, only=[d])     # its premises were not looked up
    (s,) = web.live()
    assert web.sources(s.sid) == {"story", "book"}


def test_memory_survives_a_restart(usvs, tmp_path):
    g = Generator(usvs, seed=6)
    p = g.problem(2)
    mem = Memory(usvs)
    ids = [mem.store(s.tree, provenance={"confidence": s.confidence, "source_id": s.source_id}) for s in p.web.live()]
    mem.promote(ids[0], LAYER_LONG)
    mem.retract(ids[1])
    mem.save(tmp_path / "m.jsonl.gz")
    again = Memory.load(tmp_path / "m.jsonl.gz", usvs)
    assert again.stats() == mem.stats() and again.dump() == mem.dump()
    q, _ = mem.ground(p.question)
    assert again.index.find(q, 32).why == mem.index.find(q, 32).why
    assert again.store(p.question) == mem.store(p.question)         # numbering goes on


def test_words_without_a_place_lower_the_confidence(usvs, reader):
    mem = Memory(usvs)
    whole = mem.store(reader.read("Anna carries a basket.").tree)
    t = reader.read("Anna carries a basket.").tree
    t.root.children[-1].rel = "UNATTACHED"
    part = mem.store(t, provenance={"confidence": 0.8})
    assert mem.trust_of(whole).confidence == 1.0 and mem.trust_of(part).confidence == pytest.approx(0.8 * 0.75)


def test_opposite_statements_are_noticed(usvs):
    g = Generator(usvs, seed=1)
    e = Event("lose.v.01", "poppy.n.01", "thing")
    web = ThoughtWeb(g.ops)
    yes, no, other = web.add(g.fact("anna", e)), web.add(g.fact("anna", e, negated=True)), web.add(g.fact("bob", e, negated=True))
    assert web.against(yes.sid) == [no] and web.against(no.sid) == [yes] and web.against(other.sid) == []
