"""A word keeps all its meanings in memory; what it is read with decides, per question, and the answer says how sure."""
import pytest

from naomi.memory import Memory
from naomi.reader import Reader, _sense_space
from naomi.senses import settle
from naomi.statements import ThoughtWeb, derivations, sense_of


@pytest.fixture(scope="module")
def usvs():
    return _sense_space()


@pytest.fixture(scope="module")
def reader():
    return Reader(use_encoder=False)


def web_of(usvs, reader, *texts):
    mem = Memory(usvs)
    for t in texts:
        mem.store(reader.read(t, known_names=mem.names()).tree)
    return mem, ThoughtWeb.from_memory(mem)


@pytest.mark.parametrize("fact, rule, follows", [
    ("Hugo steals a violin.", "If someone steals an instrument, they feel sad.", "musical_instrument.n.01"),
    ("Clara steals a hammer.", "If someone steals a tool, they feel sad.", "hammer.n.02"),
    ("John buys a bat.", "If someone buys an animal, they feel sad.", "bat.n.01"),
    ("John buys a stone.", "If someone buys an animal, they feel sad.", None),
    ("John carries a letter.", "If someone carries a tool, they feel sad.", None),
])
def test_context_picks_the_meaning(usvs, reader, fact, rule, follows):
    _mem, web = web_of(usvs, reader, fact, rule)
    settle(web)
    got = list(derivations(web.items[2], [web.items[1]], web.ops))
    assert bool(got) == bool(follows)
    if follows:
        assert follows in web.sure and web.sure[follows] < 1.0


def test_the_same_word_means_different_things_for_different_questions(usvs, reader):
    mem, _web = web_of(usvs, reader, "John buys a bat.", "If someone buys an animal, they feel sad.",
                       "If someone buys an implement, they feel happy.")
    chosen = set()
    for rule in (2, 3):
        web = ThoughtWeb.from_memory(mem, only=[1, rule])
        settle(web)
        chosen.add(sense_of(web.items[1].tree.root.children[1]))
    assert len(chosen) == 2


def test_a_thought_is_no_surer_than_the_meaning_it_needs(usvs, reader):
    _mem, web = web_of(usvs, reader, "Clara steals a hammer.", "If someone steals a tool, they feel sad.")
    settle(web)
    (clause, used, _n), = derivations(web.items[2], [web.items[1]], web.ops)
    from derive_problems import to_tree
    thought = web.write(to_tree(clause), [*used, 2])
    assert thought.status == "verified" and thought.confidence == pytest.approx(min(web.sure["hammer.n.02"], web.sure["tool.n.01"]))


def test_kinds_are_read_off_the_meaning_space(usvs):
    from nltk.corpus import wordnet as wn
    for s in ("horse.n.01", "poppy.n.01", "hammer.n.02", "sprint.v.01", "believer.n.01"):
        todo, kinds = [wn.synset(s)], {s}
        while todo:
            for h in (x for y in [todo.pop()] for x in y.hypernyms() + y.instance_hypernyms()):
                if h.name() not in kinds:
                    kinds.add(h.name())
                    todo.append(h)
        assert {a[4:] for a in usvs.axes if a.startswith("anc:") and usvs.is_a(s, a[4:])} | {s} == kinds
        assert all(usvs.kind_overlap(k, s) == pytest.approx(1.0) for k in kinds - {s})
    assert not usvs.is_a("belief.n.01", "person.n.01") and usvs.kind_overlap("animal.n.01", "violin.n.01") < 0.6
