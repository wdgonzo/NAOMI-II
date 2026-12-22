"""Pronouns: who is meant, how sure, traceable, and undone when the sentence they rest on is withdrawn."""
import pytest

from naomi.memory import Memory
from naomi.reader import Reader, _sense_space
from naomi.referents import fill
from naomi.statements import ThoughtWeb
from naomi.tree import token_nodes


@pytest.fixture(scope="module")
def reader():
    return Reader(use_encoder=False)


def tell(reader, *texts):
    mem = Memory(_sense_space())
    ids = [mem.store(reader.read(t, known_names=mem.names()).tree) for t in texts]
    return mem, ids


def said(mem, nid):
    return [n.token for n in sorted(token_nodes(mem.read_as(nid)[0]), key=lambda n: n.token_index)]


@pytest.mark.parametrize("texts, want", [
    (["Anna lost a dog.", "She was sad."], ["anna", "was", "sad"]),
    (["Laura visited David.", "She sent him a letter."], ["laura", "sent", "david", "a", "letter"]),
    (["The farmer had a son.", "He gave him a horse."], ["farmer", "gave", "son", "a", "horse"]),      # not himself
    (["Emma and Oscar caught a fish.", "They cooked a soup."], ["and", "emma", "oscar", "cooked", "a", "soup"]),
    (["She opened the door."], ["she", "opened", "the", "door"]),                                       # nobody to mean
    (["If someone eats a fish, they feel sad."], ["if", "someone", "eats", "a", "fish", "they", "feel", "sad"]),
])
def test_who_is_meant(reader, texts, want):
    mem, ids = tell(reader, *texts)
    assert sorted(said(mem, ids[-1])) == sorted(want)


def test_memory_keeps_the_words_and_the_view_is_less_sure(reader):
    mem, (_a, b) = tell(reader, "Anna lost a dog.", "She was sad.")
    assert "she" in [n.token for n in token_nodes(mem.get(b).tree)]
    (link,) = mem.trust_of(b) and mem.get(b).provenance["refers"].values()
    web = ThoughtWeb.from_memory(mem)
    s = next(s for s in web.live() if s.memory_id == b)
    assert link["word"] == "anna" and link["said"] == "she" and s.confidence == pytest.approx(link["sure"]) and s.confidence < 1.0


def test_a_link_falls_with_the_sentence_it_rests_on(reader):
    mem, (a, b) = tell(reader, "Anna lost a dog.", "She was sad.")
    mem.index.refresh()
    mem.retract(a)
    assert said(mem, b) == ["she", "was", "sad"] and b in mem.index._dirty


def test_links_survive_a_restart(reader, tmp_path):
    mem, (_a, b) = tell(reader, "Anna lost a dog.", "She was sad.")
    mem.save(tmp_path / "m.gz")
    again = Memory.load(tmp_path / "m.gz", _sense_space())
    assert said(again, b) == said(mem, b)
    c = again.store(reader.read("She slept.").tree)
    assert said(again, c)[0] == "anna"
