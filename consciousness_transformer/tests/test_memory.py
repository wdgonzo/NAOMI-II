"""Memory stores and finds; it decides nothing."""
import inspect

import pytest

from naomi import memory as M
from naomi.reader import Reader
from naomi.tree import compact
from naomi.types import KIND_NAME, Node, Tree


@pytest.fixture(scope="module")
def rd():
    return Reader()


def test_every_reading_is_kept(rd, tmp_path):
    m, r = M.Memory(), rd.read("I saw the man with the telescope.")
    assert len(r.tree.open) > len({x[0] for x in r.tree.open}) and 0 < r.sure < 1
    m.add(r.tree, "current", r.sentence, r.sure)
    m.save(tmp_path / "m.gz")
    (s,) = M.Memory.load(tmp_path / "m.gz").all
    assert compact(s.tree) == compact(r.tree) and s.tree.open == r.tree.open and s.sure == r.sure


def test_what_hangs_together_with_a_question_is_found_in_a_big_memory(rd):
    m = M.Memory()
    for i in range(300):
        m.add(rd.read(["Clara washed the plate.", "Hugo painted a ladder.", "Emma lost the red hat."][i % 3]).tree, "fact")
    for t in ("Anna gave the lamp to Peter.", "Peter went to the garden."):
        m.add(rd.read(t).tree)
    got = [s.tree.sentence.lower() for s in m.reach(rd.read("Where is the lamp?").tree, room=40)]
    assert any("lamp" in t for t in got) and any("garden" in t for t in got)          # the second only by way of Peter
    assert got.index(next(t for t in got if "lamp" in t)) < got.index(next(t for t in got if "garden" in t))


def test_all_is_in_reach_when_there_is_room(rd):
    m = M.Memory()
    for t in ("Anna ate a cake.", "Hugo painted a ladder."):
        m.add(rd.read(t).tree)
    assert len(m.reach(rd.read("Who sleeps?").tree)) == 2


def test_memory_names_no_dimension():
    from naomi.reader import _sense_space
    src = inspect.getsource(M)
    assert not [a for a in _sense_space().axes if ":" not in a and len(a) > 1 and f'"{a}"' in src]


def test_a_statement_too_long_does_not_keep_shorter_ones_out():
    def tree(*ws):
        top, *rest = (Node("ROOT" if i == 0 else "OBJECT", w, i, w, "NOUN", KIND_NAME) for i, w in enumerate(ws))
        top.children = rest
        return Tree(" ".join(ws), top)
    m = M.Memory()
    for ws in (["lamp", "anna"], ["lamp", "peter"], ["lamp", *(f"w{i}" for i in range(30))]):       # the longest is told last, so it is nearest
        m.add(tree(*ws))
    assert [s.tree.sentence for s in m.reach(tree("lamp"), room=10)] == ["lamp anna", "lamp peter"]


def test_it_is_found_by_what_it_means_in_any_language():
    en, es, m = Reader(lang="en"), Reader(lang="es"), M.Memory()
    for w in ("Anna", "Tom", "Mary", "Peter"):
        for x in ("lamp", "book", "hat", "table"):
            m.add(en.read(f"{w} has a {x}.").tree)
    for t, rd in (("The puppy is brown.", en), ("El perro es viejo.", es)):
        m.add(rd.read(t).tree, source=t)
    assert {"The puppy is brown.", "El perro es viejo."} <= {s.source for s in m.reach(en.read("What color is the dog?").tree, room=30)}
