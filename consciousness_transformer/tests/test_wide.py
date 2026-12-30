"""More words for practice (data/talks/wide_en.json) are no words of the exams"""
import json

from worlds import ROOT, Worlds


def flat(x):
    return [x] if isinstance(x, str) else [y for v in (x.values() if isinstance(x, dict) else x) for y in flat(v)] if isinstance(x, (dict, list)) else []


def test_no_word_of_the_exams_is_practised():
    from replies import of_opposites
    more = {w.lower() for k, v in json.loads((ROOT / "data" / "talks" / "wide_en.json").read_text()).items() if k != "_doc" for w in flat(v)}
    new, old = Worlds("new").w, Worlds("train").w
    held = {w.lower() for k in new if new[k] != old[k] for w in flat(new[k])} | {w for p in of_opposites(10, 10)[2][1] for w in p}
    assert len(more) > 700 and not more & held


def test_no_way_of_saying_of_the_exams_is_practised():
    import re
    plain = (lambda s: re.sub(r"[^\w{}. ]", "", s.lower()).strip(" ."))
    d, more = Worlds().d, json.loads((ROOT / "data" / "talks" / "ways_en.json").read_text())
    held = {plain(f) for w in ("said", "asked") for v in d[w].values() for f in v[3::4]}
    new = [f for w in ("said", "asked") for v in more[w].values() for f in v]
    assert len(new) > 500 and not {plain(f) for f in new} & held


def test_the_exams_stay_as_they_are():
    assert Worlds("new", phrasing="new").w == Worlds("new").w
    a, b = Worlds("train").w, Worlds("train", wide=True).w
    assert len(b["things"]) > 2 * len(a["things"]) and b["things"][:len(a["things"])] == a["things"]
