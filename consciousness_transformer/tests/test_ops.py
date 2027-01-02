"""The small words and turns that do something (data/talks/ops_en.json): not and opposites, only and except, if, or, may, was and will, two and three, I and you, what was only asked, another word for the same"""
import random
from functools import lru_cache

import pytest

from worlds import Read, Worlds, data, text_of

KINDS = Worlds.OPS
MOST = 9000                     # so many sentences at most are read by the slow reader, over all kinds


@lru_cache(maxsize=None)
def pairs(kind, n=400, seed=4, **how):
    w, r = Worlds(only=(kind,), **how), random.Random(seed)
    return [w.pair(r) for _ in range(n)]


full = (lambda t: " ".join(map(text_of, (*t.said, t.asked))))


@pytest.mark.parametrize("how", [{}, {"wide": True}, {"part": "new", "phrasing": "new"}])
@pytest.mark.parametrize("kind", KINDS)
def test_what_is_right_hangs_on_what_was_told_or_asked(kind, how):
    for a, b in pairs(kind, **how):
        assert text_of(a.reply) != text_of(b.reply) and full(a) != full(b)
        for t in (a, b):
            assert t.kind == kind and len(t.needs) == len(t.said)
            assert not any(c in text_of(s) for s in (*t.said, t.asked, t.reply) for c in "{}#()/")


def test_they_are_drawn_only_if_asked_for():
    assert not {g.__name__ for g in Worlds().groups} & set(KINDS)


@pytest.mark.parametrize("kind", KINDS)
def test_no_reply_says_which_it_is(kind):
    """What is asked does not give the reply away: no question of one shape has the same reply nearly always"""
    first = [text_of(t.reply).split()[0].strip(",.") for p in pairs(kind, 1500) for t in p if text_of(t.asked).split()[0] in ("Is", "Does", "Can", "Did")]
    assert not first or max(first.count(x) for x in set(first)) < 0.7 * len(first)


def test_no_word_of_the_exams_is_practised():
    ops, new, old, wide = data()["ops"], Worlds("new").w, Worlds("train").w, Worlds("train", wide=True).w

    def flat(x):
        return [x] if isinstance(x, str) else [y for v in (x.values() if isinstance(x, dict) else x) for y in flat(v)] if isinstance(x, (dict, list)) else []
    held = {w.lower() for k in new if new[k] != old[k] for w in flat(new[k])}
    shown = {w.lower() for k in wide for w in flat(wide[k])}
    from replies import of_opposites
    held |= {w for p in of_opposites(10, 10)[2][1] for w in p}
    lists = [*ops["opposite"].values(), *ops["same"].values(), *ops["plain"].values(), ops["feelings"], ops["agents"], ops["verbs"], ops["doing"], ops["apart"], ops["nouns"]]
    for xs in lists:
        assert len(xs) >= 8 and len({str(x) for x in xs}) == len(xs)
        assert not {w.lower() for i, x in enumerate(xs) if i % 4 != 3 for w in flat(x)} & held
        for x in xs[3::4]:                      # one word of it at least is new then
            assert set(flat(x)) & held or set(flat(x)) - shown, x


def test_no_way_of_the_exams_is_practised():
    ops = data()["ops"]
    held = {f for k in ("said", "asked") for xs in ops[k].values() if len(xs) > 3 for f in xs[3::4]}
    got, new = ({s.frame for k in KINDS for p in pairs(k, 1500, **how) for t in p for s in (*t.said, t.asked)} for how in ({"wide": True}, {"phrasing": "new"}))
    assert not got & held and len(new & held) > 0.9 * len(held)


def test_opposites_and_words_for_the_same_are_of_the_wordnet():
    from nltk.corpus import wordnet as wn
    ops = data()["ops"]
    of = (lambda w: [s for s in wn.synsets(w) if s.pos() in "as"])
    for a, b in (p for xs in ops["opposite"].values() for p in xs):
        assert b in {x.name() for s in of(a) for l in s.lemmas() if l.name() == a for x in l.antonyms()}, (a, b)
    for a, b in (p for xs in ops["same"].values() for p in xs):
        near = {t for s in of(a) for t in (s, *s.similar_tos(), *s.also_sees())} | {s for t in of(b) for s in (*t.similar_tos(), *t.also_sees()) if s in of(a)}
        assert near & {t for s in of(b) for t in (s, *s.similar_tos(), *s.also_sees())}, (a, b)


def test_a_question_says_nothing():
    question = (lambda s: s.frame in data()["asked"].get(s.key, ()))
    for p in pairs("asked_before"):
        for t in p:
            asks = [k for s, k in zip(t.said, t.needs) if question(s)]
            assert asks == [-1]
        known, not_known = (p if "don't know" in text_of(p[1].reply) else p[::-1])
        assert 1 in known.needs and text_of(not_known.reply).startswith("I don't know")
        assert [text_of(s) for s in p[0].said if question(s)] == [text_of(s) for s in p[1].said if question(s)]


def test_not_tall_is_not_yet_short():
    met = 0
    for p in pairs("opposed", 2000):
        for t in p:
            j = dict(t.said[0].fill).get("j")
            if len(t.said) == 1 and t.said[0].key == "op not" and t.asked.key == "op is":
                same = dict(t.asked.fill)["j"] == j
                met += not same
                assert text_of(t.reply).startswith("No" if same else "I don't know")
                assert same or j.word not in data()["ops"]["two_valued"]
    assert met > 50


def test_said_back_of_the_right_one():
    for p in pairs("persons", 1000):
        for t in p:
            if t.asked.key.startswith("pe "):
                k = t.asked.key.split()[-1]
                assert t.reply.key.split()[-1] == {"0": "1", "1": "0", "2": "2"}[k] or t.reply.key.startswith("pe onlyis")


def test_they_cost_little_to_read():
    some = set()
    for k in KINDS:
        w, r = Worlds(only=(k,), wide=True), random.Random(1)
        some |= {text_of(Read.shape(s)[0]) for _ in range(5000) for t in w.pair(r) for s in (*t.said, t.asked, t.reply)}
    assert len(some) < MOST


YES_OR_NO = [k for k in ("told elsewhere time change two_facts plainly everyday concluded library crowded owned sensed swapped newest nobody_said meaning").split()]


def test_all_talks_answer_alike():
    """Of the same thing told and asked no two kinds of talks may want another answer: a net could not learn both"""
    from worlds import N, P
    words = (lambda s: {k: v.word if isinstance(v, (P, N)) else str(v) for k, v in s.fill})
    unknown, maybe = {}, set()
    for k in (*YES_OR_NO, *KINDS):
        for t in (t for p in pairs(k, 250, wide=True) for t in p):
            a, who = text_of(t.reply), dict(t.asked.fill).get("A")
            if isinstance(who, P) and who.sex == "it":          # a thing is called by its name
                assert not a.startswith(("Yes, it ", "No, it ")) and "said that it " not in a, (k, a)
            if not isinstance(who, P):
                continue
            mine = [s for s in t.said if who.word in words(s).values()]
            if "aybe" in a or "may be" in a:
                maybe.add("may be" in a)
            if len(mine) == 1 and a.startswith("I don't know") and set(words(mine[0])) == set(words(t.asked)) == {"A", "j"} and all(who.word in words(s).values() or len(s.fill) > 1 and any(isinstance(v, P) for _n, v in s.fill) or "y" in words(s) for s in t.said):
                unknown.setdefault("did not tell" in a and words(mine[0])["j"] != words(t.asked)["j"], (k, a))
    assert set(unknown) == {False}, unknown
    assert maybe == {False}


def test_known_facts_are_told_with_the_word_the_chat_has():
    import numpy as np
    from pathlib import Path
    from ways import joins
    w = np.load(Path(__file__).resolve().parents[1] / "runs" / "clause_2027-01-01f" / "words.npz")["is_"]
    x = joins(len(w) - 677)
    assert np.allclose(w[:len(x)], x) and not w[len(x):].any() and x.any()
