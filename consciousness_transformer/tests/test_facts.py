"""What is known, as links to follow (naomi.facts)"""
from naomi.facts import Facts

KIND, PART = 1, 2
#   0 whale -> 1 mammal -> 2 animal;   3 fin is a part of 0;   4 stone
F = Facts([(0, KIND, 1), (1, KIND, 2), (3, PART, 0)], 5)


def test_only_what_goes_out_from_where_one_stands_is_seen():
    assert sorted(F.of(0)) == [(-PART, 3), (KIND, 1)] and F.of(4) == [] and len(F) == 3


def test_one_gets_there_step_by_step():
    way, seen = F.way([3], 2, 3)
    assert way == [(3, PART, 0), (0, KIND, 1), (1, KIND, 2)] and seen == 1 + 2 + 2
    assert F.way([3], 2, 2) is None and F.way([0], 4, 9) is None and F.way([0], 0, 3) == ([], 0)


def test_a_new_fact_is_there_at_once():
    assert F.added([(4, KIND, 2)]).way([4], 2, 1)[0] == [(4, KIND, 2)] and len(F) == 3


def test_what_holds_both_ways_is_there_once():
    f = Facts([(0, KIND, 1), (1, KIND, 0)], 2)
    assert f.of(0) == [(KIND, 1)] and f.of(1) == [(KIND, 0)]
