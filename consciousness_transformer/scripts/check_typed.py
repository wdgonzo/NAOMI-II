"""Sentences typed by hand, unlike the puzzle frames: does what it learned carry over?  python scripts/check_typed.py MODEL"""
import json
import sys
from pathlib import Path

from naomi.ask import Naomi

n, good, total, wrong = Naomi(sys.argv[1]), 0, 0, 0
for story, qs in json.loads((Path(__file__).resolve().parents[1] / "data" / "puzzles" / "typed_en.json").read_text()):
    n.told = []
    n.tell(story)
    for q, how, what in qs:
        a = n.ask(q)
        ok = a.how == how and (not what or a.what == what)
        good, total, wrong = good + ok, total + 1, wrong + (not ok and a.how in ("yes", "no"))
        if not ok or "-v" in sys.argv:
            print("ok " if ok else "NOT", story if q == qs[0][0] or not ok else "", "|", q, "->", a.how, a.what, a.sure, "| right:", how, what)
print(f"{good} of {total} right; {wrong} wrong while saying yes or no")
