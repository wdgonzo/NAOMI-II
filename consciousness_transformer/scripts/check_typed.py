"""Stories typed by hand, unlike the puzzle frames: does what it learned carry over?

  python scripts/check_typed.py MODEL [-v]
"""
import json
import sys
from pathlib import Path

from naomi.ask import Naomi

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    model, show = sys.argv[1], "-v" in sys.argv
    n = {"en": Naomi(model), "es": Naomi(model, "es")}
    sets = {"typed": [(s, q, how, w) for s, qs in json.loads((DATA / "puzzles" / "typed_en.json").read_text()) for q, how, w in qs]}
    for f in sorted((DATA / "reading").glob("stories_*.json")):         # there "answer" is a word, or null: it is not said
        sets[f.stem] = [(" ".join(d["story"]), d["question"], None if d["answer"] else "not known", d["answer"] or "") for d in json.loads(f.read_text())]
    for name, items in sets.items():
        me, told, good, wrong = n["es" if name.endswith("_es") else "en"], None, 0, 0
        for story, q, how, what in items:
            if story != told:
                me.memory.clear("current")
                me.tell(story)
                told = story
            a = me.ask(q)
            known = {me.graph.answers[0][0], me.graph.answers[2][0]}                # yes, maybe: it names somebody
            how = me.graph.answers[3][0] if how == "not known" else how             # in the language it answers in
            ok = (a.how == how if how else a.how in known) and (not what or a.what == what)
            good, wrong = good + ok, wrong + (not ok and a.how in (me.graph.answers[0][0], me.graph.answers[1][0]))
            if show and not ok:
                print("  ", story, "|", q, "->", a.how, a.what, a.sure, "| right:", how or "", what)
        print(f"{name}: {good} of {len(items)} right; {wrong} wrong while saying yes or no", flush=True)


if __name__ == "__main__":
    main()
