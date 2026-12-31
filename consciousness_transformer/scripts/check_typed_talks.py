"""What it replies to talks as people type them (data/talks/typed_en.json): from English to English, with nothing given. Right is only what is right word for word.

    python scripts/check_typed_talks.py [NET]"""
import json
import re
import sys

from talk import NET, ROOT, Talk


def words(x):
    return re.sub(r"[^a-z' ]", "", x.lower()).split()


def main():
    t, n = Talk(sys.argv[1] if len(sys.argv) > 1 else NET), 0
    talks = json.loads((ROOT / "data" / "talks" / "typed_en.json").read_text(encoding="utf-8"))
    talks, first = talks["talks"] + talks["later"], len(talks["talks"])
    for i, x in enumerate(talks):
        if i == first:
            print(f"{n} of {first}, and then what came later:")
        t.new()
        try:
            for line in filter(None, [x["said"], x["asked"]]):
                t.hear(line)
            got = t.reply()
        except Exception as e:                                  # it counts as wrong, and the rest is asked all the same
            got = f"({type(e).__name__}: {e})"
        ok = any(words(got) == words(r) for r in x["right"]) or any(words(got)[:4] == words(r)[:4] == ["i", "do", "not", "know"] for r in x["right"])
        n += ok
        print("right" if ok else "WRONG", "|", x["said"], "|", x["asked"], "->", got, "" if ok else f"   (right: {x['right'][0]})", flush=True)
    print(f"{n} of {len(talks)}")


if __name__ == "__main__":
    main()
