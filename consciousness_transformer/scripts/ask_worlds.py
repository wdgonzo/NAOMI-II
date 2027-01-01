"""Practice talks (scripts/worlds.py) as text, put to the chat as somebody would type them: what it says to those that it gets wrong.

    python scripts/ask_worlds.py KIND [HOW MANY PAIRS] [NET]        with words and wording that practice never shows"""
import random
import sys

from check_typed_talks import words
from talk import NET, Talk
from worlds import Worlds, text_of


def main():
    kind, n, net = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20, sys.argv[3] if len(sys.argv) > 3 else NET
    w, rng, t, good, both = Worlds("new", phrasing="new", only=(kind,)), random.Random(7), Talk(net), 0, 0
    for _ in range(n):
        ok = []
        for x in w.pair(rng):
            t.new()
            try:
                for line in (" ".join(map(text_of, x.said)), text_of(x.asked)):
                    t.hear(line)
                got = t.reply()
            except Exception as e:
                got = f"({type(e).__name__}: {e})"
            he = lambda s: ["P" if v in ("he", "she", "it") else v for v in words(s.replace("don't", "do not")) if v not in ("a", "an")]
            ok.append(he(got) == he(text_of(x.reply)))
            if not ok[-1]:
                print("WRONG |", " ".join(map(text_of, x.said)), "|", text_of(x.asked), "->", got, f"   [{text_of(x.reply)}] {t.last and t.last['tag']}", flush=True)
        good, both = good + sum(ok), both + all(ok)
    print(f"{kind}: {good} of {2 * n}, both of a pair {both} of {n}")


if __name__ == "__main__":
    main()
