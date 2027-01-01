"""Is a cat an animal? Two dozen questions about things everybody knows, and the way that it went along what is known: python scripts/check_kinds.py [NET]. Never practised as such"""
import sys

from talk import NET, Talk

ASKED = [("cat","animal",1),("dog","animal",1),("horse","animal",1),("cow","animal",1),("bird","animal",1),("snake","animal",1),("mouse","animal",1),("apple","fruit",1),("car","vehicle",1),("gold","metal",1),("doctor","person",1),("hammer","tool",1),("chair","furniture",1),("red","color",1),("rose","plant",1),("oak","tree",1),("piano","instrument",1),("spider","animal",1),("car","animal",0),("apple","metal",0),("dog","plant",0),("hammer","fruit",0),("gold","animal",0),("chair","person",0)]


def main():
    t, n = Talk(sys.argv[1] if len(sys.argv) > 1 else NET), 0
    for a, b, so in ASKED:
        an = lambda w: ("an " if w[0] in "aeiou" else "a ") + w
        t.new()
        t.hear(f"Is {a if a in ('gold', 'red') else an(a)} {an(b)}?")
        said = t.reply()
        ok = t.last["tag"] == ("it is so" if so else "it is not so")
        n += ok
        print("right" if ok else "WRONG", "|", a, b, "->", said, "|", " > ".join([t.last["facts"][0][0]] + [x[2] for x in t.last["facts"]]) if t.last["facts"] else "-", flush=True)
    print(f"{n} of {len(ASKED)}")


if __name__ == "__main__":
    main()
