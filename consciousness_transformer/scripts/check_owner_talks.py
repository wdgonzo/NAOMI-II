"""What the owner typed on 2027-01-01 and what went wrong then, and the same things with other words: every one of them once, through the chat.

    python scripts/check_owner_talks.py [NET] [second]        ``second``: the net is given the other way to take each sentence though it never practised with it

None of these talks is in any practice. What counts as right is any of the replies that are given for it, by its words alone"""
import sys

from check_typed_talks import words
from talk import NET, Talk

TALKS = [                       # (what is told, what is asked, what will do: each has to be in the reply; "-": must not be)
    ("Bob has a car. Bob needs gas. The gas station is down the road.", "Where should Bob go?", ["station"]),
    ("The gas station is down the road.", "Where is the gas station?", ["down", "road"]),
    ("Bob has a car. Bob needs gas.", "Does Bob have gas?", ["no"]),
    ("Bob has a car. Bob needs gas.", "What does Bob have?", ["car"]),
    ("Bob ran to the gas station.", "Where is Bob?", ["station"]),
    ("", "What is blue?", ["blue", "color"]),
    ("", "What is red?", ["red", "color"]),
    ("", "Is blue a color?", ["yes", "color"]),
    ("I love blue.", "What is my favorite color?", ["blue"]),
    ("I love blue. I like green more than blue.", "What is my favorite color?", ["green"]),
    ("I love blue. My favorite color is red now.", "What is my favorite color?", ["red", "-blue"]),
    ("Only light things can be lifted with a finger. Bob lifted the ball with a finger.", "Is the ball light?", ["yes"]),
    ("My name is Will.", "What is my name?", ["will"]),
    ("Bob's car needs gas.", "What does Bob's car need?", ["needs", "gas"]),
    ("Sam has a dog. The dog is brown and very loud.", "Which dog does Sam have?", ["brown", "loud"]),
    ("To break the ice means to talk. Anna broke the ice.", "What did Anna do?", ["talked"]),
    ("Every nurse is kind. Rita is a nurse.", "Is Rita kind?", ["yes"]),
    ("May is my sister.", "Who is my sister?", ["may"]),
    ("Kim lives in the old town with her brother and she has a small red boat because she loves the water.", "What does Kim have?", ["boat"]),
    ("Leo, who has a green truck, went to the market and bought some bread.", "Where did Leo go?", ["market"]),
    ("Nina broke the lamp while Omar was in the garden.", "Who broke the lamp?", ["nina"]),
    ("Nina broke the lamp while Omar was in the garden.", "Where is Omar?", ["garden"]),
    ("Somebody who is under the weather is sick. Paul is under the weather.", "Is Paul sick?", ["yes"]),
    ("Eve is tired because she has worked all night, but she is happy.", "Is Eve happy?", ["yes"]),
]


def main():
    net = next((x for x in sys.argv[1:] if x != "second"), NET)
    t, good = Talk(net), 0
    if "second" in sys.argv:
        t.net.config["seconds"] = True
    for told, asked, want in TALKS:
        t.new()
        try:
            t.hear(told) if told else None
            t.hear(asked)
            got = t.reply()
        except Exception as e:
            got = f"({type(e).__name__}: {e})"
        said = words(got)
        ok = all((w[1:] not in said) if w[0] == "-" else w in said for w in want)
        good += ok
        print("right" if ok else "WRONG", "|", told, "|", asked, "->", got)
    print(f"{good} of {len(TALKS)}")


if __name__ == "__main__":
    main()
