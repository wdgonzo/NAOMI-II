"""Where does it break? Plain questions of the kind the owner asks, each asked in several ways that take one difficulty away at a time.

    python scripts/check_steps.py [NET] [--part K/N]

as it is | only what matters is told (nothing beside it) | the question by name and in the words that were told | what it would have to know of the world is told as a sentence, too.
What is right is any reply that has all of the words and none of those with a "-"; the replies are printed to be read, as that is a loose measure."""
import sys

from check_typed_talks import words
from talk import NET, Talk

# (kind, what is told, which of it matters, the question, the plainest way to ask it, what it has to know, what has to be in the reply)
Q = [
    ("told", ["Bob has a car.", "Ann is tired."], [0], "What has Bob got?", "What does Bob have?", "", ["car"]),
    ("told", ["The keys are in the kitchen.", "Ann is tired."], [0], "Where did I leave the keys?", "Where are the keys?", "", ["kitchen"]),
    ("told", ["My hair is brown.", "I am tall."], [0], "What color is my hair?", "What color is my hair?", "", ["your", "hair", "brown"]),
    ("told", ["I am tall.", "My hair is brown."], [0], "Am I tall?", "Am I tall?", "", ["yes", "you"]),
    ("told", ["I love cats.", "I am tall."], [0], "What do I love?", "What do I love?", "", ["you", "cats"]),
    ("told", ["Bob needs gas.", "Ann is tired."], [0], "What does Bob need?", "What does Bob need?", "", ["needs", "gas"]),
    ("told", ["The gas station is down the road.", "Bob has a car."], [0], "Where is the gas station?", "Where is the gas station?", "", ["down", "road"]),
    ("told", ["Ann gave Bob a book.", "Bob has a car."], [0], "Who gave Bob a book?", "Who gave Bob a book?", "", ["ann"]),
    ("told", ["Ann gave Bob a book.", "Bob has a car."], [0], "What did Ann give Bob?", "What did Ann give Bob?", "", ["book"]),
    ("he", ["Bob needs gas.", "Ann is tired."], [0], "What does he need?", "What does Bob need?", "", ["needs", "gas"]),
    ("he", ["Bob's favorite color is green.", "Ann is tired."], [0], "What is his favorite color?", "What is Bob's favorite color?", "", ["green", "-your"]),
    ("he", ["Bob is in the garden.", "Ann is in the kitchen."], [1], "Where is she?", "Where is Ann?", "", ["kitchen"]),
    ("he", ["Bob is in the garden.", "Ann is in the kitchen."], [0], "Where is he?", "Where is Bob?", "", ["garden"]),
    ("he", ["Ann has a dog.", "It is brown."], [0, 1], "What color is her dog?", "What color is Ann's dog?", "", ["brown"]),
    ("he", ["Bob met Ann.", "She is a nurse."], [0, 1], "Who is a nurse?", "Who is a nurse?", "", ["ann"]),
    ("opposite", ["I am tall.", "I love cats."], [0], "Am I short?", "Am I short?", "Short is the opposite of tall.", ["no"]),
    ("opposite", ["Bob is tall.", "Ann is tired."], [0], "Is he short?", "Is Bob short?", "Short is the opposite of tall.", ["no"]),
    ("opposite", ["Bob is happy.", "Ann is tired."], [0], "Is he sad?", "Is Bob sad?", "Sad is the opposite of happy.", ["no"]),
    ("opposite", ["The ball is heavy.", "Ann is tired."], [0], "Is it light?", "Is the ball light?", "Light is the opposite of heavy.", ["no"]),
    ("opposite", ["The room is cold.", "Ann is tired."], [0], "Is it hot in the room?", "Is the room hot?", "Hot is the opposite of cold.", ["no"]),
    ("opposite", ["The store is open.", "Ann is tired."], [0], "Is it closed?", "Is the store closed?", "Closed is the opposite of open.", ["no"]),
    ("opposite", ["Ann is young.", "Bob is tired."], [0], "Is she old?", "Is Ann old?", "Old is the opposite of young.", ["no"]),
    ("fact", [], [], "Is brown a color?", "Is brown a color?", "Brown is a color.", ["yes"]),
    ("fact", [], [], "What is brown?", "What is brown?", "Brown is a color.", ["color"]),
    ("fact", [], [], "What is a dog?", "What is a dog?", "A dog is an animal.", ["dog", "is", "-what", "-not"]),
    ("fact", [], [], "Is a dog an animal?", "Is a dog an animal?", "A dog is an animal.", ["yes"]),
    ("fact", [], [], "Is a dog a plant?", "Is a dog a plant?", "A dog is an animal.", ["no"]),
    ("fact", [], [], "Is bread a food?", "Is bread a food?", "Bread is a food.", ["yes"]),
    ("fact", [], [], "What is the opposite of tall?", "What is the opposite of tall?", "Short is the opposite of tall.", ["short"]),
    ("fact", [], [], "Is Paris a city?", "Is Paris a city?", "Paris is a city.", ["yes"]),
    ("fact", [], [], "Does a car have wheels?", "Does a car have wheels?", "A car has wheels.", ["yes"]),
    ("fact+", ["Ann has a poodle.", "Bob is tired."], [0], "Does she have a dog?", "Does Ann have a dog?", "A poodle is a dog.", ["yes"]),
    ("fact+", ["Bob's car is red.", "Ann is tired."], [0], "Does his car have a color?", "What color is Bob's car?", "Red is a color.", ["red"]),
    ("fact+", ["Bob ate an apple.", "Ann is tired."], [0], "Did he eat fruit?", "Did Bob eat a fruit?", "An apple is a fruit.", ["yes"]),
    ("fact+", ["Ann likes roses.", "Bob is tired."], [0], "Does she like flowers?", "Does Ann like flowers?", "A rose is a flower.", ["yes"]),
    ("fact+", ["Bob is hungry.", "The cafe is next door."], [0, 1], "Where should he go?", "Where should Bob go?", "The cafe has food. Hungry people need food.", ["cafe"]),
    ("fact+", ["Bob's car is out of gas.", "The gas station is down the road."], [0, 1], "Where should he go?", "Where should Bob go?", "The gas station has gas.", ["station"]),
    ("fact+", ["Bob lifted the ball with a finger.", "Ann is tired."], [0], "Is it heavy?", "Is the ball heavy?", "Nobody can lift heavy things with a finger.", ["no"]),
    ("newest", ["Bob likes blue.", "Bob's favorite color is green."], [1], "What is his favorite color?", "What is Bob's favorite color?", "", ["green", "-your"]),
    ("newest", ["I love blue.", "I like green more than blue."], [1], "What is my favorite color?", "What is my favorite color?", "", ["green"]),
    ("newest", ["Bob is in the garden.", "Bob went to the kitchen."], [1], "Where is he now?", "Where is Bob?", "", ["kitchen"]),
    ("newest", ["The store is open.", "The store is closed now."], [1], "Is it open?", "Is the store open?", "", ["no"]),
    ("needs", ["Bob needs gas.", "Ann is tired."], [0], "Does he have gas?", "Does Bob have gas?", "", ["no", "-goes", "-calls", "-wants"]),
    ("needs", ["Ann wants a dog.", "Bob is tired."], [0], "Does she have a dog?", "Does Ann have a dog?", "", ["-yes"]),
    ("needs", ["Bob lost his keys.", "Ann is tired."], [0], "Does he have his keys?", "Does Bob have his keys?", "", ["no"]),
]
WAYS = "as it is", "nothing beside it", "plainly asked", "and the fact told"


def right(got, want):
    said = words(got)
    return all((w[1:] not in said) if w[0] == "-" else w in said for w in want)


def main():
    a = sys.argv[1:]
    k, n = map(int, a[a.index("--part") + 1].split("/")) if "--part" in a else (0, 1)
    t = Talk(a[0] if a and not a[0].startswith("-") else NET, remembers=False)
    for kind, told, need, asked, plain, fact, want in Q[k::n]:
        out = []
        for way in range(4):
            if way == 3 and not fact:
                continue
            t.new()
            try:
                for x in ([fact] if way == 3 else []) + [s for i, s in enumerate(told) if way == 0 or i in need]:
                    t.hear(x)
                t.hear(asked if way < 2 else plain)
                got = t.reply()
            except Exception as e:
                got = f"({type(e).__name__})"
            out.append(f"{'+' if right(got, want) else '-'} {got}")
        print("STEP", kind, "|", " ".join(told), "|", asked, "|", " | ".join(out), flush=True)


if __name__ == "__main__":
    main()
