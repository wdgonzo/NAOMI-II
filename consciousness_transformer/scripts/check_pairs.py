"""Plain typed questions in pairs that differ in one thing: who bets, or goes by a word that is there, gets one of each pair wrong.

  python scripts/check_pairs.py runs/X/best.pt [-v]        ten of each line, always the same ones

Read, remembered and answered as anybody would ask it (naomi.ask). Of what nobody said, "maybe" and "not known" are both right."""
from __future__ import annotations

import random
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
warnings.filterwarnings("ignore")
from naomi.ask import Naomi  # noqa: E402

WHO = ["Anna", "Tom", "Mary", "Peter", "Sofia", "Karl", "Emma", "Paul"]
THINGS, PLACES = ["lamp", "book", "hat", "ring", "bottle", "key", "sword", "umbrella"], ["kitchen", "garden", "school", "barn"]
KINDS = [("dog", "animal"), ("hawk", "bird"), ("pistol", "weapon"), ("apple", "fruit"), ("truck", "vehicle"), ("shovel", "tool"), ("shirt", "garment"), ("magazine", "publication"), ("beer", "beverage"), ("owl", "bird")]
SAME = [("car", "automobile"), ("doctor", "physician"), ("snake", "serpent"), ("telephone", "phone"), ("baby", "infant")]
OPPOSITE = [("hot", "cold"), ("big", "little"), ("wet", "dry"), ("heavy", "light"), ("clean", "dirty")]
OPEN = "maybe|not known"


def pairs(rng: random.Random):
    T = defaultdict(list)
    for i in range(10):
        (a, b), (x, y), (p, q) = rng.sample(WHO, 2), rng.sample(THINGS, 2), rng.sample(PLACES, 2)
        (k, up), (k2, up2) = KINDS[i], KINDS[(i + 3) % 10]
        s, t = rng.sample(SAME[i % 5], 2)
        other = SAME[(i + 1) % 5][0]
        j, o = rng.sample(OPPOSITE[i % 5], 2)
        two = f"{a} has the {x}. {b} is in the {p}."
        T["has it"].append((two, f"Does {a} have the {x}?", "yes"))
        T["has something else"].append((two, f"Does {a} have the {y}?", OPEN))
        T["somebody else has it"].append((two, f"Does {b} have the {x}?", "no|" + OPEN))
        T["does not have it"].append((f"{a} does not have the {x}. {b} is in the {p}.", f"Does {a} have the {x}?", "no"))
        T["is there"].append((two, f"Is {b} in the {p}?", "yes"))
        T["is elsewhere"].append((two, f"Is {b} in the {q}?", "no"))
        T["after, so"].append((f"{a} left before {b}.", f"Did {b} leave after {a}?", "yes"))
        T["after, not so"].append((f"{a} left before {b}.", f"Did {a} leave after {b}?", "no"))
        T["a kind of it"].append((f"{a} bought a {k}. {b} sold a {k2}.", f"Did {a} buy a {up}?", "yes"))
        T["another kind"].append((f"{a} bought a {k}. {b} sold a {k2}.", f"Did {a} buy a {up2 if up2 != up else 'building'}?", OPEN))
        T["perhaps that kind"].append((f"{a} bought a {up}.", f"Did {a} buy a {k}?", OPEN))
        T["same in another word"].append((f"{a} saw the {s}.", f"Did {a} see the {t}?", "yes"))
        T["not the same"].append((f"{a} saw the {s}.", f"Did {a} see the {other}?", OPEN))
        T["the opposite"].append((f"The {x} is {j}.", f"Is the {x} {o}?", "no"))
        T["who has it"].append((two, f"Who has the {x}?", "=" + a))
        T["who has what nobody has"].append((two, f"Who has the {y}?", "not known"))
        T["which of two"].append((f"{a} has a {j} {x}. {b} has a {o} {x}.", f"Who has the {o} {x}?", "=" + b))
        T["who bought that kind"].append((f"{a} bought a {k}. {b} bought a {k2}.", f"Who bought a {up}?", "=" + a if up != up2 else "=" + a + "|" + b))
    return T


def main():
    n, total = Naomi(sys.argv[1]), []
    for name, items in pairs(random.Random(3)).items():
        ok, said = 0, Counter()
        for told, q, want in items:
            n.memory.clear("current")
            n.tell(told)
            r = n.ask(q)
            good = r.how == "yes" and r.what in want[1:].lower().split("|") if want[0] == "=" else r.how in want.split("|")
            ok += good
            said[r.how] += 1
            if "-v" in sys.argv and not good:
                print("     ", told, q, "->", r.how, r.what, r.sure, "| wanted", want)
        total.append(ok)
        print(f"{name:26s} {ok:2d} of 10   {dict(said)}", flush=True)
    print(f"all {sum(total)} of {10 * len(total)}; lines with 8 or more: {sum(x >= 8 for x in total)} of {len(total)}")


if __name__ == "__main__":
    main()
