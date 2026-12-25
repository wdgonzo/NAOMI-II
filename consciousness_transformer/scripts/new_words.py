"""Puzzles for learning words: what the mind must learn to do is to write an entry, and only where it helps.

Each has two parts. First it is TOLD of a word that nobody knows; then all that was told is forgotten, but for the entries that were written; then the
word is USED and a question asked. So right answers alone teach what to write and when: without an entry the question cannot be answered, and for a
name ("only a name") an entry helps nothing. ``entry`` says what a good one would be (spelling, part of speech, the words its point comes from), to look
at and to score, not to teach by. Only data: nothing here trains.

  python scripts/new_words.py [--n 5] [--check]        --check: with the entry written by plain arithmetic, does the used word get its meaning?"""
from __future__ import annotations
import argparse, json, random, sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from naomi.words import GIVEN  # noqa: E402

DATA = json.loads((ROOT / "data" / "puzzles" / "new_words.json").read_text(encoding="utf-8"))


@dataclass
class Puzzle:
    kind: str
    told: List[str]                 # forgotten before the question, but for the entries made from it
    used: List[str]
    question: str
    answer: str
    entry: Optional[Tuple[str, str, List[str]]]


def make(rng: random.Random) -> Puzzle:
    s = rng.choice(DATA["stories"])
    word = next(w for w in iter(lambda: "".join(map(rng.choice, DATA["syllables"])), None) if w not in GIVEN.of("en"))
    kind, act, like = (rng.choice(sorted(DATA[k])) for k in ("kinds", "acts", "like"))
    does = rng.sample(DATA["kinds"][kind], 2)
    fill = dict(w=word, W=word.capitalize(), who=rng.choice(DATA["who"]), kind=kind, act=act, noact=DATA["acts"][act], like=like, no=DATA["like"][like], does1=does[0], does2=does[1])
    q, a = rng.choice(s["ask"])
    say = (lambda x: x.format(**fill)[:1].upper() + x.format(**fill)[1:])
    return Puzzle(s["name"], [say(x) for x in s["tell"]], [say(x) for x in s["use"]], say(q), a.format(**fill), (word, s["tag"], [x.format(**fill) for x in s["parts"]]) if s["tag"] else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5), ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    rng, right = random.Random(0), {}
    if a.check:
        from naomi.memory import Memory
        from naomi.reader import Reader
        from naomi.tree import walk
        reader = Reader()
    for _ in range(a.n):
        p = make(rng)
        if not a.check:
            print(f"[{p.kind}] {' '.join(p.told)}  //  {' '.join(p.used)} {p.question} -> {p.answer}    entry: {p.entry}")
        elif p.entry:
            m, (word, tag, _parts) = Memory(), p.entry
            reader.words = m.words
            for x in p.told:
                t = reader.read(x).tree
                n = next(n for n, _d, _p in walk(t.root) if n.token == word)
                point, sure = m.told(t, n)
                if point:
                    m.learn(word, tag, "en", point, sure=sure, source=x)
            t = reader.read(p.used[0]).tree
            n = next(n for n, _d, _p in walk(t.root) if n.token.startswith(word))
            has = {s for ss in (n.senses, *(x[2] for x in n.also)) for s in ss}
            right.setdefault(p.kind, []).append(any(s in has for _t, _l, s in m.words.new(n.token, "en")))
    if a.check:
        print({k: f"{sum(v)} of {len(v)}" for k, v in right.items()})


if __name__ == "__main__":
    main()
