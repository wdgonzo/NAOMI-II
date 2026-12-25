"""Word pairs whose tie is one of meaning, for the puzzles that nothing else solves (scripts/puzzles.py, world "meant"): what is a kind of
what, what is another word for what, what is the opposite of what. All from the wordnet, by counts; no word is typed in here but the
kinds to look under.

  python scripts/build_meant.py        -> data/puzzles/meant_en.json
"""
import json
import sys
from pathlib import Path

from nltk.corpus import wordnet as wn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from naomi.words import GIVEN  # noqa: E402

UNDER = ("animal", "bird", "insect", "fruit", "vegetable", "beverage", "tool", "weapon", "vehicle", "boat", "garment", "building", "container",
         "tree", "flower", "toy", "publication", "machine", "worker", "scientist", "artist", "relative")
MOST = 16           # of one kind


def plain(w):
    return w.isalpha() and w.islower() and len(w) > 2


def main_sense(w, pos):
    """The meaning that a word has at least two times of three, or nothing."""
    ss = wn.synsets(w, pos)
    n = [next((l.count() for l in s.lemmas() if l.name() == w), 0) + 1.0 / (i + 1) for i, s in enumerate(ss)]
    return ss[0].name() if ss and n[0] >= 2 * sum(n[1:]) or len(ss) == 1 else ""



kinds, used = {}, set()
for name in UNDER:
    top = wn.synsets(name, "n")[0]
    got = []
    for s in top.closure(lambda s: s.hyponyms()):
        for l in s.lemmas():
            w = l.name()
            if l.count() and w not in {x for _c, x in got} and plain(w) and main_sense(w, "n") == s.name() and w not in used and w != name:
                got.append((l.count(), w))
                break
    got.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
    words = [w for _c, w in got[:MOST]]
    if plain(name) and len(words) >= 4:
        kinds[name] = words
        used |= set(words)
same = []
for s in wn.all_synsets("n"):
    ls = [l for l in s.lemmas() if plain(l.name()) and main_sense(l.name(), "n") == s.name()]
    if len(ls) >= 2 and any(h.name() in ("physical_entity.n.01",) for p in s.hypernym_paths() for h in p) and sum(l.count() for l in ls) >= 3:
        a, b = sorted(ls, key=lambda l: -l.count())[:2]
        if a.name()[:4] != b.name()[:4]:
            same.append((a.count() + b.count(), a.name(), b.name(), "person.n.01" in {h.name() for p in s.hypernym_paths() for h in p}))
same = [[a, b] for _c, a, b, person in sorted(same, key=lambda x: (-x[0], x[1])) if not person][:120]
ours = (lambda w: "f" in GIVEN.of("en").entry(w))              # function words
opposite, seen = [], set()
for s in wn.all_synsets("a"):
    for l in s.lemmas():
        for o in l.antonyms():
            a, b = l.name(), o.name()
            if plain(a) and plain(b) and not ours(a) and not ours(b) and wn._morphy(a, "a") == [a] and wn._morphy(b, "a") == [b] and l.count() + o.count() >= 8 and min(l.count(), o.count()) >= 1 and not {a, b} & seen and not a.startswith(("un", "in", "im", "ir", "dis", "non")) and not b.startswith(("un", "in", "im", "ir", "dis", "non")) \
                    and wn.synsets(a, "a")[:1] == [s] and wn.synsets(b, "a")[:1] == [o.synset()]:
                opposite.append((l.count() + o.count(), a, b))
                seen |= {a, b}
opposite = [[a, b] for _c, a, b in sorted(opposite, key=lambda x: (-x[0], x[1]))][:60]
out = {"_doc": "Made by scripts/build_meant.py from the wordnet. kinds: what is a kind of it; same: two words for one meaning; opposite.", "kinds": kinds, "same": same, "opposite": opposite}
(ROOT / "data" / "puzzles" / "meant_en.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print({k: v[:12] for k, v in kinds.items()})
print(len(same), same[:60])
print(len(opposite), opposite)
