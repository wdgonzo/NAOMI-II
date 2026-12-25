"""Real stories for the mind, read by the encoder. Two kinds of question, the answer to both being a word of the story:

  people    what people asked about a story (FairytaleQA), with their answer
  hidden    a statement with one participant taken out ("Who gave the king the ring?"), to be found again from the rest of its section
  whole     what people asked, with the whole story in memory: what the mind gets is what memory finds for the question

For ``people`` the mind is given the section that the people who made the data marked as having the answer: it reads, it does not search.
Questions whose answer is not a word of the text are left out (about one in fifteen of those marked explicit).

Neither asks what word comes next: the mind sees trees, what is hidden is who or what took part, and it lies anywhere in the story.
Where the rest of the story does not have it, the right answer is that it is not known.

  git clone https://github.com/uci-soe/FairytaleQAData /tmp/ftqa/FairytaleQAData          (research use only: not kept in this repository)
  python scripts/stories.py --read /tmp/ftqa/FairytaleQAData --out /tmp/stories.pkl        read once, slow
  python scripts/stories.py --show /tmp/stories.pkl
"""
from __future__ import annotations

import argparse
import csv
import math
import pickle
import random
import re
import sys
import time
import warnings
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

from naomi.memory import Memory  # noqa: E402
from naomi.tree import copy_tree, walk  # noqa: E402
from naomi.types import KIND_NAME, Tree  # noqa: E402

PARTS = {"train": "train", "dev": "val", "test": "test"}
TAKES_PART = ("SUBJECT", "OBJECT", "INDIRECT_OBJECT")
ROOM = 220                      # words in reach at once

_RD = None


def _reader():
    global _RD
    if _RD is None:
        import torch
        from naomi.reader import Reader
        torch.set_num_threads(1)
        _RD = Reader()
    return _RD


def _read_story(job):
    """(story, section texts, questions) -> (story, sections of statements, [(question, sections, words that answer)]); a statement
    is (tree, how sure)"""
    from nsm_ct.corpus_text import _split_raw_sentences
    name, sections, asked = job
    rd, names, out = _reader(), set(), {}

    def read(text: str) -> List[Tree]:
        got = []
        for s in _split_raw_sentences(re.sub(r"\s+", " ", text), "en"):
            if not re.search(r"\w", s) or len(s.split()) > 60:
                continue
            r = rd.read(s, known_names=names)
            if r.tree is not None:
                names.update(n.lemma for n, _d, _p in walk(r.tree.root) if n.kind == KIND_NAME)
                got.append((r.tree, r.sure))
        rd._cache.clear()
        return got
    for k, text in sections.items():
        out[k] = read(text)
    qs = []
    for q, where, answers in asked:
        t = read(q)
        heads = [a[0][0].root for a in map(read, answers) if a]
        if len(t) == 1 and heads:
            words = [w for w in map(_top, heads) if w]
            if words:
                qs.append((t[0], where, words))
    return name, out, qs


def _top(n):
    """The word an answer turns on: its top word, or below it the first that has a meaning of its own."""
    for c, _d, _p in sorted(walk(n), key=lambda x: x[1]):
        if c.implied is not None:
            continue                # not said: a bare "distress" is read as an order, which somebody wants
        if c.kind == KIND_NAME or (c.senses and not any(s.startswith("fn.") for s in c.senses)):
            return c.lemma
    return ""                       # nothing to look for in the story


def not_said(q: Tree, words: Sequence[str]) -> List[str]:
    """The words that answer, without those that the question says itself: "What did the queen pretend to be?" "The queen pretended to be
    ill": ill, not pretended. Where nothing is left there is no word to point at (one question in thirty-five)."""
    said = {n.lemma for n, _d, _p in walk(q.root)}
    return [w for w in words if w not in said]


def jobs(folder: Path, part: str, least: int = 0):
    base = folder / "data-by-train-split"
    for f in sorted((base / "section-stories" / PARTS[part]).glob("*.csv")):
        rows = {r["section"].strip(): r["text"] for r in csv.DictReader(open(f, encoding="utf-8"))}
        name, asked = f.name.replace("-story.csv", ""), []
        q = base / "questions" / PARTS[part] / f"{name}-questions.csv"
        for r in csv.DictReader(open(q, encoding="utf-8")) if q.exists() else ():
            where = [w.strip() for w in re.split(r"[,;]", r["cor_section"]) if w.strip() in rows]
            answers = list(dict.fromkeys(r[f"answer{i}"].strip() for i in range(1, 7) if (r.get(f"answer{i}") or "").strip()))
            if where and answers and r["ex-or-im1"].startswith("explicit"):
                asked.append((r["question"], where, answers))
        yield name, rows, asked


# --------------------------------------------------------------------------- questions out of them
class Stories:
    """Read stories -> (Graph with its answer). ``grapher``: naomi.mind.Grapher; ``answers``: {"yes": number, "unknown": number}."""

    def __init__(self, stories, grapher, yes: int, unknown: int, lang: str = "en", sure: float = 0.0):
        """``sure``: something is hidden only in statements that the encoder is so sure of."""
        from naomi.reader import make_node
        self.graph, self.yes, self.unknown = grapher, yes, unknown
        self.ask = [make_node("SUBJECT", w, None, "PRON", None, [], lang) for w in ("who", "what")]
        self.stories, self.sure = stories, sure
        self._closer: Dict[str, int] = {}

    def which(self, n) -> int:
        """Whether it is asked for as a who or a what: how much of the word's use is of a living being (animals speak in these stories)."""
        if n.kind == KIND_NAME or not n.senses:
            return 0
        if n.lemma not in self._closer:
            from naomi.memory import usual
            from nltk.corpus import wordnet as wn
            alive = {"person.n.01", "animal.n.01", "spiritual_being.n.01", "imaginary_being.n.01"}
            share = sum(p for p, s in zip(usual(n.lemma, tuple(n.senses)), n.senses) if not s.startswith("fn.")
                        and any(h.name() in alive for path in wn.synset(s).hypernym_paths() for h in path))
            self._closer[n.lemma] = int(share <= 0.5)
        return self._closer[n.lemma]

    @staticmethod
    def stored(trees: Sequence[Tuple[Tree, float]]) -> Memory:
        m = Memory()
        for t, sure in trees:
            m.add(t, sure=sure)
        return m

    def make(self, trees, q: Tree, words: Sequence[str]):
        """``trees``: read sentences, or a memory that has them already."""
        m = trees if isinstance(trees, Memory) else self.stored(trees)
        g = self.graph([s.tree for s in m.reach(q, ROOM)], q)
        want = np.array([w in words and not a and s >= 0 for w, a, s in zip(g.words, g.asked, g.stmt)])
        g.how, g.what = (self.yes, want) if want.any() else (self.unknown, None)
        return g

    def people(self, rng: random.Random, story, elsewhere: float = 0.3):
        """Every question people asked; some of them asked of a part of the story that does not have the answer."""
        _name, sections, qs = story
        for (q, _s), where, words in qs:
            words = not_said(q, words)          # none left: no tree has one of none, and it is left out below
            trees = [t for w in where for t in sections[w]]
            if not any(n.lemma in words for t in trees for n, _d, _p in walk(t[0].root)):
                continue                        # the answer is not a word of the story: nothing to point at
            others = [s for k, s in sections.items() if k not in where and s and not any(n.lemma in words for t in s for n, _d, _p in walk(t[0].root))]
            if others and rng.random() < elsewhere:
                trees = rng.choice(others)
            yield self.make(trees, q, words), q, words

    def whole(self, story):
        """What people asked, of the whole story. Where memory does not bring the answer, it is not in reach."""
        _name, sections, qs = story
        trees = [t for s in sections.values() for t in s]
        all_ = self.stored(trees)               # searched as often as there are questions
        for (q, _s), _where, words in qs:
            words = not_said(q, words)
            if any(n.lemma in words for t in trees for n, _d, _p in walk(t[0].root)):
                yield self.make(all_, q, words), q, words

    def hidden(self, rng: random.Random, story, each: int = 3, gone: float = 0.3):
        """From every section, statements with one participant taken out."""
        _name, sections, _qs = story
        for trees in sections.values():
            seen = Counter()
            spots = []
            for i, (t, sure) in enumerate(trees):
                seen.update({n.lemma for n, _d, _p in walk(t.root)})
                spots += [(i, n) for n, _d, p in walk(t.root) if p is not None and n.rel in TAKES_PART and n.token_index is not None and sure >= self.sure
                          and n.pos in ("NOUN", "PROPN") and not any(s.startswith("fn.") for s in n.senses)]
            spots = [s for s in spots if seen[s[1].lemma] > 1]
            rng.shuffle(spots)
            for i, n in spots[:each]:
                q, a = copy_tree(trees[i][0]), self.ask[self.which(n)]
                at = next(x for x, _d, _u in walk(q.root) if x.token_index == n.token_index)
                at.token, at.lemma, at.senses, at.kind, at.pos, at.subtypes = a.token, a.lemma, list(a.senses), a.kind, a.pos, list(a.subtypes)
                at.form, at.helpers, at.also, at.children = {}, [], [], []             # "who", not whether it was one or many
                if any(x.lemma == n.lemma for x, _d, _u in walk(q.root)):
                    continue                    # named twice in the sentence: nothing is hidden
                rest = [t for k, t in enumerate(trees) if k != i]
                if rng.random() < gone:         # nor anywhere else: then it is not known
                    rest = [t for t in rest if not any(x.lemma == n.lemma for x, _d, _p in walk(t[0].root))]
                    if len(rest) < 2:
                        continue
                yield self.make(rest, q, [n.lemma]), q, [n.lemma]


def usual_guess(g) -> int:
    """What a reader without understanding would say: the name or noun that takes part most often in the story."""
    return guesses(g)["commonest"]


@lru_cache(maxsize=None)
def _content(word: str, name: bool) -> bool:
    from naomi.words import GIVEN
    return name or "f" not in GIVEN.of("en").entry(word)


def guesses(g) -> Dict[str, int]:
    """Words that can be pointed at without understanding anything. "New": not a word of the question, for people seldom ask for what they
    have just said. "Nearest": from the statement that shares most with the question, rare words counting more."""
    from naomi.mind import REL_ID
    part, n = {REL_ID[r] for r in TAKES_PART}, len(g.words)
    ids: Dict[tuple, int] = {}
    ident = [ids.setdefault((w, bool(k)), len(ids)) for w, k in zip(g.words, g.name)]       # by spelling: these guesses may, the mind may not
    told = [k for k in range(n) if g.stmt[k] >= 0 and not g.asked[k] and _content(g.words[k], bool(g.name[k]))]
    asked = {int(ident[k]) for k in range(n) if g.asked[k] and _content(g.words[k], bool(g.name[k]))}
    takes = [k for k in told if g.rel[k] in part]
    where: Dict[int, set] = {}
    for k in told:
        where.setdefault(int(ident[k]), set()).add(int(g.stmt[k]))
    much = Counter()
    for i in asked & set(where):
        for s in where[i]:
            much[s] += math.log(1 + (1 + len(set(g.stmt.tolist()))) / len(where[i]))
    near = max(much, key=lambda s: (much[s], -s), default=-2)

    def most(ks):
        c = Counter(int(ident[k]) for k in ks)
        return next((k for k in ks if ident[k] == c.most_common(1)[0][0]), 0) if c else 0
    new = (lambda ks: [k for k in ks if int(ident[k]) not in asked])
    return {"commonest": most(takes), "commonest new": most(new(takes)), "commonest new name": most([k for k in new(takes) if g.name[k]]),
            "first new": next(iter(new(told)), 0), "nearest new": next(iter(new([k for k in told if g.stmt[k] == near])), 0),
            "nearest new, takes part": next(iter(new([k for k in takes if g.stmt[k] == near])), 0)}


def stories_read(path: str, mend: bool = False) -> list:
    """[(part, story)] of a file that is written story by story; one that broke off in the middle of a story gives those before it.
    ``mend``: the broken end is cut off, for what is written after it could not be read again."""
    out, good = [], 0
    if Path(path).exists():
        with open(path, "r+b" if mend else "rb") as f:
            while True:
                try:
                    out.append(pickle.load(f))
                    good = f.tell()
                except (EOFError, pickle.UnpicklingError):
                    break
            if mend:
                f.truncate(good)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", default="")
    ap.add_argument("--out", default="/tmp/stories.pkl")
    ap.add_argument("--part", nargs="*", default=["dev", "train"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--share", default="", help="K/N: only every N-th story from the K-th on, to read on several machines; put together with --join")
    ap.add_argument("--backwards", action="store_true", help="from the last story on: so two machines can meet in the middle")
    ap.add_argument("--join", nargs="*", default=[], help="the .part files made with --share, in one")
    ap.add_argument("--helpers", type=int, default=2)
    ap.add_argument("--show", default="")
    a = ap.parse_args()
    if a.read:
        t0, got, done = time.time(), {}, stories_read(a.out + ".part", mend=True)
        safe = open(a.out + ".part", "ab")
        with Pool(a.helpers) as pool:
            for part in a.part:
                k, n = map(int, a.share.split("/")) if a.share else (0, 1)
                todo = list(jobs(Path(a.read), part))[k::n][:a.limit or None]
                if a.backwards:
                    todo.reverse()
                got[part] = [x for p, x in done if p == part]
                had = {x[0] for x in got[part]}
                for x in pool.imap_unordered(_read_story, [j for j in todo if j[0] not in had]):
                    got[part].append(x)
                    pickle.dump((part, x), safe, protocol=5), safe.flush()          # a story that is read stays read, whatever happens
                print(part, len(got[part]), "stories", sum(len(s) for _n, x, _q in got[part] for s in x.values()), "statements",
                      sum(len(q) for _n, _x, q in got[part]), f"questions {time.time() - t0:.0f}s", flush=True)
        pickle.dump(got, open(a.out, "wb"), protocol=5)
    if a.join:
        all_ = {(p, x[0]): x for f in a.join for p, x in stories_read(f)}
        pickle.dump({k: [x for (p, _n), x in sorted(all_.items()) if p == k] for k in a.part}, open(a.out, "wb"), protocol=5)
        print(len(all_), "stories")
    if a.show:
        from naomi.mind import Grapher, answers_of
        from naomi.reader import _sense_space
        from puzzles import UNKNOWN, YES
        got, rng = pickle.load(open(a.show, "rb")), random.Random(1)
        s = Stories(got["dev"], Grapher(_sense_space(), answers_of("en")), YES, UNKNOWN)
        for kind in ("people", "hidden"):
            all_ = [x for st in s.stories for x in getattr(s, kind)(rng, st)]
            known = [g for g, _q, _w in all_ if g.what is not None]
            print(kind, len(all_), "questions,", len(known), "with an answer in reach; words", int(np.mean([len(g.words) for g, _q, _w in all_])),
                  "; the usual word is right", round(float(np.mean([g.what[usual_guess(g)] for g in known])), 3))
            for g, q, w in rng.sample(all_, min(8, len(all_))):
                print("   ", " ".join(n.token for n, _d, _p in sorted(walk(q.root), key=lambda x: x[0].token_index if x[0].token_index is not None else 99)), "|", w, "" if g.what is not None else "NOT KNOWN")


if __name__ == "__main__":
    main()
