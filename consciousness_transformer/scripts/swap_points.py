"""Puts new points under practice that is ready to train on (``train_clause.py --prepare``), without reading a sentence again.

    python scripts/swap_points.py NEW.npz IN.gz OUT.gz [--old OLD.npz]

What lies in such a file is mostly numbers of rows and words, and these stay. Made from points are only
  words[0]   the words that the decoder knows, each the point of its meaning;
  at, said   every thing that was heard: one meaning, or all meanings of a spelling by how usual each is (Numbers.mixed), or several words said as one;
  lies       the word that is nearest to it, and ``where`` the words of the right replies: one word, or several in one ("red ball"), added up.
For each of them it is found out with the old points what it was made of, and it is made again of the same with the new ones. Nothing is written if the words do not come out as they were; of all else it is told how much does not. The basic dimensions stay as they are.
What was worked out from words (links, shared kinds, which words may be others) is about words, and a word stays the same word: what was the nearest word to a thing stays its word."""
from __future__ import annotations

import argparse
import gzip
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from build_points import seen                                   # noqa: E402

BLEND = 10 ** 7                 # as scripts/repair.py
SAME = 0.01                     # so near is the same but for rounding
TAGS = "NOUN", "VERB", "ADJ", "ADV", "AUX", "ADP", "DET", "PRON", "SCONJ", "CCONJ", "PART", "INTJ"


def closest(x, bank, size, at_once=1024):
    """-> (which of ``bank`` [n], how far [n])"""
    who = [(size - 2 * y @ bank.T).argmin(1) for y in (x[i:i + at_once] for i in range(0, len(x), at_once))]
    who = np.concatenate(who) if who else np.zeros(0, int)
    return who, ((x - bank[who]) ** 2).sum(1) ** 0.5


def spellings(at) -> sparse.csr_matrix:
    """[spellings as a part of speech, meanings] how usual each meaning of each is: all that ``Numbers.mixed`` can have mixed"""
    from nltk.corpus import wordnet as wn
    from naomi.memory import usual
    from naomi.words import GIVEN, _INFLECTED
    found, marks = {}, ((), (sorted(_INFLECTED)[0],))
    words = [(w, p, m) for w in GIVEN.of("en").in_text() for p in TAGS for m in marks] + [(w.replace("_", " "), p, ()) for p, q in zip(TAGS, "nvar") for w in wn.all_lemma_names(q)]
    for w, p, m in words:
        for strict in (True, False):
            lemma, senses = GIVEN.meanings(w, p, "en", m, strict=strict)
            if senses:
                found.setdefault((lemma, tuple(senses)), len(found))
    r, c, v = [], [], []
    for (lemma, senses), k in found.items():
        for much, s in zip(usual(lemma, senses), senses):
            if s in at:
                r.append(k), c.append(at[s]), v.append(much)
    return sparse.csr_matrix((v, (r, c)), (len(found), len(at)), dtype=np.float32)


class Swap:
    def __init__(self, old, new, senses):
        """``old``, ``new``: files of points; ``senses``: the decoder's words"""
        o, n = np.load(old), np.load(new)
        names = [str(m) for m in o["meanings"]]
        if names != [str(m) for m in n["meanings"]] or list(o["names"]) != list(n["names"]):
            raise SystemExit("These are not the same meanings on the same dimensions.")
        self.at = {m: i for i, m in enumerate(names)}
        self.old, self.new = o["place"], n["place"]
        self.words = np.array([self.at[s] for s in senses])
        self.see, self.big = seen(self.old), (seen(self.old[self.words]).astype(np.float16), seen(self.new[self.words]).astype(np.float16))
        self.size, self.bank = (self.see ** 2).sum(1), self.big[0].astype(np.float32)
        self.bank_size = (self.bank ** 2).sum(1)
        self.mix = None

    def made(self, x):
        """What the rows ``x`` [n, meaning] were made of -> [n, meanings] how much of each (sparse), to be added before the root is drawn"""
        i, far = closest(x, self.see, self.size)
        w, d = closest(x, self.bank, self.bank_size)            # where two meanings have one point: the one that there is a word for
        i, good = np.where(d < np.maximum(far, SAME), self.words[w], i), np.minimum(far, d) < SAME
        out = sparse.csr_matrix((good.astype(np.float32), (np.arange(len(x)), i)), (len(x), len(self.see))).tolil()
        left = np.nonzero(~good)[0]
        if len(left):
            if self.mix is None:
                self.mix = spellings(self.at)
                m = seen(np.asarray(self.mix @ self.old.astype(np.float32)))
                self.mixed, self.mixed_size = m, (m ** 2).sum(1)
            j, far = closest(x[left], self.mixed, self.mixed_size)
            for k, a in zip(left[far < SAME], j[far < SAME]):
                out[k] = self.mix[a]
            for k in left[far >= SAME]:                         # said in several words, or meanings that no spelling has together: whichever few add up to it
                out[k] = self.few(x[k])
        return out.tocsr()

    def few(self, x, most=10):
        y = np.sign(x) * (x * 16.0) ** 2
        if not hasattr(self, "straight"):
            self.straight = self.old.astype(np.float32)
            self.long = np.maximum((self.straight ** 2).sum(1) ** 0.5, 1e-6)
        have, left, much = [], y, None
        for _ in range(most):
            have.append(int((self.straight @ left / self.long).argmax()))
            much = np.linalg.lstsq(self.straight[have].T, y, rcond=None)[0]
            left = y - much @ self.straight[have]
            if (left ** 2).sum() < 1e-4 * (y ** 2).sum():
                break
        return sparse.csr_matrix((much, ([0] * len(have), have)), (1, len(self.see)), dtype=np.float32)

    def course(self, c: dict, F: int) -> dict:
        """Changes the course ``c`` -> what could not be made again as it was"""
        K, V, bad = c["basic"], len(self.words), {}
        a = c["at"]
        on = np.nonzero((a[:, K:] != 0).any(1))[0]
        of = self.made(a[on, K:])
        again = seen(np.asarray(of @ self.old.astype(np.float32)))
        far = ((again - a[on, K:]) ** 2).sum(1) ** 0.5
        bad["things"], bad["things, not as they were"] = len(on), int((far > SAME).sum())
        where_ = {r.tobytes(): i for i, r in enumerate(a)}      # ``said``: some of these rows
        said = np.array([where_[r.tobytes()] for r in c["said"]], int)
        a[on, K:] = seen(np.asarray(of @ self.new.astype(np.float32)))
        c["said"] = a[said]
        l = c["lies"]
        on = np.nonzero((l[:, K:] != 0).any(1))[0]
        w, far = closest(l[on, K:].astype(np.float32), self.bank, self.bank_size)
        bad["words of things, not as they were"] = int((far > SAME).sum())
        l[on, K:] = self.big[1][w]
        now = self.new[self.words]
        x = a[on[:: max(1, len(on) // 1500)]]                   # how often the nearest word is another with the new points
        same = closest(x[:, K:], self.big[1].astype(np.float32), (self.big[1].astype(np.float32) ** 2).sum(1))[0] == w[:: max(1, len(on) // 1500)]
        bad["still the nearest word, share"] = round(float(same.mean()), 3) if len(same) else 1.0
        bad.update(self.replies(c, F, K, V))
        return bad

    def replies(self, c, F, K, V) -> dict:
        """``where``: the words of the right replies"""
        words, where_ = c["words"], c["where"]
        one = np.nonzero(words < V * F)[0]
        wrong = int((np.abs(where_[one, K:] - self.big[0][words[one] // F]).max(1) > 1e-3).sum()) if len(one) else 0
        where_[one, K:] = self.big[1][words[one] // F]
        several = [k for k in np.nonzero(words >= BLEND)[0] if (where_[k, K:] != 0).any()]
        place = {int(words[k]): k for k in several}
        beside = {}                                             # a blend -> the words of the talks that it is said in
        for D in (c["train"], *(D for D, _t in c["tests"].values())):
            word, rows, at = D["word"] if "word" in D else c["train"]["word"], D["rows"], D["at"]
            for p in (2, 3):
                for r in rows[p][rows[p][:, 8] >= BLEND]:
                    got = beside.setdefault(int(r[8]), [])
                    if len(got) < 2 and int(r[0]) not in [t for t, _s in got]:
                        t = int(r[0])
                        s = [word[x[:, 4]] for q in (0, 1) for x in (rows[q][at[q][t]:at[q][t + 1]],)] + [x[(x[:, 8] >= 0) & (x[:, 8] < V * F), 8] // F for q in (2, 3) for x in (rows[q][at[q][t]:at[q][t + 1]],)]
                        s = np.unique(np.concatenate(s))
                        got.append((t, s[s >= 0]))
        missed = 0
        for w, k in place.items():
            parts = self.parts(where_[k, K:].astype(np.float32), np.unique(np.concatenate([s for _t, s in beside.get(w, [])] or [np.zeros(0, int)])))
            if parts is None:
                missed += 1
            else:
                where_[k, K:] = self.big[1][parts].astype(np.float32).sum(0)
        return {"words of replies": len(words), "one word, not as it was": wrong, "several words in one": len(place), "of these not found": missed}

    def parts(self, x, some, most=6):
        """Which words of ``some`` add up to ``x``, each as often as it is in there; of all words if these do not"""
        def tried(pool):
            left, out = x, []
            for _ in range(most):
                if (left ** 2).sum() < SAME ** 2:
                    return out
                b = self.bank[pool]
                if len(pool) < 400:                             # the best two at once
                    near = ((left ** 2).sum() + self.bank_size[pool] - 2 * b @ left)
                    two = near[:, None] + self.bank_size[pool] + 2 * b @ b.T - 2 * (b @ left)[None]
                    i, j = np.unravel_index(two.argmin(), two.shape)
                    if two[i, j] < near.min() and two[i, j] < SAME:
                        out += [pool[i], pool[j]]
                        left = x - self.bank[out].sum(0)
                        continue
                i = (self.bank_size[pool] - 2 * b @ left).argmin()
                out.append(pool[i])
                left = x - self.bank[out].sum(0)
            return out if (left ** 2).sum() < SAME ** 2 else None
        return (tried(some) if len(some) else None) or tried(np.arange(len(self.bank)))


def main():
    from build_points import SPACE
    ap = argparse.ArgumentParser()
    ap.add_argument("new"), ap.add_argument("file"), ap.add_argument("out"), ap.add_argument("--old", default=SPACE)
    a = ap.parse_args()
    t0 = time.time()
    with gzip.open(a.file, "rb") as f:
        d = pickle.load(f)
    s = Swap(a.old, a.new, d["facts"]["senses"])
    if not np.array_equal(s.big[0], d["words"][0]):
        raise SystemExit("The words of this file do not lie where the old points have them: nothing written.")
    d["words"][0] = s.big[1]
    for k, c in enumerate(d["courses"]):
        print(k, s.course(c, len(d["words"][1])), f"{time.time() - t0:.0f} s", flush=True)
    with gzip.open(a.out, "wb", compresslevel=3) as f:
        pickle.dump(d, f, protocol=4)
    print(f"written {a.out}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
