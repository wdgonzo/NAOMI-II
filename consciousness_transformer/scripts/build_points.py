"""The points of all meanings, mended: describing words get their qualities back, words of one family lie together, and opposites stand against each other.

    python scripts/build_points.py OUT.npz [--space mind_space.npz] [--held]

Every dimension and every meaning stays where it was, so a net that has learned on the old points can go on from there. What comes out is licensed as what goes in (share-alike) and does not belong in the repository.

1. Qualities back. ``place`` has the qualities of adjectives and adverbs only where a source states them, all else is nothing. ``near`` was made of the whole of them: the square roots of the places, less the average of the part of speech, mixed by one
   table, and each row by its own largest. The table is found again from nouns and verbs, where both sides are known; how long a row was, from its broad kinds, which ``place`` has for all. What a source states stays as it is stated.
2. Families. A describing word is drawn to the things that the wordnet derives from it (blue, blueness), unless they are physical things; an adverb to its adjective; what stands beside a word ("similar", "see also") a little.
3. Opposites. A describing word is pushed away from what the wordnet calls its opposite, and from the opposite of what it stands beside. So happy, which the wordnet sets against "unhappy" alone, comes to stand against sad by way of glad. That is done ``ROUNDS``
   times, each time beginning from what the word is by itself. Nouns and verbs are not touched: a man and a woman are alike in nearly all.

Each link is one of the wordnet's, and ``rules_out`` says for each two that are opposites how that was found (HOW). Judged as the mind sees it: square roots, over EVEN."""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
SPACE = "/mnt/user-data/uploads/mind_space.npz"
EVEN = 16.0                     # as naomi.words_near.EVEN (a test holds them together)
FAMILY, BESIDE, AGAINST = 1.5, 0.5, 0.8         # how hard each link draws or pushes, beside the word itself (1)
ROUNDS = 3
APART = 0.1                     # no two meanings come closer than this that were not so before: the chat speaks by the nearest point
KINDS = 0.5                     # broad kinds of describing words count by so much: opposites have them in common
HOW = ["stated", "beside a word whose opposite is stated", "of the family of two opposites", "see also a word whose opposite is stated", "each beside one of two opposites"]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def seen(place):
    """Places as the mind sees them"""
    v = np.asarray(place, np.float32)
    return np.sign(v) * np.abs(v) ** 0.5 / EVEN


def unseen(x):
    """``seen`` undone"""
    return np.sign(x) * (x * EVEN) ** 2


def part_of_speech(meanings):
    return np.array([m.rsplit(".", 2)[1].replace("s", "a") for m in meanings])


def whole(place, near, pos, met, Q):
    """``seen`` places with the qualities of describing words as they were before they were taken out, less the average of their part of speech"""
    B = seen(place)
    mean = {p: B[(pos == p) & met].mean(0) for p in "nvar"}
    known = np.nonzero(np.isin(pos, ["n", "v"]))[0]
    D = B[known] - np.where((pos[known] == "n")[:, None], mean["n"], mean["v"])
    X, C = unit(near[known].astype(np.float32)), B.shape[1]
    table = np.linalg.solve(X.T @ X + 1e-3 * np.eye(C, dtype=np.float32), X.T @ unit(D))
    for p in "ar":
        i = np.nonzero(pos == p)[0]
        g, k = unit(near[i].astype(np.float32)) @ table, B[i, Q:] - mean[p][Q:]
        long_ = (g[:, Q:] * k).sum(1) / np.maximum((g[:, Q:] ** 2).sum(1), 1e-9)
        B[i, :Q] = np.where(B[i, :Q] != 0, B[i, :Q], g[:, :Q] * np.maximum(long_, 0)[:, None])
    return B


def links(meanings, pos, things) -> dict:
    """What the wordnet links, by rows: {name: [pairs]}. ``things`` [meanings]: physical things"""
    from read_glosses3 import wordnet_as_named
    _wn, named = wordnet_as_named()
    at, out = {m: i for i, m in enumerate(meanings)}, defaultdict(set)
    for m, i in at.items():
        s = named[m]
        for l in s.lemmas():
            for kind, others in (("derived", l.derivationally_related_forms()), ("pertains", l.pertainyms()), ("opposite", l.antonyms())):
                for o in others:
                    out[kind].add((i, at[o.synset().name()]))
        for kind, others in (("attribute", s.attributes()), ("similar", s.similar_tos()), ("also", s.also_sees())):
            out[kind] |= {(i, at[o.name()]) for o in others}
    out = {k: sorted({(min(p), max(p)) for p in v if p[0] != p[1]}) for k, v in out.items()}
    for k in ("derived", "pertains", "attribute"):              # a lamp is no family of "not heavy", nor a dog of "dogged"
        out[k] = [(a, b) for a, b in out[k] if not (things[a] or things[b])]
    return out


def hidden(pairs, meanings):
    """A fifth of the pairs, always the same, to be kept out of the making -> (the rest, these)"""
    h = [hashlib.md5(f"{meanings[a]}|{meanings[b]}".encode()).digest()[0] < 51 for a, b in pairs]
    return [p for p, x in zip(pairs, h) if not x], [p for p, x in zip(pairs, h) if x]


def mended(B, pos, L, Q, family=FAMILY, beside=BESIDE, against=AGAINST, rounds=ROUNDS, kinds=KINDS):
    """``B`` [meanings, dims] as the mind sees them -> the same with families together and opposites apart. Only describing words move"""
    n, tells = len(B), np.isin(pos, ["a", "r"])

    def graph(several):
        """each row: the mean of what it is linked with; a weak link by itself draws only weakly"""
        r, c, w = [], [], []
        for pairs, much in several:
            for a, b in pairs:
                r += [a, b]; c += [b, a]; w += [much, much]
        W = sparse.csr_matrix((w, (r, c)), (n, n), dtype=np.float32)
        s = np.asarray(W.sum(1)).ravel()
        return sparse.diags(np.minimum(1, s) / np.maximum(s, 1e-9)).astype(np.float32) @ W
    describes = (lambda pairs: [(a, b) for a, b in pairs if tells[a] and tells[b]])
    G = [graph([(L["derived"], 1.0), (L["pertains"], 1.0), (L["attribute"], 0.2)])[tells], graph([(describes(L["similar"]), 1.0), (describes(L["also"]), 1.0)])[tells], graph([(describes(L["opposite"]), 1.0)])[tells]]
    own, long_ = B[tells].copy(), float(np.linalg.norm(B[pos == "n"], axis=1).mean())
    told = own[:, :Q]
    own[:, Q:] *= kinds
    own, Y = unit(own), unit(B)
    Y[tells] = own
    for _ in range(rounds):
        new = own + family * (G[0] @ Y) + beside * (G[1] @ Y)
        new[:, :Q] -= against * (G[2] @ Y)[:, :Q]               # what opposites are is another matter than how: broad kinds do not turn round
        Y[tells] = unit(new)
    out = B.copy()
    out[tells] = Y[tells] * long_
    return out


def kept(B, told, old, tells, least=APART) -> tuple:
    """What was ``told`` [meanings, qualities] stays as ``old`` has it; and where two meanings have come closer than ``least`` and were not before, what sets them apart is made as large as that. -> (the points, how many were moved)"""
    Q, rows, moved = told.shape[1], np.nonzero(tells)[0], set()
    B[:, :Q] = np.where(told, old[:, :Q], B[:, :Q])
    for _ in range(12):
        far, who = nearest(B, rows)
        k = far < least * 0.999
        k[k] = ((old[rows[k]] - old[who[k]]) ** 2).sum(1) ** 0.5 >= least
        if not k.any():
            break
        step = B[rows[k]] - B[who[k]]
        step *= ((least * 1.05 - far[k]) / np.maximum(far[k], 1e-6) / 2)[:, None]
        step[:, :Q] *= ~told[rows[k]]
        to, B = B[rows[k]] + step, B.copy()
        for i, j, s in zip(rows[k], who[k], step):              # the other goes the other way, if it may move and does not do so by itself
            if tells[j]:
                B[j] -= s * np.concatenate([~told[j], np.ones(B.shape[1] - Q, bool)]) * 0.5
        B[rows[k]] = to
        moved |= set(rows[k].tolist())
        rows = np.unique(np.concatenate([rows[k], who[k][tells[who[k]]]]))
    return B, len(moved)


def rules_out(L, pos):
    """-> [n, 3] (one, other, which of HOW), each two once, by the nearest way"""
    found, near, kin, also = {}, defaultdict(set), defaultdict(set), defaultdict(set)
    for k, to in (("similar", near), ("derived", kin), ("pertains", kin), ("also", also)):
        for a, b in L[k]:
            to[a].add(b), to[b].add(a)
    put = (lambda a, b, how: a != b and found.setdefault((min(a, b), max(a, b)), how))
    stated = L["opposite"]
    for a, b in stated:
        put(a, b, 0)
    for how in (1, 2, 3, 4):
        for a, b in stated:
            if how == 1:
                [put(x, b, 1) for x in near[a]], [put(a, y, 1) for y in near[b]]
            elif how == 2:                                      # happiness and unhappiness, slowly and quickly
                [put(x, y, 2) for x in kin[a] for y in kin[b] if pos[x] == pos[y]]
            elif how == 3:
                [put(x, b, 3) for x in also[a]], [put(a, y, 3) for y in also[b]]
            else:
                [put(x, y, 4) for x in near[a] for y in near[b]]
    alike = {p for k in ("similar", "derived", "pertains", "also") for p in L[k]}
    return np.array([(a, b, h) for (a, b), h in sorted(found.items()) if h == 0 or (a, b) not in alike], np.int32)


class Judge:
    """What is wanted of the points, measured as the mind sees them"""
    PAIRS = [("blue.s.01", "blue.n.01"), ("happy.a.01", "sad.a.01"), ("tall.a.01", "short.a.03"), ("hot.a.01", "cold.a.01"), ("large.a.01", "small.a.01"), ("good.a.01", "bad.a.01"), ("happy.a.01", "glad.a.01"), ("large.a.01", "huge.s.01"), ("happy.a.01", "happiness.n.01"), ("light.a.01", "lamp.n.01"), ("light.a.01", "light.n.02"), ("light.a.01", "light.a.02"), ("quickly.r.01", "slowly.r.01"), ("quickly.r.01", "quick.s.01")]

    def __init__(self, meanings, pos, L, things):
        self.at, self.pos, self.L, self.M = {m: i for i, m in enumerate(meanings)}, pos, L, meanings
        has = (lambda p, a, b: {pos[p[0]], pos[p[1]]} == {a, b})
        two = (lambda ps, a, b: np.array([p if pos[p[0]] == a else p[::-1] for p in ps if has(p, a, b)]).reshape(-1, 2))
        self.sets = {"adjective and its noun": two(L["derived"], "a", "n"), "adverb and its adjective": two(L["pertains"], "r", "a"), "stated opposites, adjectives": two(L["opposite"], "a", "a"), "stated opposites, adverbs": two(L["opposite"], "r", "r"),
                     "stated opposites, nouns": two(L["opposite"], "n", "n"), "stated opposites, verbs": two(L["opposite"], "v", "v"), "stand beside each other": two(L["similar"], "a", "a")}
        rng = np.random.default_rng(0)
        self.sets["any two describing words"] = rng.choice(np.nonzero(pos == "a")[0], (4000, 2))
        self.sets["any adjective and any noun"] = np.stack([rng.choice(np.nonzero(pos == p)[0], 4000) for p in "an"], 1)
        self.some = rng.permutation(len(self.sets["adjective and its noun"]))[:400]

    def __call__(self, B) -> dict:
        U, out = unit(B), {}
        for k, e in self.sets.items():
            out[k] = float((U[e[:, 0]] * U[e[:, 1]]).sum(1).mean()) if len(e) else 0.0
        e = self.sets["adjective and its noun"][self.some]
        s, me = U[e[:, 0]] @ U.T, (U[e[:, 0]] * U[e[:, 1]]).sum(1)
        out["that noun's rank among all, median"] = float(np.median((s > me[:, None] + 1e-6).sum(1) - 1))
        for a, b in self.PAIRS:
            if a in self.at and b in self.at:
                out[f"{a} / {b}"] = float(U[self.at[a]] @ U[self.at[b]])
        return out

    def near(self, B, word, k=8, which=None):
        """The ``k`` nearest by distance, as the chat looks for them"""
        i = self.at[word]
        far = ((B - B[i]) ** 2).sum(1)
        far[i] = np.inf
        return [self.M[j] for j in np.argsort(far)[:k]]


def nearest(B, rows, at_once=512):
    """How far each of ``rows`` is from the nearest other -> (how far [n], which [n])"""
    size, far, who = (B ** 2).sum(1), [], []
    for lo in range(0, len(rows), at_once):
        r = rows[lo:lo + at_once]
        d = size[r][:, None] + size - 2 * B[r] @ B.T
        d[np.arange(len(r)), r] = np.inf
        j = d.argmin(1)
        who.append(j), far.append(((B[r] - B[j]) ** 2).sum(1) ** 0.5)
    return np.concatenate(far), np.concatenate(who)


class Space:
    def __init__(self, path=SPACE):
        from read_glosses3 import wordnet_as_named
        z = np.load(path)
        self.meanings, self.names, self.Q, self.place = [str(m) for m in z["meanings"]], z["names"], int(z["qualities"]), z["place"]
        self.pos = part_of_speech(self.meanings)
        named = wordnet_as_named()[1]
        met = np.array([any(l.count() for l in named[m].lemmas()) for m in self.meanings])
        top = named["physical_entity.n.01"]
        self.things = np.array([p == "n" and any(top in path for path in named[m].hypernym_paths()) for m, p in zip(self.meanings, self.pos)])
        self.L = links(self.meanings, self.pos, self.things)
        self.whole = whole(self.place, z["near"], self.pos, met, self.Q)


def table(columns: dict):
    first = next(iter(columns.values()))
    print(f"{'':44s}" + "".join(f"{k:>12s}" for k in columns))
    for k in first:
        print(f"{k:44s}" + "".join(f"{c[k]:12.2f}" for c in columns.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"), ap.add_argument("--space", default=SPACE), ap.add_argument("--held", action="store_true", help="also makes them without a fifth of the links, and judges them by that fifth")
    a = ap.parse_args()
    s = Space(a.space)
    print({k: len(v) for k, v in s.L.items()}, "links")
    every = Judge(s.meanings, s.pos, s.L, s.things)
    if a.held:
        rest, held = {}, {}
        for k, v in s.L.items():
            rest[k], held[k] = hidden(v, s.meanings) if k in ("derived", "pertains", "opposite") else (v, v)
        j = Judge(s.meanings, s.pos, held, s.things)
        print("LINKS THAT WERE KEPT OUT OF THE MAKING"), table({"before": j(seen(s.place)), "after": j(mended(s.whole, s.pos, rest, s.Q))})
    still = np.isin(s.pos, ["n", "v"])
    B, moved = kept(mended(s.whole, s.pos, s.L, s.Q), (s.place[:, :s.Q] != 0) & ~still[:, None], seen(s.place), ~still)
    print(moved, "meanings were moved a little, so as not to fall together with another")
    place = unseen(B).astype(np.float16)
    place[still] = s.place[still]
    table({"before": every(seen(s.place)), "qualities": every(s.whole), "after": every(seen(place))})
    r = rules_out(s.L, s.pos)
    print("rules out:", {h: int((r[:, 2] == k).sum()) for k, h in enumerate(HOW)})
    np.savez_compressed(a.out if a.out.endswith(".npz") else a.out + ".npz", meanings=np.array(s.meanings), names=s.names, place=place, qualities=s.Q, rules_out=r, how=np.array(HOW))
    print("written", a.out)


if __name__ == "__main__":
    main()
