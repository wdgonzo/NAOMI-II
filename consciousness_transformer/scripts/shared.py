"""What the sentences of a talk share with the question and with each other (naomi.seek), and which sentences of other talks can stand in a talk without changing what is right."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

import repair
from build_facts import KINDS
from naomi.clause import NOT_SO, SO
from naomi.seek import KIND, SAME
from naomi.thinker import STORED

UP = KINDS.index("is a kind of") + 1


class Kinds:
    """All that a meaning is a kind of, up to the top"""

    def __init__(self, links):
        self.up, self.known = defaultdict(list), {}
        for a, k, b in links[links[:, 1] == UP].tolist():
            self.up[a].append(b)

    def __call__(self, m) -> frozenset:
        if m not in self.known:
            self.known[m] = frozenset()                         # nothing is a kind of itself, whatever the links say
            self.known[m] = frozenset(x for b in self.up.get(m, ()) for x in (b, *self(b)))
        return self.known[m]


def words_free(D, word, kinds, senses):
    """Adds to ``D``: ``word`` [points] the meaning of each; ``free`` [meanings] things that nothing hangs on but that it is the same thing again: nouns, nobody ("he" is said of a nephew), and none that the way of asking has ("what color"); ``plain`` [talks] where neither what is stored nor a blend of two words plays a part"""
    F, V = len(D.c.space.near.forms), len(D.c.space.near.big)
    person = senses.index("person.n.01")
    often = np.zeros(V)
    rows, at, fine = [r.cpu().numpy() for r in D.rows], [a.cpu().numpy() for a in D.at], D.fine.cpu().numpy()
    for p in (0, 1):
        m = word[rows[p][:, 4]]
        k = (m >= 0) & (rows[p][:, 5] < 0)
        np.add.at(often, np.unique(np.stack([rows[p][k, 0], m[k]]), axis=1)[1], 1)
    free = np.array([s.split(".")[-2:-1] == ["n"] for s in senses[:V]] + [False] * (V - len(senses[:V])))
    free &= often < 0.015 * max(1, fine.sum()) if fine.sum() > 5000 else often < 0
    free &= ~np.array([m == person or person in kinds(m) for m in range(V)])
    needs = rows[1][(rows[1][:, 7] == 1) & (rows[1][:, 8] == STORED), 0]
    blends = np.concatenate([rows[p][(rows[p][:, 5] < 0) & (rows[p][:, 8] >= repair.BLEND) & (rows[p][:, 8] < repair.HOLE), 0] for p in (2, 3)])
    plain = fine.copy()
    plain[needs], plain[blends] = False, False
    if hasattr(D, "way"):
        plain &= (D.way[:, 0, 0] == -1).cpu().numpy()
    D.word, D.free, D.plain = torch.from_numpy(np.asarray(word, np.int64)), torch.from_numpy(free), torch.from_numpy(plain)


MEANINGS = 6                    # so many other meanings of a word come with it in a drill


ASTRAY = 4                      # so far at most it has gone astray when it is to turn back
LONG = 10                       # links that a drill may take: a cat is seven away from an animal


def drills(facts, senses, n=80000, seed=0):
    """"Is iron a metal?" about any noun there is and anything that it is a kind of, one link up or as many as ``LONG``: [n, 2 + MEANINGS + LONG * 3] the word in its first meaning, what it is, other meanings of the word (-1: none), and the way there, which may set out from any of these; and ASTRAY * 3: a way from another of its meanings that does not lead there (-1: none)"""
    rng, words, out = np.random.default_rng(seed), defaultdict(list), []
    for i, s in enumerate(senses):
        name = s.rsplit(".", 2)
        if len(name) == 3 and name[1] == "n":
            words[name[0]].append((int(name[2]), i))
    words = [[i for _k, i in sorted(v)] for v in words.values()]
    ups = (lambda m: [t for k, t in facts.of(m) if k == UP])
    several = [w for w in words if len(w) > 1]
    while len(out) < n:
        these = several if rng.random() < 0.5 else words        # which of its meanings leads there is the hard part
        w = these[rng.integers(len(these))]
        x = goal = w[rng.integers(len(w))]
        for _ in range(rng.integers(1, LONG + 1)):
            up = ups(goal)
            goal = up[rng.integers(len(up))] if up else goal
        if goal in w or not ups(goal) and rng.random() < 0.9:    # that all things are things is soon learned
            continue
        way = facts.way([x], goal, LONG, {UP})[0]
        off, other = [], [m for m in w if m != x and m in w[:MEANINGS + 1]]
        m = other[rng.integers(len(other))] if other else None
        for _ in range(rng.integers(1, ASTRAY + 1) if other else 0):
            up = ups(m)
            if not up:
                break
            off.append((m, UP, up[rng.integers(len(up))]))
            m = off[-1][2]
        if any(t == goal for _f, _k, t in off):                 # that is a way there too
            off = []
        more = ([m for m in w[1:] if m != x][:MEANINGS - (x != w[0])] + ([x] if x != w[0] else []) + [-1] * MEANINGS)[:MEANINGS]
        out.append([w[0], goal, *more, *[v for j in range(LONG) for v in (way[j] if j < len(way) else (-1, -1, -1))], *[v for j in range(ASTRAY) for v in (off[j] if j < len(off) else (-1, -1, -1))]])
    return torch.tensor(out)


def tells(D, tag):
    """Adds to ``D``: ``told`` [talks] the one thing that a talk tells of in one sentence and asks about in the same words, where it is so; -1 where there is none. "Rex is a dog. Is Rex a dog?": there it can be asked as well whether he is an animal, for what is so of a dog is so of an animal too, where something is said of one"""
    rows, at, word = [r.cpu().numpy() for r in D.rows[:2]], [a.cpu().numpy() for a in D.at[:2]], D.word.cpu().numpy()
    tag, free, out = tag.cpu().numpy(), D.free.cpu().numpy(), np.full(len(tag), -1)
    for t in np.nonzero((tag == SO) & D.fine.cpu().numpy() & D.plain.cpu().numpy())[0]:
        q, r = (rows[p][at[p][t]:at[p][t + 1]] for p in (0, 1))
        r = r[(r[:, 7] == 1) & (r[:, 8] != STORED)]
        if not len(r) or len(set(r[:, 6].tolist())) > 1:
            continue
        a, b = ({int(word[x[4]]) for x in y if x[5] < 0 and word[x[4]] >= 0 and free[word[x[4]]]} for y in (q, r))
        if len(a) == 1 and a == b:
            out[t] = a.pop()
    D.told = torch.from_numpy(out).to(D.start.device)


def kinds_asked(D, tag):
    """Adds to ``D``: ``pairs`` [talks, 3], where nothing was told and it is asked whether one is a kind of the other: what is asked about and what it is, where that is so; where it is not so, the third is what it was wrongly asked to be. Else -1"""
    tells(D, tag)
    way, stand, tag, start = (x.cpu().numpy() for x in (D.way, D.stand, tag, D.start))
    told = np.zeros(len(way), bool)
    r = D.rows[1].cpu().numpy()
    told[r[r[:, 8] != STORED, 0]] = True
    long_ = (way[:, :, 0] >= 0).sum(1)
    known = (long_ > 0) & ~told & ((way[:, :, 1] == UP) | (way[:, :, 0] < 0)).all(1)
    goal, out = way[np.arange(len(way)), np.maximum(long_ - 1, 0), 2], np.full((len(way), 3), -1)
    every = set(goal[known].tolist())
    for t in np.nonzero(known)[0]:
        x, k, asked = way[t, 0, 0], goal[t], stand[t].tolist()
        if tag[t] == SO and k in asked and x in asked:
            out[t, :2] = x, k
        elif tag[t] == NOT_SO and k not in asked:
            wrong = [m for m in asked if m in every and m != x]
            if len(wrong) == 1:
                out[t, 2] = wrong[0]
    D.pairs = torch.from_numpy(out).to(D.way.device)


def share(a, b) -> int:
    """``a``, ``b``: (who and what is spoken of, all that this is a kind of)"""
    return SAME * bool(a[0] & b[0]) | KIND * bool(a[0] & b[1] or a[1] & b[0])


def spoken(rows, word, kinds) -> dict:
    """[rows of one talk] -> {turn: (who and what, all that it is a kind of)}. Somebody is a number below 0"""
    out = {}
    for x in rows:
        what = out.setdefault(int(x[6]), (set(), set()))
        if x[5] >= 0:
            what[0].add(-1 - int(x[5]))
        m = int(word[x[4]])
        if m >= 0:
            what[0].add(m)
            what[1].update(kinds(m))
    return out


def shares(D, word, kinds, others=0, seed=0):
    """Adds to ``D``: ``asks`` [talks, M] what each sentence (by its turn) shares with the question, ``among`` [talks, M, M] with each other; with ``others`` also ``far`` [talks, others] other talks, and ``safe`` [talks, others, M] which of their sentences may stand here too"""
    rows, at, fine = [r.cpu().numpy() for r in D.rows[:2]], [a.cpu().numpy() for a in D.at[:2]], D.fine.cpu().numpy()
    N, M, rng = len(fine), int(rows[1][:, 6].max()) + 1 if len(rows[1]) else 1, np.random.default_rng(seed)
    asks, among = np.zeros((N, M), np.uint8), np.zeros((N, M, M), np.uint8)
    all_, told, holds = [None] * N, [None] * N, np.zeros(N, bool)
    for t in np.nonzero(fine)[0]:
        q = spoken([(*x[:6], 0) for x in rows[0][at[0][t]:at[0][t + 1]]], word, kinds).get(0, (set(), set()))
        r = rows[1][at[1][t]:at[1][t + 1]]
        said = spoken(r, word, kinds)
        for i, a in said.items():
            asks[t, i] = share(q, a)
            for j, b in said.items():
                among[t, i, j] = share(a, b)
        source, need = {int(x[6]): int(x[8]) for x in r}, {int(x[6]) for x in r if x[7] == 1}
        told[t] = {i: said[i] for i in said if source[i] != STORED}
        got, new = set(), {i for i in need if asks[t, i]}
        while new:
            got |= new
            new = {i for i in need - got if any(among[t, i, j] for j in got)}
        holds[t] = bool(need) and got == need                   # all that is needed is found by what it speaks of. Where it is not ("what is my name"), another talk's sentence could be it as well
        all_[t] = (q[0].union(*(said[i][0] for i in need)), q[1].union(*(said[i][1] for i in need)))
    D.asks, D.among = torch.from_numpy(asks), torch.from_numpy(among)
    if others:
        far, safe, some = np.zeros((N, others), np.int64), np.zeros((N, others, M), bool), np.nonzero(fine)[0]
        for t in np.nonzero(holds)[0]:
            for k, o in enumerate(rng.choice(some, others)):
                far[t, k] = o
                for i, a in told[o].items():
                    a = {m for m in a[0] if m >= 0}, a[1]       # whoever is spoken of there is somebody else
                    safe[t, k, i] = o != t and bool(a[0]) and not share(({m for m in all_[t][0] if m >= 0}, all_[t][1]), a)
        D.far, D.safe = torch.from_numpy(far), torch.from_numpy(safe)
