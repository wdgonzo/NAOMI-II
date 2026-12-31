"""What the sentences of a talk share with the question and with each other (naomi.seek), and which sentences of other talks can stand in a talk without changing what is right."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

import repair
from build_facts import KINDS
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
