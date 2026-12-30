"""What is known of the world, as links from meaning to meaning that can be followed one at a time.

Nothing here is learned and nothing is laid before the mind by itself: it stands at a meaning, sees the links that go out from there, and takes one or none (naomi.facts only says what is there). A new fact is one more link; nothing has to be trained again for it.

A link is (from, kind, to). Each is there both ways, so that one can go from the part to the whole as well as from the whole to the part; ``kind`` below 0 is the way back."""
from __future__ import annotations

import numpy as np


class Facts:
    def __init__(self, links, size: int):
        """``links`` [n, 3] (from, kind from 1 up, to); ``size``: how many meanings there are"""
        x = np.asarray(links, dtype=np.int64).reshape(-1, 3)
        assert len(x) == 0 or x[:, 1].min() > 0
        there = set(map(tuple, x.tolist()))                     # what holds both ways ("is the opposite of") needs no way back
        back = [(t, -k, f) for f, k, t in there if (t, k, f) not in there]
        x = np.unique(np.concatenate([x, np.array(back, dtype=np.int64).reshape(-1, 3)]), axis=0)
        self.size, self.kind, self.to = size, x[:, 1], x[:, 2]
        self.at = np.searchsorted(x[:, 0], np.arange(size + 1))

    def __len__(self) -> int:
        return int((self.kind > 0).sum())

    def of(self, m: int) -> list:
        """[(kind, to)] all that goes out from ``m``"""
        k = slice(self.at[m], self.at[m + 1])
        return list(zip(self.kind[k].tolist(), self.to[k].tolist()))

    def added(self, links) -> "Facts":
        old = np.stack([np.repeat(np.arange(self.size), np.diff(self.at)), self.kind, self.to], 1)
        return Facts(np.concatenate([old[self.kind > 0], np.asarray(links, dtype=np.int64).reshape(-1, 3)]), self.size)

    def way(self, start, goal: int, most: int, kinds=None):
        """The shortest way from any of ``start`` to ``goal`` in at most ``most`` steps -> ([(from, kind, to)], how many links lay open along it), or None. For making practice and for measuring; the mind does not have this."""
        came, now = {int(m): None for m in start}, [int(m) for m in start]
        for _ in range(most + 1):
            if goal in came:
                way = []
                while came[goal] is not None:
                    way.append(came[goal])
                    goal = came[goal][0]
                return way[::-1], sum(len(self.of(f)) for f, _k, _t in way)
            new = []
            for m in now:
                for k, t in self.of(m):
                    if t not in came and (kinds is None or k in kinds):
                        came[t] = (m, k, t)
                        new.append(t)
            now = new
        return None
