"""The practice of ``train_clause.py``: each talk as clauses, the innermost first, every clause as slots, and in every slot one thing with all that hangs on it, folded into two vectors (naomi.folding): the thing itself, and what hangs there.

A clause is a top, or whatever has somebody or something that does it or that it is done to. A slot is the relation in which a thing hangs directly at what the clause says; what the clause says itself is slot 0."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

import repair
from naomi.folding import BESIDE, ROLES, bind, turns
from naomi.maker import NOBODY
from naomi.mind import REL_ID
from naomi.objects import held
from naomi.thinker import ASKED

CORE = tuple(REL_ID[x] for x in ("SUBJECT", "OBJECT", "INDIRECT_OBJECT"))
CODES = 64                      # so many somebodies in a talk have a point of their own to be told apart by; which gets which is drawn anew


def cut(nodes, up, rel, small, into=()) -> list:
    """One tree or more -> [(head, [(node, slot, path)])], the innermost clauses first. ``path``: by which relations the node hangs below the thing in the slot; () is the thing itself. ``small(node)``: it has no meaning of its own (of two in one slot, what has one comes first). ``into``: what only describes a thing and is added to its vector (``objects.held``)"""
    kids, tells, tops = defaultdict(list), defaultdict(list), []
    for x in nodes:
        (tops if up[x] < 0 else tells[up[x]] if x in into else kids[up[x]]).append(x)
    out = []

    def under(x, path):
        """what hangs below x, by paths; of several in the same relation the next hangs beside the one before"""
        by = defaultdict(list)
        for k in kids[x]:
            by[int(rel[k])].append(k)
        for r, ks in by.items():
            p = path + (r,)
            for k in sorted(ks, key=lambda k: (small(k), k)):
                yield k, p
                yield from ((j, p) for j in tells[k])
                yield from under(k, p)
                p = p + (BESIDE,)

    def go(x):
        for k in kids[x]:
            go(k)
        if up[x] < 0 or any(rel[k] in CORE for k in kids[x]):
            out.append((x, [(j, 0, ()) for j in [x] + tells[x]] + [(k, p[0], p[1:]) for k, p in under(x, ())]))
    for t in tops:
        go(t)
    return out


class Clauses:
    """All talks of a course as clauses. ``lessons``: ``train_rethink.Lessons``"""

    def __init__(self, lessons, goals, d, dev):
        self.c, s, near = lessons, lessons.space, lessons.space.near
        F, V = len(near.forms), len(near.big)
        self.paths, rows, says, self.fine = {(): 0}, defaultdict(list), [], np.asarray(goals["fine"]).copy()
        turn, up, rel, who, row, source = (d[k].cpu().numpy() for k in ("turn", "up", "rel", "who", "row", "source"))
        lit, name = goals["lit"].cpu().numpy(), lessons.word.cpu().numpy()
        meant = (s.at[:, s.basic:] != 0).any(1).cpu().numpy()
        no_small = (lambda w: not (w >= NOBODY or repair.BLEND <= w < repair.HOLE or w < V * F))
        self.start = np.zeros((len(turn), 3), np.int64)          # clauses of the question, of what is needed, sentences of the reply
        into = []
        for lo in range(0, len(turn), 512):
            k = slice(lo, lo + 512)
            real, w = d["turn"][k].long() >= 0, d["who"][k].long()
            into.append(held(d["up"][k].long(), d["rel"][k].long(), real, w, lessons.lies[d["row"][k].long()].to(s.at.dtype), s.basic).cpu().numpy())
        into = np.concatenate(into)
        for t in np.nonzero(self.fine)[0]:
            down = set(np.nonzero(into[t])[0].tolist())
            here = np.nonzero((turn[t] >= 0))[0]
            first = {}
            for x in here:
                if who[t, x] >= 0:
                    first.setdefault(int(who[t, x]), int(row[t, x]))
            asked = [x for x in here if source[t, x] == ASKED]
            told = defaultdict(list)
            for x in here:
                if source[t, x] != ASKED:
                    told[int(turn[t, x])].append(x)
            size = (lambda x: who[t, x] < 0 and not meant[row[t, x]])
            groups = [(0, cut(asked, up[t], rel[t], size, down), 0, 0)] + [(1, cut(told[k], up[t], rel[t], size, down), k, 1 if lit[t, told[k][0]] else 2) for k in sorted(told)]
            n = [0, 0, 0]
            for part, cs, when, needed in groups:                 # what is not needed is kept too: the eyes may bring it
                for head, items in cs:
                    for x, slot, path in items:
                        rows[part].append((t, n[part], slot, self.paths.setdefault(path, len(self.paths)), int(row[t, x]) if who[t, x] < 0 else first[int(who[t, x])], int(who[t, x]), when, needed, int(source[t, x])))
                    n[part] += 1
            g = goals["say"][t]
            mine = [y for y in range(len(g)) if g[y] >= 0]
            if any(g[y] == repair.HOLE for y in mine) or any(g[y] >= NOBODY and int(g[y] - NOBODY) not in first for y in mine):
                self.fine[t] = False
                continue
            cs = [c for c in cut(mine, goals["up"][t], goals["rel"][t], lambda y: no_small(g[y])) if goals["up"][t][c[0]] < 0]
            for k, (head, items) in enumerate(sorted(cs)):       # each sentence whole: a clause inside it is in its slot
                for y, slot, path in items:
                    w = int(g[y])
                    rows[2].append((t, k, slot, self.paths.setdefault(path, len(self.paths)), first[w - NOBODY] if w >= NOBODY else -1, w - NOBODY if w >= NOBODY else -1, 0, 1, w if w < NOBODY else -1))
            self.start[t] = n[0], n[1], len(cs)
        self.rows = [torch.tensor(rows[k], dtype=torch.long, device=dev) for k in range(3)]
        self.at = [torch.searchsorted(r[:, 0].contiguous(), torch.arange(len(turn) + 1, device=dev)) for r in self.rows]
        self.start = torch.from_numpy(self.start).to(dev)
        self.fine = torch.from_numpy(self.fine).to(dev)
        self.turn, deep = turns(s.at.shape[1]).to(dev), max(1, max(map(len, self.paths)))
        self.ways = torch.tensor([list(p) + [0] * (deep - len(p)) for p in self.paths], device=dev)     # [paths, deepest]
        gen = torch.Generator().manual_seed(7)
        code = torch.randn(CODES, s.at.shape[1], generator=gen)
        code[:, :s.basic] = 0
        self.code = (code / code.norm(dim=1, keepdim=True)).to(dev)

    def somebody(self, who, mix):
        """The point by which each is told apart. ``mix`` [CODES]: which gets which"""
        return self.code[mix[who.clamp(min=0) % CODES]] * (who >= 0)[:, None]

    def folded(self, part, ids, mix):
        """The clauses of ``ids`` [B] -> ([B, C, ROLES, 2, K] every slot: the thing itself, and what hangs there; [B, C, 3] when it was said, whether it is needed (1; 2 if not, 0 where there is no clause) and where it comes from)"""
        s, r = self.c.space, self.rows[part]
        lo, hi = self.at[part][ids], self.at[part][ids + 1]
        n = hi - lo
        b = torch.repeat_interleave(torch.arange(len(ids), device=r.device), n)
        k = torch.arange(int(n.sum()), device=r.device) - torch.repeat_interleave(n.cumsum(0) - n, n) + lo[b]
        x = r[k]
        if part == 2:
            v = torch.where((x[:, 8] >= 0)[:, None], self.c.point(x[:, 8]), s.at[x[:, 4].clamp(min=0)])
        else:
            v = torch.where((x[:, 5] >= 0)[:, None], s.at[x[:, 4]], self.c.lies[x[:, 4]].to(s.at.dtype))
        v = v + self.somebody(x[:, 5], mix)
        C, K = max(1, int(x[:, 1].max()) + 1) if len(x) else 1, v.shape[1]
        below = x[:, 3] > 0
        v = bind(v.float(), self.turn, self.ways[x[:, 3]])
        out = torch.zeros(len(ids) * C * ROLES * 2, K, device=v.device).index_add_(0, ((b * C + x[:, 1]) * ROLES + x[:, 2]) * 2 + below.long(), v)
        note = torch.zeros(len(ids), C, 3, dtype=torch.long, device=v.device)
        note[b, x[:, 1]] = torch.stack([x[:, 6], x[:, 7] if part else torch.ones_like(x[:, 7]), x[:, 8] if part < 2 else x[:, 8] * 0], 1)
        return out.view(len(ids), C, ROLES, 2, K), note
