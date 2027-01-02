"""The practice of ``train_clause.py``: each talk as clauses, the innermost first, every clause as slots, and in every slot one thing with all that hangs on it, folded into two vectors (naomi.folding): the thing itself, and what hangs there.

A clause is a top, or whatever has somebody or something that does it or that it is done to. A phrase is read as one too, before what it stands in, if anything with a meaning of its own hangs in it ("in the hill", and not "the hill"): what is inside it lies in a slot once, and can be held against what was asked. A slot is the relation in which a thing hangs directly at what the clause says; what the clause says itself is slot 0."""
from __future__ import annotations

from functools import lru_cache
from collections import defaultdict

import numpy as np
import torch

import repair
from naomi.folding import BESIDE, ROLES, bind, loose, turns
from naomi.walk import Objects, nothing
from naomi.maker import NOBODY
from naomi.mind import REL_ID
from naomi.objects import held
from naomi.thinker import ASKED, STORED

CORE = tuple(REL_ID[x] for x in ("SUBJECT", "OBJECT", "INDIRECT_OBJECT"))
CODES = 64                      # so many somebodies in a talk have a point of their own to be told apart by; which gets which is drawn anew


def cut(nodes, up, rel, small, into=()) -> list:
    """One tree or more -> [(head, [(node, slot, path)])], the innermost clauses first. ``path``: by which relations the node hangs below the thing in the slot; () is the thing itself. ``small(node)``: it has no meaning of its own (of two in one slot, what has one comes first). ``into``: what only describes a thing and is added to its vector (``objects.held``)"""
    kids, tells, tops = defaultdict(list), defaultdict(list), []
    for x in nodes:
        (tops if up[x] < 0 else tells[up[x]] if x in into else kids[up[x]]).append(x)
    how = {x: int(rel[x]) for x in nodes}
    for x in list(kids):                                        # of several in the same relation the next hangs beside the one before
        by = defaultdict(list)
        for k in kids[x]:
            by[how[k]].append(k)
        kids[x] = []
        for ks in by.values():
            ks.sort(key=lambda k: (small(k), k))
            kids[x].append(ks[0])
            for a, b in zip(ks, ks[1:]):
                how[b] = BESIDE
                kids[a] = [*kids.get(a, []), b]
    out = []

    def under(x, path):
        """what hangs below x, by paths"""
        for k in kids.get(x, ()):
            p = path + (how[k],)
            yield k, p
            yield from ((j, p) for j in tells[k])
            yield from under(k, p)

    def go(x):
        inside = [go(k) for k in kids[x]]                       # each of them, whatever comes of the others
        if up[x] < 0 or any(inside) or any(how[k] in CORE or not small(k) for k in kids[x]):
            out.append((x, [(j, 0, ()) for j in [x] + tells[x]] + [(k, p[0], p[1:]) for k, p in under(x, ())]))
            return True
        return False
    for t in tops:
        go(t)
    return out


def where(clauses) -> dict:
    """head of a clause -> (head of the clause that it stands in, the slot), for each that stands in one"""
    out = {}
    for x, items in clauses:
        for y, slot, path in items:
            if slot and path == ():
                out[y] = x, slot
    return {y: out[y] for y, _i in clauses if y in out}


def heard(t, turn, up, rel, who, row, source, needed, meant, into, paths: dict, rows, nodes=None) -> tuple:
    """What was said in the talk ``t`` (arrays, one entry for each node), cut into clauses: adds to ``rows`` [0], the question, and [1], all else. ``needed``: by nodes; ``meant``: by rows, whether there is a meaning at all; ``into``: see ``cut``.
    -> ({somebody: the row where they were first spoken of}, [how many clauses the question has, and all else])"""
    here, first, told = np.nonzero(turn >= 0)[0], {}, defaultdict(list)
    for x in here:
        if who[x] >= 0:
            first.setdefault(int(who[x]), int(row[x]))
        if source[x] != ASKED:
            told[int(turn[x])].append(x)
    size = (lambda x: who[x] < 0 and not meant[row[x]])
    groups = [(0, cut([x for x in here if source[x] == ASKED], up, rel, size, into), 0, 0)] + [(1, cut(told[k], up, rel, size, into), k, 1 if needed[told[k][0]] else 2) for k in sorted(told)]
    n = [0, 0, 0]
    for part, cs, when, need in groups:                         # what is not needed is kept too: the eyes may bring it
        for _head, items in cs:
            for x, slot, path in items:
                rows[part].append((t, n[part], slot, paths.setdefault(path, len(paths)), int(row[x]) if who[x] < 0 else first[int(who[x])], int(who[x]), when, need, int(source[x])))
                if nodes is not None:                           # which node of the talk each row is
                    nodes[part].append(int(x))
            n[part] += 1
    return first, n


@lru_cache(maxsize=None)
def turns_on(size, dev):
    """The same for every course: one copy on the machine serves them all."""
    return turns(size).to(dev)


class Clauses:
    """All talks of a course as clauses. ``lessons``: ``train_rethink.Lessons``"""

    def __init__(self, lessons, goals, d, dev):
        self.c, s, near = lessons, lessons.space, lessons.space.near
        F, V = len(near.forms), len(near.big)
        self.paths, rows, says, self.fine = {(): 0}, defaultdict(list), [], np.asarray(goals["fine"]).copy()
        turn, up, rel, who, row, source = (d[k].cpu().numpy() for k in ("turn", "up", "rel", "who", "row", "source"))
        lit, name = goals["need" if "need" in goals else "lit"].cpu().numpy(), lessons.word.cpu().numpy()
        meant = (s.at[:, s.basic:] != 0).any(1).cpu().numpy()
        no_small = (lambda w: not (w >= NOBODY or repair.BLEND <= w < repair.HOLE or w < V * F))
        self.start = np.zeros((len(turn), 3), np.int64)          # clauses of the question, of what is needed, sentences of the reply
        into = []
        for lo in range(0, len(turn), 512):
            k = slice(lo, lo + 512)
            real, w = d["turn"][k].long() >= 0, d["who"][k].long()
            into.append(held(d["up"][k].long(), d["rel"][k].long(), real, w, lessons.lies[d["row"][k].long()].to(s.at.dtype), s.basic).cpu().numpy())
        into = np.concatenate(into)
        slips, slip = [[], []], d["slip"].cpu().numpy() if "slip" in d else None
        for t in np.nonzero(self.fine)[0]:
            at_ = [[], []]
            down = set(np.nonzero(into[t])[0].tolist())
            first, n = heard(t, turn[t], up[t], rel[t], who[t], row[t], source[t], lit[t], meant, down, self.paths, rows, at_)
            if slip is not None:
                for p in (0, 1):
                    slips[p] += slip[t][at_[p]].tolist()
            g = goals["say"][t]
            mine = [y for y in range(len(g)) if g[y] >= 0]
            if any(g[y] == repair.HOLE for y in mine) or any(g[y] >= NOBODY and int(g[y] - NOBODY) not in first for y in mine):
                self.fine[t] = False
                continue
            every = cut(mine, goals["up"][t], goals["rel"][t], lambda y: no_small(g[y]))
            cs = sorted(c for c in every if goals["up"][t][c[0]] < 0)            # each sentence whole: a clause inside it is in its slot
            every = cs + [c for c in every if goals["up"][t][c[0]] >= 0]         # and all of them, those inside after the sentences
            number, stands = {c[0]: k for k, c in enumerate(every)}, where(every)
            rows[4] += [(t, number[y], number[x], slot) for y, (x, slot) in stands.items()]
            for k, (head, items) in enumerate(every):
                for y, slot, path in items:
                    w = int(g[y])
                    if k < len(cs):
                        rows[2].append((t, k, slot, self.paths.setdefault(path, len(self.paths)), first[w - NOBODY] if w >= NOBODY else -1, w - NOBODY if w >= NOBODY else -1, 0, 1, w if w < NOBODY else -1))
                    rows[3].append((t, k, slot, self.paths.setdefault(path, len(self.paths)), first[w - NOBODY] if w >= NOBODY else -1, w - NOBODY if w >= NOBODY else -1, 0, 1, w if w < NOBODY else -1))
            self.start[t] = n[0], n[1], len(cs)
        self.rows = [torch.tensor(rows[k], dtype=torch.long, device=dev) for k in range(4)]
        if slip is not None:
            self.slip = [torch.tensor(x, dtype=torch.long, device=dev) for x in slips]
        self.inner = torch.tensor(rows[4], dtype=torch.long, device=dev).view(-1, 4)        # (talk, clause of the reply, the one that it stands in, the slot)
        self.at = [torch.searchsorted(r[:, 0].contiguous(), torch.arange(len(turn) + 1, device=dev)) for r in self.rows]
        self.start = torch.from_numpy(self.start).to(dev)
        self.fine = torch.from_numpy(self.fine).to(dev)
        self.ready(dev)

    def ready(self, dev):
        if hasattr(self, "free"):
            self.nouns = torch.nonzero(self.free)[:, 0]
            met = torch.zeros_like(self.free)                   # only what is told or asked about can be another: "yes" is a noun as well, and stands in replies alone
            for r in self.rows[:2]:
                m = self.word[r[r[:, 5] < 0, 4]]
                met[m[m >= 0]] = True
            self.free = self.free & met
        s = self.c.space
        self.turn = turns_on(s.at.shape[1], dev)
        gen = torch.Generator().manual_seed(7)
        code = torch.randn(CODES, s.at.shape[1], generator=gen)
        code[:, :s.basic] = 0
        self.code = (code / code.norm(dim=1, keepdim=True)).to(dev)
        self.once()

    KEPT = "rows", "at", "start", "fine", "inner"
    MORE = "stand", "way", "asks", "among", "far", "safe", "word", "free", "plain", "slip"      # where links lead (ways.py), what sentences share and which words may be others (shared.py)
    told = pairs = drills = None                                       # shared.kinds_asked, shared.drills
    trade = None                                                # see ``others_for``

    def small(self) -> dict:
        """All that cannot be worked out in a moment, as arrays"""
        n = (lambda x: [n(y) for y in x] if isinstance(x, list) else x.cpu().numpy().astype(np.int32) if x.dtype == torch.long else x.cpu().numpy())
        return {"paths": list(self.paths), **{k: n(getattr(self, k)) for k in (*self.KEPT, *self.MORE) if hasattr(self, k)}}

    @classmethod
    def of(cls, d: dict, c, dev) -> "Clauses":
        self = cls.__new__(cls)
        t = (lambda x: [t(y) for y in x] if isinstance(x, list) else torch.from_numpy(x).to(dev, torch.long if x.dtype == np.int32 else None))
        self.c, self.paths = c, {p: i for i, p in enumerate(d["paths"])}
        for k in (*self.KEPT, *self.MORE):
            if k in d:
                setattr(self, k, t(d[k]))
        self.ready(dev)
        self.rows, self.place = [x.int() for x in self.rows], [x.int() for x in self.place]       # half as wide as what is reckoned with: there are many, and few are looked up at a time
        return self

    @torch.no_grad()
    def once(self):
        """Every point is bound to every place where it hangs anywhere in these talks, once: in a batch it is only looked up. ``place``: for each row, which of them; as part of its slot, and as part of the clause as one thing"""
        s, dev, P = self.c.space, self.code.device, len(self.paths)
        whole = sorted({(int(r), int(p)) for x in self.rows[:2] for r, p in x[:, 2:4].unique(dim=0).tolist() if r})
        names, more = list(self.paths), {}
        for r, p in whole:                                      # where it hangs in the whole clause: below its slot
            more.setdefault((r,) + names[p], len(more) + P)
        deep = max(map(len, [*names, *more]))
        self.ways = torch.tensor([list(p) + [0] * (deep - len(p)) for p in (*names, *more)], device=dev)
        in_whole = torch.zeros(ROLES * P, dtype=torch.long, device=dev)
        for r, p in whole:
            in_whole[r * P + p] = more[(r,) + names[p]]
        N, W, A = len(s.at), len(self.c.where), len(self.ways)
        things, self.place = [], []
        for part, x in enumerate(self.rows):
            v = torch.where(x[:, 5] >= 0, x[:, 4], N + x[:, 4]) if part < 2 else torch.where(x[:, 8] >= 0, 2 * N + torch.searchsorted(self.c.words, x[:, 8].contiguous()).clamp(max=W - 1), x[:, 4].clamp(min=0))
            things.append(torch.stack([v * A + x[:, 3], v * A + in_whole[x[:, 2] * P + x[:, 3]]], 1))       # the clause itself hangs nowhere: way 0
        all_ = torch.cat(things).unique()
        self.place = [torch.searchsorted(all_, t) for t in things]
        self.bound = torch.empty(len(all_), s.at.shape[1], dtype=torch.half if dev.type == "cuda" else torch.float, device=dev)
        for lo in range(0, len(all_), 4096):
            v, p = all_[lo:lo + 4096].div(A, rounding_mode="floor"), all_[lo:lo + 4096] % A
            y = torch.where((v < N)[:, None], s.at[v.clamp(max=N - 1)].float(), torch.where((v < 2 * N)[:, None], self.c.lies[(v - N).clamp(0, N - 1)].float(), self.c.where[(v - 2 * N).clamp(min=0)].float()))
            self.bound[lo:lo + 4096] = bind(y, self.turn, self.ways[p]).to(self.bound.dtype)
        some = torch.cat([torch.cat([x[:, 3], in_whole[x[:, 2] * P + x[:, 3]]])[torch.cat([x[:, 5], x[:, 5]]) >= 0] for x in self.rows]).unique()
        self.code_at = torch.zeros(A, dtype=torch.long, device=dev)
        self.code_at[some] = torch.arange(len(some), device=dev)
        self.codes = torch.stack([bind(self.code, self.turn, self.ways[p].expand(CODES, -1)) for p in some]) if len(some) else self.code[None]
        self.in_whole = in_whole

    def somebody(self, who, mix):
        """The point by which each is told apart. ``mix`` [CODES]: which gets which"""
        return self.code[mix[who.clamp(min=0) % CODES]] * (who >= 0)[:, None]

    def stands(self, ids, C):
        """[B, C] of each clause of the reply (part 3): which one it stands in, and in which slot; -1 where in none"""
        lo, hi = torch.searchsorted(self.inner[:, 0].contiguous(), ids), torch.searchsorted(self.inner[:, 0].contiguous(), ids, right=True)
        n = hi - lo
        b = torch.repeat_interleave(torch.arange(len(ids), device=ids.device), n)
        x = self.inner[torch.arange(int(n.sum()), device=ids.device) - torch.repeat_interleave(n.cumsum(0) - n, n) + lo[b]]
        out = torch.full((2, len(ids), C), -1, dtype=torch.long, device=ids.device)
        out[0, b, x[:, 1]], out[1, b, x[:, 1]] = x[:, 2], x[:, 3]
        return out[0], out[1]

    def others_for(self, n, much=0.5) -> None:
        """From now on, until it is called with 0: in ``n`` talks at a time words are others, the same everywhere in a talk. What is right does not hang on them (``free``, ``plain``), and it is not to learn that it does"""
        dev = self.code.device
        self.trade = (torch.randint(1, 10 ** 6, (n, 4), device=dev), int(much * 1009)) if n and hasattr(self, "free") and len(self.nouns) else None

    def other(self, b, t, m, part=0):
        """[k] which meaning stands for the meaning ``m`` [k] in the ``b``-th of the talks, which is ``t``; the same one if none does"""
        (r, much), nouns = self.trade, self.nouns
        r = r[b]
        swaps = self.plain[t] & (m >= 0) & self.free[m.clamp(min=0)] & ((m * r[:, 0] + r[:, 1]) % 1009 < much)
        new = nouns[(m * r[:, 2] + r[:, 3]) % 1000003 % len(nouns)]
        out = torch.where(swaps, new, m)
        if self.pairs is not None:                              # whether one is a kind of the other
            (x, k, wrong), d, on = self.pairs[t].unbind(1), self.drills[r[:, 2] % len(self.drills)], (r[:, 1] % 1009 < much) & (m >= 0)
            out = torch.where(on & (m == x), d[:, 0], torch.where(on & (m == k), d[:, 1], torch.where(on & (m == wrong), new, out)))
            if self.told is not None:                           # what he is said to be, and what it is asked whether he is
                out = torch.where((r[:, 1] % 1009 < much) & (m >= 0) & (m == self.told[t]), d[:, 0 if part == 1 else 1], out)
        return out

    def drilled(self, ids):
        """[B] whether the talks ``ids`` ask about something else than they did, that has to be found along the links; and which drill it is"""
        if self.trade is None or self.pairs is None:
            return torch.zeros_like(ids, dtype=torch.bool), torch.zeros_like(ids)
        r, much = self.trade
        return ((self.pairs[ids, 0] >= 0) | (self.told[ids] >= 0)) & (r[:, 1] % 1009 < much), r[:, 2] % len(self.drills)

    def difference(self, part, x, b, t):
        """What is to be added to the rows ``x`` where a word is another -> (which rows, [k, K] from the meaning that was there to the other)"""
        F, V = len(self.c.space.near.forms), len(self.c.space.near.big)
        m = torch.where(x[:, 5] >= 0, -1, self.word[x[:, 4]] if part < 2 else torch.where((x[:, 8] >= 0) & (x[:, 8] < V * F), x[:, 8] // F, -1))
        new = self.other(b, t, m, part)
        k = torch.nonzero(new != m)[:, 0]
        big = self.c.space.near.big
        return k, torch.nn.functional.pad(big[new[k]].float() - big[m[k]].float(), (self.c.space.basic, 0))

    def told_of(self, ids, here):
        """[B, W] the meanings of all that the sentences ``here`` [B, M] of the talks tell of, -1 for none: from there, too, it may go on along what is known"""
        if not hasattr(self, "word"):
            from ways import word_of
            self.word = torch.from_numpy(word_of(self)).to(self.start.device)
        r = self.rows[1]
        lo, hi = self.at[1][ids], self.at[1][ids + 1]
        n = hi - lo
        b = torch.repeat_interleave(torch.arange(len(ids), device=r.device), n)
        x = r[torch.arange(int(n.sum()), device=r.device) - torch.repeat_interleave(n.cumsum(0) - n, n) + lo[b]].long()
        m = self.word[x[:, 4]]
        on = (x[:, 5] < 0) & (x[:, 8] != STORED) & (m >= 0) & (x[:, 6] < here.shape[1]) & here[b, x[:, 6].clamp(max=here.shape[1] - 1)]
        if not on.any():
            return torch.full((len(ids), 1), -1, dtype=torch.long, device=r.device)
        y = torch.stack([b[on], m[on]], 1).unique(dim=0)        # each once
        many = torch.bincount(y[:, 0], minlength=len(ids))
        place = torch.arange(len(y), device=r.device) - torch.repeat_interleave(many.cumsum(0) - many, many)
        return torch.full((len(ids), int(many.max())), -1, dtype=torch.long, device=r.device).index_put((y[:, 0], place), y[:, 1])

    def objects(self, part, ids, mix, keep):
        """Every object in the trees of the talks ``ids``, as they were said (naomi.walk.Objects): each thing with what describes it, and what hangs on it; and where something describes it, that and the bare thing each by itself. ``keep``: (rows [n, 9], [n] which of the talks) -> [n] which to take, whole sentences only"""
        r, P = self.rows[part], len(self.paths)
        lo, hi = self.at[part][ids], self.at[part][ids + 1]
        n = hi - lo
        b = torch.repeat_interleave(torch.arange(len(ids), device=r.device), n)
        k = torch.arange(int(n.sum()), device=r.device) - torch.repeat_interleave(n.cumsum(0) - n, n) + lo[b]
        on = keep(r[k], b)
        b, k = b[on], k[on]
        x = r[k].long()
        if not len(x):
            return nothing(self.turn.shape[-1], self.turn)
        place, some, whose = self.place[part][k].long(), (x[:, 5] >= 0)[:, None], mix[x[:, 5].clamp(min=0) % CODES]
        in_whole = self.in_whole[x[:, 2] * P + x[:, 3]]
        v, w = (self.bound[place[:, i]].float() + self.codes[self.code_at[ways], whose] * some for i, ways in ((0, x[:, 3]), (1, in_whole)))
        if self.trade is not None:
            changed, by = self.difference(part, x, b, ids[b])
            v, w = (y.index_add(0, changed, bind(by, self.turn, self.ways[ways[changed]])) for y, ways in ((v, x[:, 3]), (w, in_whole)))
        if not hasattr(self, "above"):                          # [paths, depth] the path that is so many steps long and leads to it, -1 from itself on
            names, deep = list(self.paths), self.ways.shape[1]
            self.above = torch.tensor([[self.paths.get(p[:d], -1) if d < len(p) else -1 for d in range(deep)] for p in names], device=r.device)
        C = int(x[:, 1].max()) + 1
        where = (lambda slot, path: ((b * C + x[:, 1]) * ROLES + slot) * P + path)
        keys, mine, many = where(x[:, 2], x[:, 3]).unique(return_inverse=True, return_counts=True)
        find = (lambda q: torch.searchsorted(keys, q).clamp(max=len(keys) - 1))
        G, K = len(keys), v.shape[1]
        first = torch.full((G,), len(x), device=r.device).scatter_reduce(0, mine, torch.arange(len(x), device=r.device), "amin")
        path, slot = x[first, 3], x[first, 2]
        bare = loose(v, self.turn, self.ways[x[:, 3]])
        thing = torch.zeros(G, K, device=v.device).index_add_(0, mine, bare)
        hangs = torch.zeros(G, K, device=v.device)
        for d in range(self.above.shape[1]):
            up = self.above[x[:, 3], d]
            i = torch.nonzero((up >= 0) & (x[:, 2] > 0))[:, 0]
            if len(i):
                q = where(x[:, 2], up)[i]
                g = find(q)
                hangs.index_add_(0, g[keys[g] == q], v[i[keys[g] == q]])
        hangs = loose(hangs, self.turn, self.ways[path])
        i = torch.nonzero(x[:, 2] > 0)[:, 0]
        q = where(torch.zeros_like(x[:, 2]), torch.zeros_like(x[:, 2]))[i]
        g = find(q)
        ok = keys[g] == q
        hangs.index_add_(0, g[ok], w[i[ok]])                    # on what the clause says hangs all else
        step = self.ways[path]                                  # the last step of the way there
        long_ = (step > 0).sum(1)
        last = step.gather(1, (long_ - 1).clamp(min=0)[:, None])[:, 0]
        over = torch.where(long_ > 0, self.above[path].gather(1, (long_ - 1).clamp(min=0)[:, None])[:, 0], 0)
        q = ((b[first] * C + x[first, 1]) * ROLES + torch.where(long_ > 0, slot, 0)) * P + over
        up = find(q)
        up = torch.where((keys[up] == q) & ((long_ > 0) | (slot > 0)), up, -1)
        part_of = torch.nonzero(many[mine] > 1)[:, 0]
        cat = (lambda a, c: torch.cat([a, c]))
        zero = torch.zeros_like(part_of)
        out = Objects(cat(torch.stack([thing, hangs], 1), torch.stack([bare[part_of], torch.zeros_like(bare[part_of])], 1)), cat(b[first], b[part_of]), cat(up, mine[part_of]),
                       cat(torch.where(long_ > 0, last, slot), zero), cat(x[first, 6], x[part_of, 6]), cat(x[first, 8], x[part_of, 8]))
        if hasattr(self, "slip") and part < 2:
            most = torch.zeros(G, dtype=torch.long, device=v.device).scatter_reduce(0, mine, self.slip[part][k], "amax")
            out.slip = cat(most, most[mine[part_of]])
        if getattr(self, "made", None) is not None:             # which rows each object was made from, for who asks
            self.made.append((part, k, mine, part_of))
        out.who = cat(x[first, 5], x[part_of, 5])               # who somebody is: only to tell them apart where the talk is over
        return out

    def folded(self, part, ids, mix, whole=False):
        """The clauses of ``ids`` [B] -> ([B, C, ROLES, 2, K] every slot: the thing itself, and what hangs there; [B, C, 3] when it was said, whether it is needed (1; 2 if not, 0 where there is no clause) and where it comes from); ``whole``: and [B, C, 2, K] each clause as one thing"""
        r, P = self.rows[part], len(self.paths)
        lo, hi = self.at[part][ids], self.at[part][ids + 1]
        n = hi - lo
        b = torch.repeat_interleave(torch.arange(len(ids), device=r.device), n)
        k = torch.arange(int(n.sum()), device=r.device) - torch.repeat_interleave(n.cumsum(0) - n, n) + lo[b]
        x = r[k].long()
        place, some, whose = self.place[part][k].long(), (x[:, 5] >= 0)[:, None], mix[x[:, 5].clamp(min=0) % CODES]
        v = self.bound[place[:, 0]].float() + self.codes[self.code_at[x[:, 3]], whose] * some
        if self.trade is not None and len(x):
            changed, by = self.difference(part, x, b, ids[b])
            v = v.index_add(0, changed, bind(by, self.turn, self.ways[x[changed, 3]]))
        C, K = max(1, int(x[:, 1].max()) + 1) if len(x) else 1, v.shape[1]
        below = x[:, 3] > 0
        out = torch.zeros(len(ids) * C * ROLES * 2, K, device=v.device).index_add_(0, ((b * C + x[:, 1]) * ROLES + x[:, 2]) * 2 + below.long(), v)
        note = torch.zeros(len(ids), C, 3, dtype=torch.long, device=v.device)
        note[b, x[:, 1]] = torch.stack([x[:, 6], x[:, 7] if part else torch.ones_like(x[:, 7]), x[:, 8] if part < 2 else x[:, 8] * 0], 1)
        out = out.view(len(ids), C, ROLES, 2, K)
        if not whole:
            return out, note
        v = self.bound[place[:, 1]].float() + self.codes[self.code_at[self.in_whole[x[:, 2] * P + x[:, 3]]], whose] * some
        if self.trade is not None and len(x):
            v = v.index_add(0, changed, bind(by, self.turn, self.ways[self.in_whole[x[changed, 2] * P + x[changed, 3]]]))
        one = torch.zeros(len(ids) * C * 2, K, device=v.device).index_add_(0, (b * C + x[:, 1]) * 2 + (x[:, 2] > 0).long(), v)
        return out, note, one.view(len(ids), C, 2, K)
