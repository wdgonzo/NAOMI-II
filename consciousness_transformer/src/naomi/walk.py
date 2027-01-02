"""While it speaks it goes back into the trees of what it read, and takes an object from there or builds a new one on it: two skills of their own, learned.

An object is a thing with all that hangs on it, both as points of USVS (``Objects.at``), and where it stands in its tree. Nothing here knows of words: an object that no word lies near is walked to, taken and built on like any other.

``Walk``: for a place in what it is about to say it goes to the top of one of the sentences that it read, then down from thing to thing, one step at a time, until it stops. At every step it sees what hangs right there and nothing else. What is one thing and was told here and there, a ball, that it is small, that it is blue, it fetches one after the other and adds up, until it has all of it.
``Build``: what is to hang on a thing and was nowhere as a whole is put together: one thing after the other is attached, each in a relation, until it is content. Each of them is picked, never a blend."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .folding import ROLES

PARTS = 2


@dataclass
class Objects:
    """All objects of what was read, of several talks; a tree's top comes before what hangs on it"""
    at: torch.Tensor            # [N, PARTS, K] the thing itself, and what hangs on it
    of: torch.Tensor            # [N] which talk
    up: torch.Tensor            # [N] the object that it hangs on, -1 for the top of a clause
    rel: torch.Tensor           # [N] how it hangs there; 0: it is part of what that is ("blue" of a blue car)
    when: torch.Tensor          # [N] when it was said
    source: torch.Tensor        # [N] where from
    slip: torch.Tensor | None = None    # [N] practice alone: 1 a word in it was taken for the wrong word, 2 it can be asked for other ways to take it and there is no need

    def __len__(self):
        return len(self.of)

    def and_(self, other: "Objects") -> "Objects":
        slip = None if self.slip is None and other.slip is None else torch.cat([x.slip if x.slip is not None else torch.zeros_like(x.of) for x in (self, other)])
        return Objects(torch.cat([self.at, other.at.to(self.at.dtype)]), torch.cat([self.of, other.of]), torch.cat([self.up, torch.where(other.up >= 0, other.up + len(self), -1)]),
                       torch.cat([self.rel, other.rel]), torch.cat([self.when, other.when]), torch.cat([self.source, other.source]), slip)

    def only(self, k) -> "Objects":
        """``k`` [N] bool; who stays keeps all above it"""
        new = torch.where(k, k.long().cumsum(0) - 1, -1)
        up = self.up[k]
        return Objects(self.at[k], self.of[k], torch.where(up >= 0, new[up.clamp(min=0)], -1), self.rel[k], self.when[k], self.source[k], None if self.slip is None else self.slip[k])


def of_clauses(x, one, on, when, source) -> Objects:
    """``x`` [B, SLOTS, PARTS, K] one clause of each talk that is ``on`` [B], ``one`` [B, PARTS, K] the same as one thing: its top, and what is in each slot; ``when`` a number, ``source`` a number"""
    b = torch.nonzero(on)[:, 0]
    there = (x[b, 1:, 0] ** 2).sum(-1) > 1e-6
    n, slot = torch.nonzero(there, as_tuple=True)
    full = (lambda v, k: torch.full((k,), v, dtype=torch.long, device=x.device))
    many = len(b) + len(n)
    return Objects(torch.cat([one[b], x[b[n], slot + 1]]), torch.cat([b, b[n]]), torch.cat([full(-1, len(b)), n]), torch.cat([full(0, len(b)), slot + 1]), full(when, many), full(source, many))


def nothing(K, like) -> Objects:
    z = torch.zeros(0, dtype=torch.long, device=like.device)
    return Objects(torch.zeros(0, PARTS, K, device=like.device), z, z, z, z, z)


def alike(a, b, turned=1.0) -> torch.Tensor:
    """[..., K], [..., K] -> [..., 3] how near, whether the same, and how much they clash (naomi.clause.alike)"""
    a2, b2, dot, both = (a ** 2).sum(-1), (b ** 2).sum(-1), (a * b).sum(-1) * turned, (a.abs() * b.abs()).sum(-1)
    some = (a2 > 1e-6) & (b2 > 1e-6)
    return torch.stack([dot / (a2 * b2).clamp(min=1e-6).sqrt() * some, torch.exp(-8 * (a2 + b2 - 2 * dot).clamp(min=0)) * some, (both - dot) / 2 / (a2 * b2).clamp(min=1e-6).sqrt() * some], -1)


def total(x, group, n) -> torch.Tensor:
    """logsumexp of ``x`` [m] over each of ``n`` groups"""
    top = torch.full((n,), -1e4, device=x.device, dtype=x.dtype).scatter_reduce(0, group, x.detach(), "amax")
    return top + torch.zeros(n, device=x.device, dtype=x.dtype).index_add(0, group, (x - top[group]).exp()).clamp(min=1e-30).log()


class Walk(nn.Module):
    def __init__(self, dims: int, wide: int, slots: int, sources: int = 8):
        super().__init__()
        self.config = dict(dims=dims, wide=wide, slots=slots, sources=sources)
        self.slots = slots
        self.seen, self.hangs = nn.Linear(dims, 48, bias=False), nn.Linear(dims, 48, bias=False)
        self.rel, self.source = nn.Embedding(ROLES, 16), nn.Embedding(sources, 16)
        self.node = nn.Sequential(nn.Linear(2 * 48 + 32 + 2 + 6 * slots, 192), nn.GELU(), nn.LayerNorm(192), nn.Linear(192, 128))
        self.wants = nn.Linear(wide, 128)
        self.place = nn.Embedding(slots * PARTS, 128)
        self.worth = nn.Sequential(nn.Linear(3 * 128, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 2))         # to go there; to stay there
        self.took = nn.GRUCell(128, wide)                       # what it has of this thing by now
        self.more = nn.Sequential(nn.Linear(wide + 128, 128), nn.GELU(), nn.Linear(128, 1))                         # whether that is not all of it yet

    def look(self, o: Objects, asked, turned=None, turned_asked=None) -> tuple:
        """What each object looks like to it; once for all that is said from the same reading. ``asked`` [B, SLOTS, K] the things of the question; ``turned`` [N] and [B, SLOTS] what is turned over"""
        N, s = len(o), self.slots
        same = alike(o.at[:, None, 0].float(), asked[o.of].float(), 1.0 if turned is None else turned[:, None] * turned_asked[o.of]).flatten(1) if N else o.at.new_zeros(0, 3 * s)
        below, up = same[:, :].clone(), o.up
        deep = torch.zeros(N, dtype=torch.long, device=up.device)
        k = up
        while N and bool((k >= 0).any()):                       # what is known of the question anywhere below it is seen from above
            i = torch.nonzero(k >= 0)[:, 0]
            below = below.scatter_reduce(0, k[i][:, None].expand(-1, 3 * s), same[i], "amax")
            deep[i] += 1
            k = torch.where(k >= 0, up[k.clamp(min=0)], -1)
        last = torch.full((len(asked),), -1, dtype=torch.long, device=up.device).scatter_reduce(0, o.of, o.when, "amax")
        since = 1 / (1 + (last[o.of] - o.when).float())         # the newest counts for 1
        x = torch.cat([self.seen(o.at[:, 0].float()), self.hangs(o.at[:, 1].float()), self.rel(o.rel), self.source(o.source), since[:, None], (up < 0).float()[:, None], *(x.view(N, s, 3)[..., k].flatten(1) for k in (slice(0, 2), 2) for x in (same, below))], 1)
        return self.node(x), deep

    def pairs(self, o: Objects, of, B):
        """Every asker with every object of its talk -> (which asker, which object)"""
        order = o.of.argsort(stable=True)
        many = torch.bincount(o.of, minlength=B)
        first = many.cumsum(0) - many
        m = many[of]
        q = torch.repeat_interleave(torch.arange(len(of), device=of.device), m)
        k = torch.arange(len(q), device=of.device) - torch.repeat_interleave(m.cumsum(0) - m, m) + torch.repeat_interleave(first[of], m)
        return q, order[k]

    def forward(self, o: Objects, look, h, of, place) -> tuple:
        """``h`` [n, wide] from what it speaks, ``of`` [n] in which talk, ``place`` [n] for what: slot * PARTS + part -> (which asker [m], which object [m], log of how likely it ends there [m])"""
        nodes, deep = look
        B = int(max(o.of.max(), of.max())) + 1 if len(o) and len(of) else 1
        q, k = self.pairs(o, of, B)
        want = self.wants(h) + self.place(place)
        go, stay = self.worth(torch.cat([want[q], nodes[k], want[q] * nodes[k]], 1)).float().unbind(1)
        where = torch.full((len(of), len(o)), -1, dtype=torch.long, device=of.device)          # where the pair of an asker and an object is
        where[q, k] = torch.arange(len(q), device=of.device)
        up = torch.where(o.up[k] >= 0, where[q, o.up[k].clamp(min=0)], -1)
        top, below = up < 0, torch.nonzero(up >= 0)[:, 0]
        starts = total(go[top], q[top], len(of)) if top.any() else go.new_zeros(len(of))
        here = total(torch.cat([stay, go[below]]), torch.cat([torch.arange(len(q), device=of.device), up[below]]), len(q))       # at each: to stay, or to go on to one of what hangs there
        into = torch.where(top, go - starts[q], go - here[up.clamp(min=0)])
        way = into
        for d in range(1, int(deep.max()) + 1 if len(o) else 1):
            i = deep[k] == d
            way = torch.where(i, into + way[up.clamp(min=0)], way)
        return q, k, way + stay - here

    @torch.no_grad()
    def go(self, o: Objects, look, h, of, place) -> torch.Tensor:
        """By itself, a step at a time -> [n] the object where it stops, -1 where there is nothing to go to"""
        nodes, _deep = look
        now, done = torch.full_like(of, -1), torch.zeros_like(of, dtype=torch.bool)
        if not len(o):
            return now
        want = self.wants(h) + self.place(place)
        q, k = self.pairs(o, of, int(max(o.of.max(), of.max())) + 1)
        go, stay = self.worth(torch.cat([want[q], nodes[k], want[q] * nodes[k]], 1)).float().unbind(1)
        while True:
            open_ = ~done[q] & (o.up[k] == now[q])
            best = torch.full((len(of),), -torch.inf, device=h.device).scatter_reduce(0, q[open_], go[open_], "amax")
            mine = now[q] == k
            stays = torch.full((len(of),), -torch.inf, device=h.device).index_put((q[mine],), stay[mine])
            on = ~done & (best > stays)
            if not on.any():
                return now
            i = torch.nonzero(open_ & on[q] & (go == best[q]))[:, 0]
            done = ~on
            now = now.index_put((q[i],), k[i])


    def gather(self, o: Objects, look, h, of, place) -> torch.Tensor:
        """By itself -> [n, K] the thing, added up from all that it fetched for it"""
        had = torch.zeros_like(h)
        out, going = torch.zeros(len(h), o.at.shape[-1], device=h.device), torch.ones_like(of, dtype=torch.bool)
        been = torch.zeros(len(h), len(o) + 1, dtype=torch.bool, device=h.device)
        rows = torch.arange(len(h), device=h.device)
        while going.any():
            end = self.go(o, look, h + had, of, place)
            going = going & (end >= 0) & ~been[rows, end]       # nothing counts twice; so it comes to an end
            k = end.clamp(min=0)
            if not len(o):
                break
            been[rows, k] |= going
            out = out + going[:, None] * o.at[k, 0].float()
            going = going & (self.more(torch.cat([h + had, look[0][k]], 1))[:, 0] > 0)
            had = torch.where(going[:, None], self.took(look[0][k], had), had)
        return out

    def gathering(self, o: Objects, look, h, of, place, sets) -> torch.Tensor:
        """[n] how far it is from fetching just that. ``sets``: for each asker [(the objects that will do)], one after the other"""
        had, out = torch.zeros_like(h), h.new_zeros(len(h), dtype=torch.float)
        for d in range(max(map(len, sets))):
            i = torch.tensor([j for j, x in enumerate(sets) if len(x) > d], device=h.device)
            q, k, lp = self(o, look, (h + had)[i], of[i], place[i])
            good = torch.zeros(len(i), len(o), dtype=torch.bool, device=h.device)
            for a, j in enumerate(i.tolist()):
                good[a, sets[j][d]] = True
            m = good[q, k]
            out = out.index_add(0, i, -total(lp[m], q[m], len(i)))
            best = torch.full((len(i), len(o)), -torch.inf, device=h.device).index_put((q[m], k[m]), lp.detach()[m]).argmax(1)
            last = torch.tensor([len(sets[j]) == d + 1 for j in i.tolist()], device=h.device)
            out = out.index_add(0, i, F.binary_cross_entropy_with_logits(self.more(torch.cat([(h + had)[i], look[0][best]], 1))[:, 0].float(), (~last).float(), reduction="none"))
            had = had.index_copy(0, i, self.took(look[0][best], had[i]).to(had.dtype))
        return out


@torch.no_grad()
def sums(to, of, o: Objects, basic: int, near: float = 1e-2, wide: int = 16) -> list:
    """How each thing ``to`` [n, K] of the talk ``of`` [n] adds up from things that were read: [[the objects that will do] for each part of it], None where it does not. By what they mean; ``wide``: so many ways are followed at once"""
    out = []
    for x, t in zip(to[:, basic:].float(), of.tolist()):
        mine = torch.nonzero((o.of == t) & ((o.at[:, 0, basic:].float() ** 2).sum(1) > near))[:, 0]
        c, which = torch.unique((o.at[mine, 0, basic:].float() * 512).round(), dim=0, return_inverse=True)
        c, left, ways, far, got = c / 512, x[None], [[]], float((x ** 2).sum()), None
        while len(c) and got is None:
            d = ((left[:, None] - c[None]) ** 2).sum(-1)
            for a, w in enumerate(ways):
                d[a, w] = torch.inf
            v, i = d.flatten().topk(min(wide, d.numel()), largest=False)
            if not float(v[0]) < far:                           # one more brings it no nearer
                break
            far, a, b = float(v[0]), i // len(c), i % len(c)
            ways, left = [[*ways[j], k] for j, k in zip(a.tolist(), b.tolist())], left[a] - c[b]
            if far < near:
                got = sorted(ways[0], key=lambda k: -float(c[k] @ x))
        out.append(None if got is None else [mine[which == k] for k in got])
    return out


class Build(nn.Module):
    def __init__(self, wide: int, things: int, small: int):
        """``things``: how many remembered things there are to attach; ``small``: how many small words"""
        super().__init__()
        self.config = dict(wide=wide, things=things, small=small)
        self.place = nn.Embedding(ROLES, 64)
        self.start = nn.Sequential(nn.Linear(wide + 64, 256), nn.GELU())
        self.then = nn.GRUCell(64, 256)                         # what was attached, and how
        self.which, self.how = nn.Linear(256, things + small + 1), nn.Linear(256 + 32, ROLES - 1)          # the last: it is complete
        self.told, self.by = nn.Embedding(things + small, 32), nn.Embedding(ROLES - 1, 32)

    def begin(self, h, slot):
        return self.start(torch.cat([h, self.place(slot)], 1))

    def scores(self, z, which=None):
        return self.which(z) if which is None else self.how(torch.cat([z, self.told(which)], 1))

    def after(self, z, which, how):
        return self.then(torch.cat([self.told(which), self.by(how)], 1), z)

    @torch.no_grad()
    def steps(self, to, things, turn, near: float = 0.02) -> list:
        """How ``to`` [n, K] is put together from ``things`` [n, T, K]: [(which [n], how [n])] one after the other, -1 after the last; what cannot be put together has -2 from the first on. The one that explains most comes first"""
        left, out, size = to.clone(), [], (things ** 2).sum(-1)
        n, rows = len(to), torch.arange(len(to), device=to.device)
        going = (left ** 2).sum(1) > near
        while going.any():
            loose = torch.einsum("nk,rjk->nrj", left, turn[1:])                 # what is left, with each of the turns undone
            gain = 2 * torch.einsum("nrj,ntj->ntr", loose, things) - size[..., None]
            gain = gain.masked_fill(size[..., None] < 1e-4, -torch.inf).flatten(1)
            best, i = gain.max(1)
            which, how = i // (ROLES - 1), i % (ROLES - 1)
            on = going & (best > near)                          # each has to bring it nearer
            left = torch.where(on[:, None], left - torch.einsum("nk,nkj->nj", things[rows, which], turn[how + 1]), left)
            out.append((torch.where(on, which, -1), torch.where(on, how, -1)))
            going = on & ((left ** 2).sum(1) > near)
        bad = (left ** 2).sum(1) > near
        return [(torch.where(bad, -2, w), torch.where(bad, -2, k)) for w, k in out]

    def loss(self, h, slot, steps, things) -> torch.Tensor:
        """[n] ``steps``: what ``steps`` says; of things that are the same any will do"""
        z, out = self.begin(h, slot), 0.0
        ends = [(torch.full_like(slot, -1), torch.full_like(slot, -1))]
        going = torch.ones_like(slot, dtype=torch.bool) & (steps[0][0] != -2 if steps else True)
        for which, how in [*steps, *ends]:
            p = self.scores(z).float().log_softmax(1)
            on = going & (which >= 0)
            w = which.clamp(min=0)
            mine = things.gather(1, w[:, None, None].expand(-1, 1, things.shape[-1]))
            same = ((things - mine) ** 2).sum(-1) < 1e-4
            pick = p[:, :-1].masked_fill(~same, -1e4).logsumexp(1)
            k = how.clamp(min=0)
            out = out - torch.where(on, pick + self.scores(z, w).float().log_softmax(1).gather(1, k[:, None])[:, 0], torch.where(going, p[:, -1], 0.0))
            z = torch.where(on[:, None], self.after(z, w, k), z)
            going = on
        return out

    @torch.no_grad()
    def make(self, h, slot, things, turn, most: int = 32) -> torch.Tensor:
        """[n, K] put together by itself. ``most``: only so that a net that has learned nothing comes to an end"""
        z, out, going = self.begin(h, slot), torch.zeros(len(h), things.shape[-1], device=h.device), torch.ones_like(slot, dtype=torch.bool)
        empty = (things ** 2).sum(-1) < 1e-4
        for _ in range(most):
            p = self.scores(z).float()
            p = torch.cat([p[:, :-1].masked_fill(empty, -torch.inf), p[:, -1:]], 1)
            w = p.argmax(1)
            going = going & (w < p.shape[1] - 1)
            if not going.any():
                break
            w = w.clamp(max=p.shape[1] - 2)
            k = self.scores(z, w).argmax(1)
            thing = things.gather(1, w[:, None, None].expand(-1, 1, things.shape[-1]))[:, 0].float()
            out = out + going[:, None] * torch.einsum("nk,nkj->nj", thing, turn[k + 1].float())
            z = torch.where(going[:, None], self.after(z, w, k), z)
        return out
