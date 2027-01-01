"""Which link to follow (naomi.facts), or none any more: a skill of its own, learned.

It stands at the meanings of the question. All links that go out from there, and from wherever it has got to, are looked at each by itself, by what it is (its kind, from where, to where) and by how that goes with what was asked. One is taken, or it stops. What it took is read like any other statement (``told``)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .clause import PARTS, SLOTS


class Links:
    """naomi.facts.Facts where the net is: the links of ``m`` are kind/to[at[m]:at[m + 1]]"""

    def __init__(self, facts, dev):
        self.at, self.kind, self.to = (torch.from_numpy(x).to(dev) for x in (facts.at, facts.kind, facts.to))

    def some(self, stand, n: int):
        """``stand`` [N, P] meanings, -1 for none -> [N, n] x (from, kind, to) links drawn from there, and whether there is one"""
        many = torch.where(stand >= 0, self.at[stand.clamp(min=0) + 1] - self.at[stand.clamp(min=0)], 0)
        p = many.float().clamp(max=32) + 1e-6                   # a meaning with thousands of links is not all that is looked at
        k = torch.multinomial(p, n, replacement=True)
        m, many = stand.gather(1, k).clamp(min=0), many.gather(1, k)
        i = self.at[m] + (torch.rand(m.shape, device=m.device) * many).long()
        i = i.clamp(max=len(self.to) - 1)
        return m, self.kind[i], self.to[i], many > 0

    def every(self, stand):
        """``stand`` [N, P] -> (which of the N, from, kind, to) of all that go out from there"""
        n, p = torch.nonzero(stand >= 0, as_tuple=True)
        m = stand[n, p]
        many = self.at[m + 1] - self.at[m]
        i = torch.arange(int(many.sum()), device=m.device) - torch.repeat_interleave(many.cumsum(0) - many, many) + torch.repeat_interleave(self.at[m], many)
        return torch.repeat_interleave(n, many), torch.repeat_interleave(m, many), self.kind[i], self.to[i]


class Follow(nn.Module):
    def __init__(self, dims: int, basic: int, kinds: int, wide: int = 384):
        super().__init__()
        self.config = dict(dims=dims, basic=basic, kinds=kinds, wide=wide)
        self.basic, self.kinds = basic, kinds
        self.mind, self.seen, self.kind = nn.Linear(wide, 128), nn.Linear(dims - basic, 32, bias=False), nn.Embedding(2 * kinds + 1, 32)
        near = 2 * (SLOTS + 1)                                  # to each slot of the question, and to whatever else is asked about
        self.worth = nn.Sequential(nn.Linear(128 + 32 + 64 + 2 * near + 1, 256), nn.GELU(), nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))
        self.stop = nn.Sequential(nn.Linear(128 + 32 + near + 1, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 1))

    @torch.no_grad()
    def goes_with(self, m, b, asked, stand, points, at_once: int = 4096):
        """[n] meanings (-1: none), each asked for by the talk ``b`` [n]; ``asked`` [N, SLOTS, Q] the question's slots, ``stand`` [N, P] the meanings of the question -> how near it is to each, and whether the same"""
        out = []
        for k in torch.arange(len(m), device=m.device).split(at_once):
            x, t = points[m[k].clamp(min=0)].float() * (m[k] >= 0)[:, None], b[k]
            other = (stand[t] >= 0) & (stand[t] != m[k][:, None])                # what else is asked about
            y = torch.cat([asked[t], points[stand[t].clamp(min=0)].float() * other[..., None]], 1)
            dot, x2, y2 = torch.einsum("nq,nsq->ns", x, y), (x ** 2).sum(1, keepdim=True), (y ** 2).sum(2)
            some = (x2 > 1e-6) & (y2 > 1e-6)
            near, same = dot / (x2 * y2).clamp(min=1e-6).sqrt() * some, torch.exp(-8 * (x2 + y2 - 2 * dot).clamp(min=0)) * some
            out.append(torch.cat([near[:, :SLOTS], same[:, :SLOTS], near[:, SLOTS:].amax(1, keepdim=True), same[:, SLOTS:].amax(1, keepdim=True)], 1))
        return torch.cat(out) if out else points.new_zeros((0, 2 * SLOTS + 2), dtype=torch.float)

    def of_link(self, mind, asked, stand, b, last, frm, kind, to, points):
        """[n] how much speaks for each link. ``b`` [n] whose it is: which of ``mind`` [N, wide], ``asked`` [N, SLOTS, Q], ``stand`` [N, P]; ``last`` [n] where that one got to last (-1: nowhere yet); ``points`` [V, Q]"""
        return self.worth(torch.cat([self.mind(mind)[b], self.kind(kind + self.kinds), self.seen(points[frm].float()), self.seen(points[to].float()),
                                     self.goes_with(frm, b, asked, stand, points), self.goes_with(to, b, asked, stand, points), (frm == last).float()[:, None]], 1))[:, 0]

    def of_stop(self, mind, asked, stand, b, last, points):
        return self.stop(torch.cat([self.mind(mind)[b], self.seen(points[last.clamp(min=0)].float() * (last >= 0)[:, None]), self.goes_with(last, b, asked, stand, points), (last >= 0).float()[:, None]], 1))[:, 0]

    def loss(self, mind, asked, stand, way, links: Links, points, n: int = 64, astray=None):
        """``way`` [N, J, 3] the way to go (from, kind, to), -1 after its end; ``astray`` [N, A, 3] where it has been before, and it led nowhere: from there it is to turn back -> (loss, how often the right one was the first)"""
        N, J = way.shape[:2]
        long_ = (way[:, :, 0] >= 0).sum(1)
        b, j = torch.nonzero(torch.arange(J + 1, device=way.device)[None] <= long_[:, None], as_tuple=True)
        ends = j == long_[b]
        got = torch.where(torch.arange(J, device=way.device)[None] < j[:, None], way[b, :, 2], -1)          # where it has got to by then
        if astray is not None:
            A = (astray[:, :, 0] >= 0).sum(1)
            end = torch.where(A > 0, astray[:, :, 2].gather(1, (A - 1).clamp(min=0)[:, None])[:, 0], -1)
            got = torch.cat([got, astray[b, :, 2]], 1)
        now = torch.cat([stand[b], got], 1)
        last = torch.where(j > 0, way[b, (j - 1).clamp(min=0), 2], -1 if astray is None else end[b])
        frm, kind, to, some = links.some(now, n)
        goal = way[b, j.clamp(max=J - 1)].clamp(min=0)
        left = torch.where(torch.arange(J, device=way.device)[None] < j[:, None], way[b, :, 0], -1)         # and where it set out from
        if astray is not None:
            left = torch.cat([left, astray[b, :, 0]], 1)
        been = (to[..., None] == torch.cat([got, left], 1)[:, None]).any(-1)       # what is asked about is no such place in itself: to get there is often the point
        some = some & ~been & ~((frm == goal[:, :1]) & (kind == goal[:, 1:2]) & (to == goal[:, 2:]) & ~ends[:, None])
        frm, to = torch.cat([goal[:, :1], frm], 1), torch.cat([goal[:, 2:], to], 1)
        kind, some = torch.cat([torch.where(ends[:, None], 0, way[b, j.clamp(max=J - 1), 1:2]), kind], 1), torch.cat([~ends[:, None], some], 1)
        r, c = torch.nonzero(some, as_tuple=True)
        z = torch.full(some.shape, -1e4, device=mind.device).index_put((r, c), self.of_link(mind, asked, stand, b[r], last[r], frm[r, c], kind[r, c], to[r, c], points).float())
        z = torch.cat([z, self.of_stop(mind, asked, stand, b, last, points)[:, None]], 1)
        right = torch.where(ends, z.shape[1] - 1, 0)
        return F.cross_entropy(z, right), (z.argmax(1) == right).float().mean()

    @torch.no_grad()
    def go(self, mind, asked, stand, links: Links, points, most: int = 24, at_once: int = 20000):
        """By itself -> [N, steps, 3] the links that it took, -1 after it stopped. ``most``: only so that it comes to an end"""
        N, out = len(mind), []
        last, going, now = torch.full((N,), -1, dtype=torch.long, device=mind.device), torch.ones(N, dtype=torch.bool, device=mind.device), stand
        got = stand[:, :0]
        for _ in range(most):
            b, frm, kind, to = links.every(torch.where(going[:, None], now, -1))
            k = ~(to[:, None] == got[b]).any(1)
            b, frm, kind, to = b[k], frm[k], kind[k], to[k]
            best, step = self.of_stop(mind, asked, stand, torch.arange(N, device=mind.device), last, points).float(), torch.full((N, 3), -1, dtype=torch.long, device=mind.device)
            for i in torch.arange(len(b), device=mind.device).split(at_once):
                z = self.of_link(mind, asked, stand, b[i], last[b[i]], frm[i], kind[i], to[i], points).float()
                top = torch.full((N,), -torch.inf, device=mind.device).scatter_reduce(0, b[i], z, "amax")
                w = torch.nonzero((z == top[b[i]]) & (z > best[b[i]]) & going[b[i]])[:, 0]
                best[b[i][w]], step[b[i][w]] = z[w], torch.stack([frm[i][w], kind[i][w], to[i][w]], 1)
            going = going & (step[:, 0] >= 0)
            if not going.any():
                break
            step[~going] = -1
            out.append(step)
            last, now, got = torch.where(going, step[:, 2], last), torch.cat([now, step[:, 2:]], 1), torch.cat([got, step[:, :1], step[:, 2:]], 1)
        return torch.stack(out, 1) if out else torch.full((N, 0, 3), -1, dtype=torch.long, device=mind.device)


def told(way, says, points, turn, basic: int) -> torch.Tensor:
    """[N, J, SLOTS, PARTS, K] each link as a statement. ``says``: kind -> (the point of what is said, slot of the one end, slot of the other, a meaning that the one end hangs on or -1, how it hangs there). A way back says the same as the way there"""
    N, J, K = *way.shape[:2], turn.shape[-1]
    out = torch.zeros(N, J, SLOTS, PARTS, K, device=way.device)
    n, j = torch.nonzero(way[:, :, 0] >= 0, as_tuple=True)
    frm, kind, to = way[n, j].unbind(1)
    back = kind < 0
    frm, to = torch.where(back, to, frm), torch.where(back, frm, to)
    full = (lambda m: F.pad(points[m].float(), (basic, 0)))
    for k in kind.abs().unique().tolist():
        i = torch.nonzero(kind.abs() == k)[:, 0]
        what, one, other, by, how = says[k]
        out[n[i], j[i], 0, 0], out[n[i], j[i], other, 0] = what, full(to[i])
        if by < 0:
            out[n[i], j[i], one, 0] = full(frm[i])
        else:
            out[n[i], j[i], one, 0], out[n[i], j[i], one, 1] = full(torch.full_like(i, by)), full(frm[i]) @ turn[how]
    return out
