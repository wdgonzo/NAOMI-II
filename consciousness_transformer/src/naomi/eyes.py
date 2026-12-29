"""Eyes that land on a statement, all together (the owner's idea; dev/design/MODEL_DEFINITION_V2.md).

A look yields a whole statement and not a place: one eye on what the statement says, and one on each part that hangs there, be it who does it, what it is done to, where, or whatever else it has. A fuller sentence gets more eyes.
**They move together, along links**: only to a statement that shares a word or somebody with the question or with a statement they have found already, or that was said just before or after one of these.
**Round after round** they go to one more statement, or it is enough. Enough at once means that nothing was said about it.

What lies under an eye is held against what lies under the eye with the same part to play in the question and in what was found, and against all the rest of these. Which of two statements that are alike was said later is seen as well: the newer one goes for now, and that is learned.

A part to play is a relation, and is data; nothing here says what one means."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mind import RELATIONS
from .rethink import FITS, WAYS, Ground, Rethinker, below
from .thinker import ASKED


@dataclass
class Scene:
    """What does not change while the eyes move."""
    top: torch.Tensor           # [B, G] the statement each node belongs to, by its top; -1 for nothing and for pieces
    eye: torch.Tensor           # [B, G] the part of the statement that a node belongs to: the relation in which that part hangs at the top; 0 for the top itself
    asked: torch.Tensor         # [B, G] belongs to the question
    fits: torch.Tensor          # [B, G, G, FITS]
    link: torch.Tensor          # [B, G, G] from the first a link leads to the second
    age: torch.Tensor           # [B, G, 3] when it was said, and whether the same is spoken of later, and before
    e: torch.Tensor             # [B, G, W]


class Eyes(nn.Module):
    def __init__(self, dims: int, width: int = 160, pair: int = 64, deep: int = 2):
        super().__init__()
        self.config = dict(dims=dims, width=width, pair=pair, deep=deep)
        W, P, R = width, pair, len(RELATIONS) + 1
        two = (lambda a, b: nn.Sequential(nn.Linear(a, 2 * W), nn.GELU(), nn.Linear(2 * W, b)))
        self.count = nn.Parameter(torch.randn(WAYS, dims) * 0.5)
        self.take_in, self.rel, self.eye, self.somebody = nn.Linear(dims, W, bias=False), nn.Embedding(R, W), nn.Embedding(R, W), nn.Parameter(torch.randn(W) * 0.05)
        self.part, self.pair = nn.Embedding(R, 8), nn.Sequential(nn.Linear(FITS + 5 + 32, P), nn.GELU(), nn.Linear(P, P))
        self.node = two(W + 2 * P + 3 + 3, W)
        self.other = two(W + 2 * P + 3, W)                      # a node of the question, or of what was found: what in the statement answers to it
        self.whole = two(4 * W + 4, W)
        self.calm, self.among, self.calm2, self.mix = (nn.ModuleList(x) for x in zip(*[(nn.LayerNorm(W), nn.MultiheadAttention(W, 4, batch_first=True), nn.LayerNorm(W), two(W, W)) for _ in range(deep)]))
        self.asks, self.enough, self.out = two(2 * W, W), nn.Parameter(torch.randn(W) * 0.05), nn.Linear(W, 1)

    def scene(self, g: Ground, kinds: int) -> Scene:
        G = g.up.shape[1]
        here = (g.layer >= 0) & ~g.piece
        all_ = torch.arange(G, device=g.up.device)
        low = below(g)
        head = here & (g.up < 0)
        top = torch.where(here, (low & head[:, :, None]).float().argmax(1), -1)
        part = here & (g.up >= 0) & head.gather(1, g.up.clamp(min=0))                               # what hangs at a top
        over = (low & part[:, :, None]).float().argmax(1)
        eye = torch.where(here & (top != all_), g.rel.gather(1, over), 0)
        fits = Rethinker.compare(self, g, low, kinds)                                               # each two held against each other in the ways the mind does it
        same = (fits[..., 0] > 0) | (fits[..., 1] > 0.999)
        after = (g.turn[:, None] > g.turn[:, :, None]) & same & here[:, None] & here[:, :, None]
        when = torch.where(head, g.turn, 10 ** 6)
        later = torch.where(when[:, None] > when[:, :, None], when[:, None], 10 ** 6).amin(2)      # when the next was said
        follows = head[:, :, None] & head[:, None] & (when[:, None] == later[:, :, None])
        link = (same | follows | follows.transpose(1, 2)) & here[:, None] & here[:, :, None]
        home = head & (g.layer == ASKED)
        last = torch.where(here, g.turn, -1).amax(1, keepdim=True).clamp(min=1)
        age = torch.stack([g.turn / last, after.any(2).float(), after.transpose(1, 2).any(2).float()], -1) * here[..., None]
        e = self.take_in(g.heard.float()) + (self.somebody + self.take_in(g.point.float())) * (g.who >= 0)[..., None] + self.rel(g.rel) + self.eye(eye)
        return Scene(top, eye, here & home.gather(1, top.clamp(min=0)), fits, link, age, e * here[..., None])

    @staticmethod
    def can(s: Scene, found) -> torch.Tensor:
        """[B, G] at the tops: where the eyes can go from the question and from what is ``found`` [B, G] (at the tops)"""
        G = s.top.shape[1]
        here = s.top >= 0
        lit = s.asked | here & found.gather(1, s.top.clamp(min=0))
        led = (s.link & lit[:, :, None]).any(1) & here
        out = torch.zeros(len(found), G + 1, device=found.device).scatter_reduce(1, torch.where(here, s.top, G), led.float(), "amax")[:, :G] > 0
        return out & ~found & ~s.asked

    def forward(self, s: Scene, found) -> torch.Tensor:
        """[B, G + 1] log shares: to which statement next (at its top), last that it is enough"""
        B, G = s.top.shape
        here, low = s.top >= 0, -1e4
        old = here & found.gather(1, s.top.clamp(min=0))
        told = here & ~s.asked & ~old
        lit = s.asked | old
        part, P = self.part(s.eye), self.pair[-1].out_features
        t, x = torch.nonzero(told, as_tuple=True)               # every node of what was not found yet, against every node that is
        way = torch.stack([s.asked[t].float(), old[t].float(), (s.eye[t, x][:, None] == s.eye[t]).float(), s.link[t, x].float(), s.link.transpose(1, 2)[t, x].float()], -1)
        rel = self.part(s.eye[t])
        p = self.pair(torch.cat([s.fits[t, x], way, part[t, x][:, None].expand(-1, G, -1), rel, part[t, x][:, None] * rel, part[t, x][:, None] - rel], -1))
        most = (lambda m: p.masked_fill(~m[..., None], low).amax(1) * m.any(1, keepdim=True))
        size = torch.stack([(s.eye[t, x] == 0).float(), old[t].any(1).float(), torch.ones_like(t).float()], -1)
        n = self.node(torch.cat([s.e[t, x], most(s.asked[t]), most(old[t]), s.age[t, x], size], -1))
        W = n.shape[-1]
        heads, back = torch.unique(t * G + s.top[t, x], return_inverse=True)                        # one for each statement
        S = len(heads)
        pool = (lambda v, k, m: torch.cat([torch.full((m, v.shape[-1]), low, device=v.device, dtype=v.dtype).scatter_reduce(0, k[:, None].expand_as(v), v, "amax"), torch.zeros(m, v.shape[-1], device=v.device, dtype=v.dtype).index_add(0, k, v) / 4], -1))
        # the other way round: what of the question does this statement answer to, and what does it leave open
        left = torch.full((S, G, P), low, device=p.device, dtype=p.dtype).scatter_reduce(0, back[:, None, None].expand_as(p), p, "amax")
        a, y = torch.nonzero(lit[heads // G], as_tuple=True)
        q = heads[a] // G
        m = self.other(torch.cat([s.e[q, y], left[a, y], torch.zeros_like(left[a, y]), s.asked[q, y][:, None].float(), old[q, y][:, None].float(), (s.eye[q, y] == 0)[:, None].float()], -1))
        when = s.age[heads // G, heads % G]
        v = self.whole(torch.cat([pool(n, back, S), pool(m, a, S), when, old[heads // G].any(1, keepdim=True).float()], -1))
        # and the statements against each other: which is the newer of two that are alike
        full = torch.zeros(B, G + 1, W, device=v.device, dtype=v.dtype).index_put((heads // G, heads % G), v)
        there = torch.zeros(B, G + 1, dtype=torch.bool, device=v.device).index_put((heads // G, heads % G), torch.ones_like(heads, dtype=torch.bool))
        k, z = torch.nonzero(lit, as_tuple=True)
        full[:, G] = self.enough + self.asks(pool(s.e[k, z], k, B))
        there[:, G] = True
        order = there.long().argsort(dim=1, descending=True, stable=True)[:, :int(there.sum(1).max())]   # without the empty places
        h, on = full.gather(1, order[..., None].expand(-1, -1, W)), there.gather(1, order)
        for calm, among, calm2, mix in zip(self.calm, self.among, self.calm2, self.mix):
            c = calm(h)
            h = h + among(c, c, c, key_padding_mask=~on, need_weights=False)[0]
            h = h + mix(calm2(h))
        out = torch.full((B, G + 1), low, device=h.device, dtype=h.dtype).scatter(1, order, self.out(h)[..., 0])
        can = torch.cat([self.can(s, found), torch.ones(B, 1, dtype=torch.bool, device=h.device)], 1)
        return out.masked_fill(~can, low).log_softmax(-1)

    @torch.no_grad()
    def go(self, s: Scene, limit: int = 16):
        """By themselves until it is enough -> (found [B, G] at the tops, the order in which they went there: a list of [B], -1 for who had enough)"""
        B, G = s.top.shape
        found, done, story = torch.zeros(B, G, dtype=torch.bool, device=s.top.device), torch.zeros(B, dtype=torch.bool, device=s.top.device), []
        for _ in range(limit):
            to = self(s, found).argmax(-1)
            done = done | (to == G)
            if done.all():
                break
            story.append(torch.where(done, -1, to))
            found = found | F.one_hot(to.clamp(max=G - 1), G).bool() & ~done[:, None]
        return found, story
