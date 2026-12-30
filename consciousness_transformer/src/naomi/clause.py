"""One small net that resolves one clause at a time, and says a clause.

A clause is slots: what it says, and one for each relation in which something hangs directly on that. In every slot is one thing with all that hangs on it, folded (naomi.folding): the thing itself, and what hangs there. So a clause has always the same size, however much is in it, and what is inside a clause has been folded into its slot before it is its turn.
Talks of any length are read clause by clause by the same weights, with places to keep things in that do not get more: what the net has read is only there as far as it kept it. Nothing looks at all words at once.

At every clause it lines up the slots with those of the question and with what it keeps, and says for every place whether to keep what is there or to take what is in one of the slots. In the end it says for every slot of the reply where that comes from: the question, what it kept, a thing of its own making, or nothing. What it said is read like any other clause, before it says the next.

Beside that it judges: with every clause it reads it holds that against the question, and sets a tag (TAGS): that it is so, that it is not so, that it cannot be known, or that this was not what was asked. A tag is one of these and never something between, and what it says is said with the tag in view.

    s = net.start(question)                 # the clause of the question that all others are in
    s = net.read(s, clause, source)         # again and again
    reply = net.say(s)"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .folding import BESIDE, turns

SLOTS = BESIDE                  # what the clause says, and the relations. What stands beside a thing is in what hangs on that thing
PARTS = 2                       # the thing itself, and what hangs there
TAGS = SO, NOT_SO, UNKNOWN, OTHER = range(4)            # nothing has been read that settles it: UNKNOWN


@dataclass
class State:
    asked: torch.Tensor         # [B, SLOTS, PARTS, K] the question
    kept: torch.Tensor          # [B, places, PARTS, K]
    mind: torch.Tensor          # [B, wide]
    one: torch.Tensor           # [B, PARTS, K] the question as one thing
    asks: torch.Tensor          # [B, ...] how the question looks to it
    judged: torch.Tensor        # [B, TAGS] how much speaks for each tag so far

    @property
    def tag(self) -> torch.Tensor:
        """[B]"""
        return self.judged.argmax(1)


@dataclass
class Reply:
    clause: torch.Tensor        # [B, SLOTS, PARTS, K]
    there: torch.Tensor         # [B, SLOTS] whether there is anything in it
    more: torch.Tensor          # [B] whether another sentence follows
    whence: torch.Tensor        # [B, SLOTS, PARTS, sources] log of how much of it is from where
    sources: torch.Tensor       # [B, PARTS, sources, K] what those are; the last two: nothing, and its own (which is not in here)


def alike(a, b) -> torch.Tensor:
    """[B, A, PARTS, K], [B, C, PARTS, K] -> [B, A * C * PARTS * 2] how near each of the one is to each of the other, and whether they are the same"""
    a, b = a.transpose(1, 2).float(), b.transpose(1, 2).float()
    dot, a2, b2 = a @ b.transpose(2, 3), (a ** 2).sum(-1), (b ** 2).sum(-1)
    some = (a2[..., None] > 1e-6) & (b2[..., None, :] > 1e-6)
    far = (a2[..., None] + b2[..., None, :] - 2 * dot).clamp(min=0)
    near = dot / (a2[..., None] * b2[..., None, :]).clamp(min=1e-6).sqrt()
    return torch.cat([(near * some).flatten(1), (torch.exp(-8 * far) * some).flatten(1)], 1)


class ClauseNet(nn.Module):
    def __init__(self, dims: int, wide: int = 384, narrow: int = 32, places: int = 16, sources: int = 8):
        super().__init__()
        self.config = dict(dims=dims, wide=wide, narrow=narrow, places=places, sources=sources)
        self.places, self.wide = places, wide
        self.seen = nn.ModuleList(nn.Linear(dims, narrow, bias=False) for _ in range(PARTS))        # what of a meaning matters to where things go
        self.source = nn.Embedding(sources, 32)
        S, R = SLOTS, places
        size = (2 * S + R) * PARTS * (narrow + 1)
        self.take_in = nn.Sequential(nn.Linear(size + 2 * PARTS * (S * S + S * R) + 32, wide), nn.GELU(), nn.LayerNorm(wide), nn.Linear(wide, wide), nn.GELU())
        self.go_on = nn.GRUCell(wide, wide)
        self.keep = nn.Linear(2 * wide, R * PARTS * (S + 2))    # as it was, one of the slots, or the clause as a whole
        self.think = nn.Sequential(nn.Linear(wide + (S + R) * PARTS * (narrow + 1) + 2 * PARTS * S * R, wide), nn.GELU(), nn.LayerNorm(wide), nn.Linear(wide, wide), nn.GELU())
        self.choose = nn.Linear(wide, S * PARTS * (R + S + 3))  # a place, a slot of the question, the question as a whole, nothing, its own
        self.there, self.more = nn.Linear(wide, S), nn.Linear(wide, 1)
        self.own = nn.Linear(wide, S * PARTS * 64)
        self.point = nn.Linear(64, dims)
        self.link = nn.Linear(wide, S * (R + S + SLOTS + 1))    # its own thing may bear another: which, and how that hangs there
        self.judge = nn.Sequential(nn.Linear(2 * PARTS * (S * S + S * R) + 2 * wide + len(TAGS), 256), nn.GELU(), nn.LayerNorm(256), nn.Linear(256, 2 * len(TAGS)))
        self.told = nn.Embedding(len(TAGS), wide)               # what a tag does to what is said
        self.register_buffer("turn", turns(dims), persistent=False)
        with torch.no_grad():                                   # at first everything is kept as it is, and what is read goes nowhere
            self.keep.weight *= 0.1
            b = self.keep.bias.view(R, PARTS, S + 2)
            b.zero_()
            b[..., 0] = 2.0
            self.told.weight.zero_()

    def whole(self, x) -> torch.Tensor:
        """[B, SLOTS, PARTS, K] -> [B, PARTS, K] a clause folded into one thing: what it says, with all the rest hanging on it"""
        return torch.stack([x[:, 0, 0], x[:, 0, 1] + torch.einsum("brk,rkj->bj", x[:, 1:].sum(2), self.turn[1:SLOTS])], 1)

    def view(self, x) -> torch.Tensor:
        there = ((x ** 2).sum(-1) > 1e-6).float()
        return torch.cat([torch.stack([f(x[:, :, k]) for k, f in enumerate(self.seen)], 2).flatten(1), there.flatten(1)], 1)

    def start(self, question, one=None) -> State:
        """``one``: the question as one thing (``whole``), if that is known already"""
        B, K = len(question), question.shape[-1]
        return State(question, question.new_zeros(B, self.places, PARTS, K), question.new_zeros(B, self.wide), self.whole(question) if one is None else one, self.view(question), F.one_hot(torch.full((B,), UNKNOWN, device=question.device), len(TAGS)).float())

    def read(self, s: State, clause, source, on=None, one=None, judge=True) -> State:
        """``clause`` [B, SLOTS, PARTS, K]; ``source`` [B] where it comes from; ``on`` [B] who reads at all; ``one`` [B, PARTS, K] the clause as one thing, if that is known already; ``judge``: whether it bears on the tag (what it said itself does not)"""
        one = self.whole(clause) if one is None else one
        same = torch.cat([alike(clause, s.asked), alike(clause, s.kept)], 1)
        x = self.take_in(torch.cat([self.view(clause), s.asks, self.view(s.kept), same, self.source(source)], 1))
        mind, judged = self.go_on(x, s.mind), s.judged
        if judge:
            new, much = self.judge(torch.cat([same, x, mind, judged.softmax(-1)], 1)).chunk(2, 1)
            judged = judged + much.sigmoid() * (new - judged)
            judged = judged if on is None else torch.where(on[:, None], judged, s.judged)
        how = self.keep(torch.cat([mind, x], 1)).view(len(x), self.places, PARTS, SLOTS + 2).softmax(-1)
        new = torch.cat([clause, one[:, None]], 1)
        kept = how[..., :1] * s.kept + torch.einsum("brps,bspk->brpk", how[..., 1:], new)
        if on is not None:
            mind, kept = torch.where(on[:, None], mind, s.mind), torch.where(on[:, None, None, None], kept, s.kept)
        return replace(s, mind=mind, kept=kept, judged=judged)

    def say(self, s: State, those=None, tag=None) -> Reply:
        """``tag`` [B]: to be said with this one, not with its own. ``those`` [B, SLOTS]: only in these slots is what it makes itself asked for; none: in all"""
        B, R = len(s.mind), self.places
        h = self.think(torch.cat([s.mind, self.view(s.kept), s.asks, alike(s.asked, s.kept)], 1)) + self.told(s.tag if tag is None else tag)
        things = torch.cat([s.kept, s.asked, s.one[:, None]], 1)
        sources = torch.cat([things, torch.zeros_like(things[:, :1])], 1)
        whence = self.choose(h).view(B, SLOTS, PARTS, R + SLOTS + 3).log_softmax(-1)
        own = self.point(self.own(h).view(B, SLOTS, PARTS, 64))
        link = self.link(h).view(B, SLOTS, -1)
        which, how, any_ = link[..., :R + SLOTS].softmax(-1), link[..., R + SLOTS:-1].softmax(-1), link[..., -1:].sigmoid()
        b, t = torch.nonzero(torch.ones_like(how[..., 0], dtype=torch.bool) if those is None else those, as_tuple=True)
        bears = torch.einsum("bst,btk->bsk", which, things[:, :-1].sum(2))[b, t]
        hung = (how[b, t][..., None] * torch.einsum("nk,rkj->nrj", bears, self.turn[1:SLOTS + 1])).sum(1)
        own = torch.stack([own[:, :, 0], own[:, :, 1].index_put((b, t), any_[b, t] * hung, accumulate=True)], 2)
        p = whence.exp()
        return Reply(torch.einsum("bspt,btpk->bspk", p[..., :-1], sources) + p[..., -1:] * own, self.there(h), self.more(h)[:, 0], whence, sources.transpose(1, 2))
