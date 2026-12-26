"""The mind that walks: it stands somewhere in what was said, sees what is around it, and at every step goes on, stays, or stops.

Given is storage only: the words of the conversation as points of USVS, how they hang together, in which order things were said, and who is the same as whom. No dimension is named in this
file, and nothing here says what one means.

**What it sees at a place** is a node with its children and what it hangs on, never a whole sentence. The same small network looks at every place, at every step.

**Where it can go**: along what hangs on what, up or down; to where the same somebody is spoken of, or the same meaning, earlier or later; to what is stored of its own ("yes"); or it stays.
There is nothing else to go along.

**A step** has two halves. It goes on, and then looks round among the places where it has come to: whether one of them is said later than another about the same can only be seen by comparing them. Where it stands is
a share for every place, all together 1. When a place that looked possible turns out not to fit, its share goes to the others; nothing has to be undone.

**No private state.** What it goes by at every step: what is asked, where it stands, where it stood just before and where it has been. All of that are places in the conversation, so every
step can be read. It has a few places to stand at once (``hands``): one can keep to the question while another goes through what was told.

**What it says** is the meaning or the somebody at which its first hand stands when it stops. When to stop is learned; how many steps it takes is not limited here. This is the part that finds an answer. A whole
reply, a tree of points of its own, is not in it yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .mind import RELATIONS
from .thinker import ASKED, NAMED, STORED, Batch, Space

STAY, UP, DOWN, SAME_EARLIER, SAME_LATER, LIKE_EARLIER, LIKE_LATER, TO_MIND = range(8)
WAYS = 8


@dataclass
class Ground:
    """What was heard, looked at once."""
    ways: torch.Tensor          # [B, WAYS, N, N] how far one can go from the first to the second
    fits: torch.Tensor          # [B, F, N, N] how much alike two nodes are: the same somebody, the same meaning, and by every kind of dimension
    view: torch.Tensor          # [B, N, W] every node with its children and what it hangs on
    here: torch.Tensor          # [B, N]
    up: torch.Tensor            # [B, N] what each hangs on, and
    hangs: torch.Tensor         # [B, N, 1] whether it hangs on anything
    start: torch.Tensor         # [B, N] the top of what is asked
    says: torch.Tensor          # [B, N, N] whether two nodes say the same


@dataclass
class Walk:
    at: List[torch.Tensor] = field(default_factory=list)            # after every step, [B, hands, N], the log of its share in every place
    stop: List[torch.Tensor] = field(default_factory=list)          # after every step, [B], log-odds that this is where it stops


class Walker(nn.Module):
    def __init__(self, rows: list, wide: int, kinds: int, width: int = 128, hands: int = 2, drop: float = 0.0):
        """``rows``: which row stands for each dimension (a kind with few dimensions has one for each, the last ``wide`` rows only tell how much there is of a kind); ``kinds`` of dimensions."""
        super().__init__()
        self.config = dict(rows=rows, wide=wide, kinds=kinds, width=width, hands=hands, drop=drop)
        W, H = width, hands
        self.half: Optional[torch.dtype] = None                     # the networks reckon in numbers of half the size, on a GPU that can; shares are always whole
        self.register_buffer("stands", torch.tensor(rows), persistent=False)
        self.point = nn.Parameter(torch.randn(max(rows) + 1, W) * 0.05)
        self.rel, self.source, self.somebody, self.hand = nn.Embedding(len(RELATIONS) + 1, W), nn.Embedding(5, W), nn.Parameter(torch.randn(W) * 0.05), nn.Parameter(torch.randn(H, W) * 0.05)
        self.strict = nn.Parameter(torch.tensor(3.0))               # how alike "the same meaning" has to be
        self.child, self.around = nn.Linear(W, W), nn.Sequential(nn.Linear(3 * W, 2 * W), nn.GELU(), nn.Linear(2 * W, W))
        self.see = nn.LayerNorm(W)
        fit = (2 + kinds) * H * 3                                   # with where each hand stands: the node itself, what it hangs on, its children
        seen = fit + 2 * WAYS + 2
        self.look = nn.Sequential(nn.Linear(W + seen, 2 * W), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * W, W), nn.GELU())
        self.whole = nn.Linear(H * W, W)                            # all hands know where all stand
        self.along = nn.Linear(2 * W, WAYS)
        self.fit = nn.Sequential(nn.Linear(2 * W, W), nn.GELU(), nn.Linear(W, 1))
        self.weigh = nn.Sequential(nn.Linear(2 * W + 2 * WAYS, W), nn.GELU(), nn.Linear(W, 1))
        self.done = nn.Sequential(nn.Linear(W, W), nn.GELU(), nn.Linear(W, 1))
        nn.init.constant_(self.done[-1].bias, -2.0)

    # ---- once
    @staticmethod
    def links(b: Batch, s: Space, strict):
        """(ways, fits) of ``Ground``: how everything that was heard stands to everything else."""
        B, N = b.row.shape
        here, some = b.turn >= 0, b.who >= 0
        both = here[:, :, None] & here[:, None]
        up = b.up[:, :, None] == torch.arange(N, device=b.up.device)
        same = (b.who[:, :, None] == b.who[:, None]) & some[:, :, None]
        i, j = b.mix[:, :, None], b.mix[:, None]
        thing = ~some & (b.mix > 0) & here                          # somebody goes by who it is, all else by what it means
        things = thing[:, :, None] & thing[:, None]
        like = torch.exp(strict.exp() * (s.close[i, j].float().clamp(max=1) - 1)) * things
        before, after = (b.turn[:, :, None] > b.turn[:, None]) & both, (b.turn[:, :, None] < b.turn[:, None]) & both
        said = b.source != STORED
        known = said[:, :, None] & said[:, None]
        mind = here[:, :, None] & (b.source == STORED)[:, None] & here[:, None]
        stay = torch.eye(N, device=up.device).expand(B, N, N) * here[:, None]
        ways = torch.stack([stay, up.float(), up.transpose(1, 2).float(), (same & before).float(), (same & after).float(), like * (before & known), like * (after & known), mind.float()], 1)
        fits = torch.cat([same[:, None].float(), like[:, None], (s.alike[i, j].float() * things[..., None]).permute(0, 3, 1, 2)], 1)
        return ways, fits

    def ground(self, b: Batch, s: Space) -> Ground:
        up = b.up
        ways, fits = self.links(b, s, self.strict)
        here, some = b.turn >= 0, b.who >= 0
        used = torch.zeros(len(s.size), dtype=torch.bool, device=up.device)
        used[b.mix.flatten()] = True
        e = torch.nonzero(used[s.row])[:, 0]
        points = torch.zeros(len(s.size), self.point.shape[1], device=up.device).index_add(0, s.row[e], self.point[self.stands[s.at[e]]] * s.value[e, None])
        node = points[b.mix] * (b.mix > 0)[..., None] + self.rel(b.rel) + self.source(b.source) + self.somebody * some[..., None]
        hung = ways[:, UP]
        view = node + self.around(torch.cat([node, hung @ node, hung.transpose(1, 2) @ torch.tanh(self.child(node))], -1))
        root = (b.source == ASKED) & (b.up < 0) & here
        says = torch.where(some[:, :, None] | some[:, None], (b.who[:, :, None] == b.who[:, None]) & some[:, :, None], (b.row[:, :, None] == b.row[:, None]) & (b.row[:, :, None] > 0))
        return Ground(ways, fits, self.see(view) * here[..., None], here, b.up.clamp(min=0), (b.up >= 0)[..., None].float(), root.float() / root.sum(-1, keepdim=True).clamp(min=1), says.float())

    def _short(self, x):
        return torch.autocast(x.device.type, dtype=self.half or torch.bfloat16, enabled=self.half is not None)

    # ---- a step
    def _state(self, g: Ground, p, last, been):
        """What it can tell of every place [B, H, N, W], and all of where it stands together [B, H, W]."""
        B, H, N = p.shape
        fit = torch.einsum("bhx,bfxy->byhf", p, g.fits).reshape(B, N, -1)
        to = g.up[..., None].expand_as(fit)
        fit = torch.cat([fit, fit.gather(1, to) * g.hangs, torch.zeros_like(fit).scatter_add(1, to, fit * g.hangs)], -1)[:, None].expand(-1, H, -1, -1)
        came, leads = torch.einsum("bhx,blxy->bhyl", last, g.ways), torch.einsum("bhx,blxy->bhyl", p, g.ways)
        seen = torch.cat([g.view[:, None].expand(-1, H, -1, -1), fit, torch.log1p(came), torch.log1p(leads), been[..., None], last[..., None]], -1)
        with self._short(p):
            x = self.look(seen)
        x = x.float()
        all_ = self.whole(torch.einsum("bhn,bhnw->bhw", p, x).reshape(B, 1, -1)) + self.hand
        return x, all_

    def step(self, g: Ground, p, state):
        """From what it can tell where it stands -> (its share in every place after the step, its log)"""
        x, all_ = state
        z = torch.cat([x, all_[:, :, None].expand_as(x)], -1)
        with self._short(p):
            along, fit = self.along(z), self.fit(z)[..., 0]
        out = p[..., None] * F.softplus(along.float())                                              # from each place along each kind of way
        flow = torch.einsum("bhxl,blxy->bhy", out, g.ways)
        gone = (flow.clamp(min=1e-20).log() + fit.float()).masked_fill(~g.here[:, None], -1e4)
        q = gone.softmax(-1)
        rivals, others = torch.einsum("bhx,blxy->bhyl", q, g.ways), torch.einsum("bhx,blyx->bhyl", q, g.ways)          # those that lead here, and those that this one leads to
        round_ = torch.cat([z, torch.log1p(rivals), torch.log1p(others)], -1)
        with self._short(p):
            w = self.weigh(round_)[..., 0]
        logs = (gone.log_softmax(-1) + w.float()).masked_fill(~g.here[:, None], -1e4).log_softmax(-1)
        return logs.exp(), logs

    def stopping(self, state) -> torch.Tensor:
        """[B] log-odds that it stops here."""
        return self.done(state[1][:, 0])[:, 0]

    def begin(self, g: Ground):
        p = g.start[:, None].expand(-1, len(self.hand), -1)
        return p, torch.zeros_like(p), torch.zeros_like(p)

    def walk(self, g: Ground, steps: int) -> Walk:
        """``steps`` steps, whether or not it would have stopped before."""
        def on(p, last, been):
            state = self._state(g, p, last, been)
            return (*self.step(g, p, state), self.stopping(state))
        p, last, been = self.begin(g)
        w = Walk([p.clamp(min=1e-9).log()], [])
        for _ in range(steps):              # only where it stood is kept; the rest of a step is worked out again when it is learned from, or 25 steps would fill a whole GPU
            new, logs, stop = checkpoint(on, p, last, been, use_reentrant=False) if torch.is_grad_enabled() else on(p, last, been)
            been, p, last = torch.maximum(been, p), new, p
            w.at.append(logs), w.stop.append(stop)
        w.stop.append(self.stopping(self._state(g, p, last, been)))
        return w

    # ---- learning and answering
    @staticmethod
    def rightly(b: Batch) -> torch.Tensor:
        """[B, N] the nodes that say what is right."""
        return torch.where((b.say_kind[:, :1] == NAMED), b.who == b.say_who[:, :1], (b.row == b.say_row[:, :1]) & (b.who < 0)) & (b.turn >= 0)

    def learn(self, b: Batch, s: Space, steps: int, way: Optional[torch.Tensor] = None, shown: float = 0.0):
        """``way`` [B, hands, T]: where it should stand after every step, -1 where nobody says; it counts for ``shown``. -> (loss, (of the answer, of the way))
        Without it, only what it would have said wherever it might have stopped tells it anything."""
        g = self.ground(b, s)
        w = self.walk(g, steps)
        at, stop = torch.stack(w.at, 1).float(), torch.stack(w.stop, 1).float()                     # [B, T, H, N], [B, T]
        right = self.rightly(b)
        said = -torch.logsumexp(at[:, :, 0].masked_fill(~right[:, None], -1e4), -1)
        stops = F.logsigmoid(stop) + F.pad(F.logsigmoid(-stop).cumsum(1)[:, :-1], (1, 0))
        loss = answer = -torch.logsumexp(stops - said, 1).mean()                                    # how likely it is to stop somewhere and be right there. Not to have stopped is no answer
        told = torch.zeros((), device=at.device)
        if way is not None and shown > 0:
            way = way[:, :, :steps + 1]
            real = way >= 0
            each = -at[:, :way.shape[2]].permute(0, 2, 1, 3).gather(-1, way.clamp(min=0)[..., None])[..., 0]
            end = real[:, 0].sum(-1) - 1
            t = torch.arange(stop.shape[1], device=at.device)
            now, until = (t == end[:, None]).float(), t <= end[:, None]
            told = (each * real).sum() / real.sum().clamp(min=1) + (F.binary_cross_entropy_with_logits(stop, now, reduction="none") * until).sum() / until.sum()
            loss = answer + shown * told
        return loss, (answer.detach(), told.detach())

    @torch.no_grad()
    def answers(self, b: Batch, s: Space, budget: int = 200):
        """As it is used: each goes on until it stops by itself. -> (right [B], steps taken [B], -1 if it never stopped, [the likeliest place of each hand after every step], the node it says [B])"""
        g = self.ground(b, s)
        p, last, been = self.begin(g)
        B = len(b.row)
        took, says, left, way = torch.full((B,), -1, device=p.device), torch.full((B,), -1, device=p.device), torch.ones(B, device=p.device), [p.argmax(-1)]
        for t in range(budget + 1):
            state = self._state(g, p, last, been)
            left = left * torch.sigmoid(-self.stopping(state))
            stops = (left < 0.5) & (took < 0)                       # it has more likely stopped by now than not
            best = (p[:, :1] @ g.says)[:, 0].argmax(-1)             # several places can say the same
            took, says = torch.where(stops, t, took), torch.where(stops, best, says)
            if (took >= 0).all() or t == budget:
                break
            (new, _l), been = self.step(g, p, state), torch.maximum(been, p)
            p, last = new, p
            way.append(p.argmax(-1))
        right = self.rightly(b).gather(1, says.clamp(min=0)[:, None])[:, 0] & (took >= 0)
        return right, took, way, says
