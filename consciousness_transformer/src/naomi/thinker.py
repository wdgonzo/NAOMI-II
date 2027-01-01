"""The mind that writes: it loops over a conversation, writes thoughts into its temporary space, and says a tree of its own.

Given is storage only: the words of the conversation as points of USVS, how they hang together, what was told, asked, thought and said, and who is the same
as whom. No dimension is named in this file, and nothing here says what one means.

**What it can write.** A node, whether thought or said, is a free point: any blend of points that it has in view, with weights of its own, and beside that a part that is
in none of them. "The red ball" can be one node. A name has no meaning of its own: that a node is this somebody is a link to them, never a guess. Each
node says what it hangs on and as what, so what is written is a tree like any that was read, and the next step reads it like the rest.

**The loop.** What was said is read once and kept. In every step it looks at all of that again and at its own thoughts, from where it now stands, writes one or a few more, and says
how much each earlier one still counts (to correct one is to let go of it and write another). Nothing else is carried on: what is not written down is forgotten. After every step it tells two things: how likely its reply
would be right now, and how likely if it thought on. It is ready when the second is no more than the first. No price is put on time, and how many steps it takes is not limited here; whoever runs it says when time is up, and then there is no answer rather than a forced one.

**It speaks from what it wrote.** The reply is built from its thoughts alone and cannot look at the conversation, so that a thought is not decoration and where a reply came
from can be followed.

**Points without their size.** There are 32,000 dimensions. A free point is kept as what it is made of (weights over the points in view, and ``free``
numbers that ``Thinker.out`` turns into dimensions), and all that is asked of it, how far it lies from another point above all, follows from that exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mind import RELATIONS

LINKS = ("head", "dependent", "sibling", "same_statement", "same_somebody", "earlier", "later", "just_before", "just_after", "close", "within", "around", "made_of", "part_of")
END, NAMED, MEANT = 0, 1, 2                     # what the next node of a reply is: none, somebody, a point
TOLD, ASKED, STORED, THOUGHT, SAID = range(5)   # where a node comes from
SECOND = 6                      # another way to take a sentence that was said, asked for (5 is naomi.clause.DOUBTED)


AHEAD = 3                       # so many steps on is what "thinking on" was about while it learned


@dataclass
class Space:
    """The points that a batch speaks of, by row; row 0 is none. On the GPU once, for all batches."""
    at: torch.Tensor                            # [entries] dimension
    row: torch.Tensor                           # [entries] whose
    value: torch.Tensor
    gram: torch.Tensor                          # [P, R] how much each two have in common; the first P rows are those of single words, the rest are only ever said
    size: torch.Tensor                          # [R] each with itself
    close: torch.Tensor                         # [P, P] the same as an angle, rare dimensions counting more
    within: torch.Tensor                        # [P, P] how much of the column's lies within the row's
    meant: torch.Tensor                         # [R] a meaning; not what is only known of a name
    alike: Optional[torch.Tensor] = None        # [P, P, kinds of dimensions] as an angle, for every kind of dimension by itself
    place: Optional[torch.Tensor] = None        # [P, D] every point number by number (naomi.direct), and
    near: Optional[torch.Tensor] = None         # [P, D] the same for comparing

    @classmethod
    def of(cls, points: Sequence[Dict[int, float]], usual: np.ndarray, meant: np.ndarray, device="cpu", single: Optional[int] = None, kind: Optional[np.ndarray] = None) -> "Space":
        """``usual`` [dimensions]: how much a dimension says, for closeness. ``kind`` [dimensions]: of which kind each is, to compare by."""
        P = single or len(points)
        row = np.repeat(np.arange(len(points)), [len(p) for p in points])
        at = np.array([a for p in points for a in p], dtype=np.int64)
        value = np.array([v for p in points for v in p.values()], dtype=np.float32)
        dims, small = np.unique(at, return_inverse=True)
        m = torch.zeros(len(points), max(1, len(dims)))
        m[torch.from_numpy(row), torch.from_numpy(small.reshape(-1))] = torch.from_numpy(value)
        w = m[:P].clone()
        w[:, :len(dims)] *= torch.from_numpy(usual[dims].astype(np.float32))
        pos, n = w.clamp(min=0), w / (w.norm(dim=1, keepdim=True) + 1e-9)
        within = (m[:P] > 0).float() @ pos.T / (pos.sum(1) + 1e-9)
        alike = None
        if kind is not None:
            k = torch.from_numpy(kind[dims])
            each = [w[:, :len(dims)][:, k == g] for g in range(int(kind.max()) + 1)]
            alike = torch.stack([(q := x / (x.norm(dim=1, keepdim=True) + 1e-9)) @ q.T for x in each], -1).half().to(device)
        return cls(*(x.to(device) for x in (torch.from_numpy(at), torch.from_numpy(row), torch.from_numpy(value), m[:P] @ m.T, (m * m).sum(1), n @ n.T, within, torch.from_numpy(meant))), alike)


class See(nn.Module):
    """Every node looks at the nodes it may see, by what they mean and along every kind of link at once."""

    def __init__(self, width: int, heads: int, drop: float, along: int = 16, kinds: int = 0):
        super().__init__()
        self.n = n = len(LINKS) + kinds
        self.h, self.along = heads, along
        self.qkv, self.link, self.out = nn.Linear(width, 3 * width), nn.Linear(n, heads, bias=False), nn.Linear(width, width)
        self.give, self.get = nn.Linear(width, n * along), nn.Linear(n * (along + 1), width)
        self.n1, self.n2, self.drop = nn.LayerNorm(width), nn.LayerNorm(width), nn.Dropout(drop)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, links, may, faded=None, past=None):
        """``x`` [B, Q, W] looks at what is ``past`` and at itself, T in all. ``links`` [B, kinds, Q, T], ``may`` [B, Q, T]: whom each may see, ``faded`` [B, T]: how much
        each still counts. -> (x, what others will need of it when they look at it later)"""
        B, Q, W = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, Q, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        g = self.give(y).view(B, Q, self.n, self.along).transpose(1, 2)
        new = k, v, g
        if past is not None:
            k, v, g = (torch.cat([a, b], 2) for a, b in zip(past, new))
        bias = self.link(links.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        if faded is not None:
            bias = bias + (faded + 1e-4).log()[:, None, None].to(bias.dtype)
        bias = bias.masked_fill(~may[:, None], torch.finfo(bias.dtype).min / 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        n = links.sum(-1, keepdim=True)
        m = torch.cat([links.to(g.dtype) @ g, n], -1) / (links.abs().sum(-1, keepdim=True) + 1)       # opposites are linked by less than nothing: a sum could be -1
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, Q, W)) + self.get(m.transpose(1, 2).reshape(B, Q, -1)))
        return x + self.drop(self.ff(self.n2(x))), new


@dataclass
class Batch:
    """Conversations as numbers. [B, N] for what is in view, [B, L] for the reply while learning."""
    row: torch.Tensor           # its point, 0 for none
    who: torch.Tensor           # the same number for the same somebody, -1 for what is nobody in particular
    rel: torch.Tensor
    up: torch.Tensor            # what it hangs on, -1 for nothing
    turn: torch.Tensor          # which sentence, in the order they were said; -1 where there is no node
    source: torch.Tensor
    mix: torch.Tensor           # the point between all that the word may mean: it is looked at by this, and said by its likeliest meaning
    say_kind: Optional[torch.Tensor] = None     # END after the last one, -1 beyond
    say_row: Optional[torch.Tensor] = None
    say_who: Optional[torch.Tensor] = None
    say_rel: Optional[torch.Tensor] = None
    say_up: Optional[torch.Tensor] = None       # an earlier node of the reply
    say_tag: Optional[torch.Tensor] = None


@dataclass
class Made:
    """Nodes that it made: what each is made of."""
    of: torch.Tensor            # [B, K, N] weights over the points in view
    free: torch.Tensor          # [B, K, W] and what is in none of them
    who: torch.Tensor           # [B, K, N] whom it is, as far as it is somebody
    up: torch.Tensor            # [B, K, N + K] what it hangs on
    seen: torch.Tensor          # [B, K, W] itself as others see it, with what it is to what it hangs on
    counts: torch.Tensor        # [B, K] how much it still counts
    kept: Optional[list] = None                 # of those already taken in: what others need of them, for every layer, and their states [B, K', W]
    states: Optional[torch.Tensor] = None
    reach: Optional[torch.Tensor] = None        # [B, K, kinds of links, N] where one gets from what each thought is made of, along every kind of link
    me: Optional[torch.Tensor] = None           # [B, hands, W] where it stands, having looked at everything; None until it has


@dataclass
class Begun:
    """What was heard, read once."""
    seen: torch.Tensor          # [R, W] every point of the batch
    seen_out: torch.Tensor
    kept: list                  # what others need of every node when they look at it, for every layer
    keys: torch.Tensor          # [B, N, 3 W]
    here: torch.Tensor          # [B, N]
    same: torch.Tensor          # [B, N, N] the same somebody
    links: Optional[torch.Tensor] = None        # [B, kinds of links, N, N] how all that was heard stands to each other, and
    alike: Optional[torch.Tensor] = None        # [B, kinds, N, N] how much alike it is


class Thinker(nn.Module):
    def __init__(self, n_axes: int, tags: int, width: int = 128, heads: int = 8, layers: int = 3, drop: float = 0.1, hands: int = 1, rows: Optional[list] = None, kinds: int = 0, wide: int = 0, read: str = "all"):
        """``hands``: how many nodes it writes in one step, side by side. ``rows``: without a row of its own for every dimension: which row stands for each dimension;
        the last ``wide`` of them only tell how much there is of a kind of dimension. Points are then compared in USVS itself, by each of the ``kinds`` of dimensions. ``read``: what a word sees while what was said
        is read: "all", its "own" statement, or what it hangs on, "down" from the top."""
        super().__init__()
        self.half: Optional[torch.dtype] = None             # numbers of half the size, on a GPU
        self.config = dict(tags=tags, width=width, heads=heads, layers=layers, drop=drop, hands=hands, rows=rows, kinds=kinds, wide=wide, read=read)
        W, R, self.kinds, self.wide = width, len(RELATIONS) + 1, kinds, wide
        if rows is not None:
            self.register_buffer("stands", torch.tensor(rows), persistent=False)
            n_axes = max(rows) + 1
        self.point, self.out = nn.Parameter(torch.randn(n_axes, W) * 0.05), nn.Parameter(torch.zeros(n_axes, W))
        self.rel, self.source, self.somebody = nn.Embedding(R, W), nn.Embedding(5, W), nn.Parameter(torch.randn(W) * 0.05)
        self.me, self.mouth = nn.Parameter(torch.randn(hands, W) * 0.05), nn.Parameter(torch.randn(W) * 0.05)
        self.see, self.norm = nn.ModuleList(See(W, heads, drop, kinds=kinds) for _ in range(layers)), nn.LayerNorm(W)
        self.key = nn.Linear(W, 3 * W)          # to be blended in, to be the one meant, to be hung on
        self.think, self.speak = nn.Linear(W, 3 * W), nn.Linear(W, 3 * W)
        self.much_t, self.much_s = nn.Linear(W, 2), nn.Linear(W, 1)             # how much of a blend (and how far it is somebody)
        self.free_t, self.free_s = nn.Linear(W, W), nn.Linear(W, W)
        self.keep_q, self.keep_k, self.ready = nn.Linear(W, W), nn.Linear(W, W), nn.Linear(W, 2)
        self.rel_t = nn.Linear(W, R)
        self.kind, self.say_rel, self.say_tag = nn.Linear(W, 3), nn.Linear(W, R), nn.Linear(W, tags)
        self.sharp = nn.Parameter(torch.tensor(0.0))
        if kinds:                               # to go on from a thought: from which one, and along which links
            self.start, self.along = nn.Linear(W, 2 * W), nn.Linear(W, 3 * (len(LINKS) + kinds))
        nn.init.constant_(self.keep_q.bias, 0.0), nn.init.zeros_(self.keep_q.weight)

    # ---- points
    def rows(self, s: Space, used: torch.Tensor):
        """Of every row that is ``used``: itself seen, and what it has in common with what ``free`` numbers can say."""
        met = torch.zeros(len(s.size), dtype=torch.bool, device=used.device)
        met[used] = True
        i = torch.nonzero(met[s.row])[:, 0]
        row, at, value = s.row[i], s.at[i], s.value[i, None]
        at = self.stands[at] if self.kinds else at
        add = (lambda of: torch.zeros(len(s.size), of.shape[1], device=of.device).index_add(0, row, of[at].float() * value))
        return add(self.point), add(self.says())

    def says(self) -> torch.Tensor:
        """What ``free`` numbers say on the dimensions: nothing on those that have no row of their own."""
        return F.pad(self.out[:-self.wide], (0, 0, 0, self.wide)) if self.wide else self.out

    def far(self, of, free, b: Batch, s: Space, seen_out, among):
        """(squared distance of each made point to every row of ``among`` [..., C], its own square)"""
        cross = of @ s.gram[b.row[:, :, None], among[None, None]] + free @ seen_out[among].T                  # [B, K, C]
        in_view = of @ s.gram[b.row[:, :, None], b.row[:, None]] + free @ seen_out[b.row].transpose(1, 2)       # [B, K, N] with every point in view
        own = (of * in_view).sum(-1) + ((of @ seen_out[b.row]) * free).sum(-1) + ((free @ (self.says().T @ self.says())) * free).sum(-1)
        return own[..., None] - 2 * cross + s.size[among], own

    # ---- reading everything
    def _links(self, b: Batch, s: Space):
        """How everything that was heard stands to everything else."""
        N = b.row.shape[1]
        here = b.turn >= 0
        up = b.up[:, :, None] == torch.arange(N, device=b.up.device)
        both = here[:, :, None] & here[:, None]
        t, u = b.turn[:, :, None], b.turn[:, None]
        some = (b.mix[:, :, None] > 0) & (b.mix[:, None] > 0)
        i, j = b.mix[:, :, None], b.mix[:, None]
        within = s.within[i, j] * some
        same = (b.who[:, :, None] == b.who[:, None]) & (b.who[:, :, None] >= 0)
        sib = (b.up[:, :, None] == b.up[:, None]) & (b.up[:, :, None] >= 0)
        none = torch.zeros_like(within)
        return torch.stack([x.float() for x in (up, up.transpose(1, 2), sib, (t == u) & both, same, (t > u) & both, (t < u) & both, (t == u + 1) & both, (t == u - 1) & both,
                                                s.close[i, j] * some, within, within.transpose(1, 2), none, none)]
                           + ([(s.alike[i, j].float() * some[..., None])[..., g] for g in range(self.kinds)] if self.kinds else []), 1)

    def _look(self, x, links, may, faded=None, past=None):
        kept = []
        with torch.autocast(x.device.type, dtype=self.half or torch.float16, enabled=self.half is not None):
            for i, see in enumerate(self.see):
                x, new = see(x, links, may, faded, None if past is None else past[i])
                kept.append(new)
        return self.norm(x.float()), kept

    def _choose(self, q, key, may, more=0.0):
        s = q @ key.transpose(1, 2) / q.shape[-1] ** 0.5 + more
        return F.log_softmax(s.float().masked_fill(~may, -1e9), -1)

    # ---- the loop
    def begin(self, b: Batch, s: Space) -> Begun:
        """Reads what was said, once."""
        used = torch.cat([x.flatten() for x in (b.row, b.mix, b.say_row) if x is not None])
        seen, seen_out = self.rows(s, used)
        first = seen[b.mix] * (b.mix > 0)[..., None] + self.rel(b.rel) + self.source(b.source) + self.somebody * (b.who >= 0)[..., None]
        here = b.turn >= 0
        links, may = self._links(b, s), here[:, None].expand(-1, b.row.shape[1], -1)
        if self.config["read"] == "own":
            may = may & (b.turn[:, :, None] == b.turn[:, None])
        elif self.config["read"] == "down":
            may = may & self._above(b)
        z, kept = self._look(first, links * may[:, None], may)
        return Begun(seen, seen_out, kept, self.key(z), here, self._same(b), *((links, links[:, len(LINKS):]) if self.kinds else ()))

    @staticmethod
    def _above(b: Batch) -> torch.Tensor:
        """[B, N, N] whether a node is, or is below, another."""
        N = b.row.shape[1]
        out = torch.eye(N, dtype=torch.bool, device=b.up.device).expand(len(b.up), N, N)
        up = b.up
        while (up >= 0).any():
            out = out | ((up[..., None] == torch.arange(N, device=up.device)) & (up >= 0)[..., None])
            up = torch.where(up >= 0, b.up.gather(1, up.clamp(min=0)), up)
        return out

    def look(self, b: Batch, begun: Begun, m: Optional[Made]) -> Made:
        """Takes in its last thought and looks at everything again, at what was heard and at all that it wrote."""
        if m is None:
            m = self._nothing(b, begun)
        if m.me is not None:
            return m
        B, N, K, dev = len(b.row), b.row.shape[1], m.of.shape[1], b.row.device
        A = 0 if m.states is None else m.states.shape[1]            # so many it has taken in
        H = len(self.me)
        Q = K - A + H
        links, name = torch.zeros(B, len(LINKS) + self.kinds, Q, N + K + H, device=dev), {n: i for i, n in enumerate(LINKS)}
        may = torch.cat([begun.here, torch.ones(B, K + H, dtype=torch.bool, device=dev)], 1)[:, None].repeat(1, Q, 1)
        if K > A:
            q, c = slice(0, K - A), slice(0, N)
            links[:, name["made_of"], q, c] = m.of[:, A:]
            links[:, name["same_somebody"], q, c] = (m.who[:, A:] @ begun.same).clamp(max=1)
            links[:, name["head"], q, c] = m.up[:, A:, :N]
            links[:, name["head"], q, N:N + K] = m.up[:, A:, N:]
            links[:, name["earlier"], q, N:N + A] = 1.0
            if self.kinds:                                          # what it wrote is held against everything, as it is
                of = m.of / m.of.sum(-1, keepdim=True).clamp(min=1)
                near = of[:, None, A:] @ begun.alike
                links[:, len(LINKS):, q, c], links[:, len(LINKS):, q, N:N + K] = near, near @ of[:, None].transpose(2, 3)
            may[:, q, -H:] = False                                 # where it stands is seen by none of its thoughts
        faded = torch.cat([torch.ones(B, N, device=dev), m.counts, torch.ones(B, H, device=dev)], 1)
        past = begun.kept if not A else [tuple(torch.cat([x, y], 2) for x, y in zip(p, q)) for p, q in zip(begun.kept, m.kept)]
        z, new = self._look(torch.cat([m.seen[:, A:], self.me.expand(B, -1, -1)], 1), links, may, faded, past)
        kept = [tuple(x[:, :, :-H] for x in n) for n in new]
        if A:
            kept = [tuple(torch.cat([x, y], 2) for x, y in zip(p, q)) for p, q in zip(m.kept, kept)]
        return replace(m, kept=kept, states=z[:, :-H] if not A else torch.cat([m.states, z[:, :-H]], 1), me=z[:, -H:])

    def _nothing(self, b: Batch, begun: Begun) -> Made:
        B, N = b.row.shape
        none = (lambda *shape: torch.zeros(*shape, device=b.row.device))
        W = begun.seen.shape[1]
        return Made(none(B, 0, N), none(B, 0, W), none(B, 0, N), none(B, 0, N), none(B, 0, W), none(B, 0))

    def step(self, b: Batch, begun: Begun, m: Optional[Made]) -> Made:
        """One more thought. -> all its thoughts"""
        m = self.look(b, begun, m)
        B, N, K, H, me = len(b.row), b.row.shape[1], m.of.shape[1], len(self.me), m.me
        blend, which, hang = torch.cat([begun.keys, self.key(m.states)], 1).chunk(3, -1)
        q_blend, q_which, q_hang = self.think(me).chunk(3, -1)
        all_, some = torch.ones(B, K, dtype=torch.bool, device=me.device), b.who >= 0
        much = self.much_t(me)
        on = [0.0] * 3
        if self.kinds and K:                    # "what is like this", "what hangs on that": found from what a thought is made of, not from what a node looks like
            first = self._choose(self.start(me).chunk(2, -1)[0], self.start(m.states).chunk(2, -1)[1], all_[:, None]).exp()
            there = torch.einsum("bhk,bkln->bhln", first, m.reach)
            on = [F.pad(torch.einsum("bhl,bhln->bhn", a.float(), there), (0, x)) for a, x in zip(self.along(me).chunk(3, -1), (K, 0, K))]
        w = self._choose(q_blend, blend, torch.cat([b.row > 0, all_], 1)[:, None], on[0]).exp() * F.softplus(much[..., :1].float())
        who = self._choose(q_which, which[:, :N], some[:, None] | ~some.any(1)[:, None, None], on[1]).exp() * torch.sigmoid(much[..., 1:].float()) * some.any(1)[:, None, None]
        up = self._choose(q_hang, hang, torch.cat([begun.here, all_], 1)[:, None], on[2]).exp()
        free, thoughts = self.free_t(me).float(), w[:, :, N:] * m.counts[:, None]
        of, free = w[:, :, :N] + thoughts @ m.of, free + thoughts @ m.free          # a thought about thoughts is made of what they are made of
        seen = of @ begun.seen[b.row] + free @ (self.says().T @ self.point) + self.source.weight[THOUGHT] + self.somebody * who.sum(-1, keepdim=True)
        seen = seen + self.rel_t(me).float().softmax(-1) @ self.rel.weight
        keep = torch.sigmoid((self.keep_q(me[:, :1]) * self.keep_k(m.states)).sum(-1).float() / me.shape[-1] ** 0.5 + 3.0)
        reach = None
        if self.kinds:
            reach = torch.einsum("bkm,blmn->bkln", of / of.sum(-1, keepdim=True).clamp(min=1), begun.links)
            reach = reach if m.reach is None else torch.cat([m.reach, reach], 1)
        return Made(torch.cat([m.of, of], 1), torch.cat([m.free, free], 1), torch.cat([m.who, who], 1), torch.cat([F.pad(m.up, (0, H)), F.pad(up, (0, H))], 1),
                    torch.cat([m.seen, seen], 1), torch.cat([m.counts * keep, torch.ones(B, H, device=me.device)], 1), m.kept, m.states, reach)

    def ready_now(self, b: Batch, begun: Begun, m: Optional[Made]) -> torch.Tensor:
        """Above 0 when to think on would not make it likelier to be right."""
        now, later = self.sure(self.look(b, begun, m)).unbind(-1)
        return now - later + 1e-6

    def sure(self, m: Made) -> torch.Tensor:
        """[B, 2] log-odds that its reply would be right: now, and after thinking on."""
        return self.ready(m.me[:, 0]).float()

    # ---- saying
    def _speaking(self, b: Batch, begun: Begun, m: Optional[Made], reply):
        """The states of its thoughts and of what it said so far (seen, up, who), with nothing else in view: a reply is made of what it wrote."""
        x, up, who = reply
        B, K, L = len(x), 0 if m is None else m.of.shape[1], x.shape[1]
        T, dev = 1 + K + L, x.device
        k, r = slice(1, 1 + K), slice(1 + K, T)
        links, may = torch.zeros(B, len(LINKS) + self.kinds, T, T, device=dev), torch.ones(B, T, T, dtype=torch.bool, device=dev)
        name = {n: i for i, n in enumerate(LINKS)}
        if K:
            alive = m.counts[:, :, None] * m.counts[:, None]
            links[:, name["head"], k, k] = m.up[:, :, -K:] * alive
            links[:, name["dependent"], k, k] = (m.up[:, :, -K:] * alive).transpose(1, 2)
            links[:, name["same_somebody"], k, k] = (m.who @ begun.same @ m.who.transpose(1, 2)).clamp(max=1) * alive
            links[:, name["earlier"], k, k] = torch.ones(K, K, device=dev).tril(-1).expand(B, K, K)
            links[:, name["later"], k, k] = torch.ones(K, K, device=dev).triu(1).expand(B, K, K)
            links[:, name["same_somebody"], r, k] = (who @ begun.same @ m.who.transpose(1, 2)).clamp(max=1) * m.counts[:, None]
        if K and self.kinds:
            of = m.of / m.of.sum(-1, keepdim=True).clamp(min=1)
            links[:, len(LINKS):, k, k] = of[:, None] @ begun.alike @ of[:, None].transpose(2, 3)
        links[:, name["head"], r, r] = up
        links[:, name["earlier"], r, r] = torch.ones(L, L, device=dev).tril(-1).expand(B, L, L)
        may[:, :r.start, r] = False                                     # what is not said yet is seen by nobody
        may[:, r, r] = torch.ones(L, L, dtype=torch.bool, device=dev).tril()
        z, _kept = self._look(torch.cat([self.me[:1].expand(B, 1, -1), *([m.seen] if K else []), x], 1), links, may)
        return z, k, r

    @staticmethod
    def _same(b: Batch):
        return ((b.who[:, :, None] == b.who[:, None]) & (b.who[:, :, None] >= 0)).float()

    def _said(self, z, b: Batch, m: Optional[Made], k, r):
        """What each node of the reply is, from the states."""
        h, N, K = z[:, r], b.row.shape[1], 0 if m is None else m.of.shape[1]
        blend, which, hang = self.key(z).chunk(3, -1)
        q_blend, q_which, q_hang = self.speak(h).chunk(3, -1)
        L, free, dev = h.shape[1], self.free_s(h).float(), z.device
        of, who = torch.zeros(len(z), L, N, device=dev), torch.full((len(z), L, N), 1.0 / N, device=dev)
        if K:
            there = torch.ones(len(z), 1, K, dtype=torch.bool, device=dev)
            w = self._choose(q_blend, blend[:, k], there).exp() * F.softplus(self.much_s(h).float()) * m.counts[:, None]
            of, free = w @ m.of, free + w @ m.free
            who = self._choose(q_which, which[:, k], there).exp() @ m.who
        who = (who + 1e-9).log()
        before = torch.ones(L, L, dtype=torch.bool, device=dev).tril()          # the first stands for "on nothing"
        return dict(kind=F.log_softmax(self.kind(h).float(), -1), of=of, free=free, who=who, rel=F.log_softmax(self.say_rel(h).float(), -1),
                    tag=F.log_softmax(self.say_tag(h).float(), -1), up=self._choose(q_hang, hang[:, r], before.expand(len(z), L, L)))

    def reply(self, b: Batch, begun: Begun, m: Optional[Made]):
        """While learning: every node of the right reply, each from those before it."""
        seen = begun.seen
        B, L = b.say_kind.shape
        known = seen[b.say_row] * (b.say_row > 0)[..., None] + self.rel(b.say_rel) + self.source.weight[SAID] + self.somebody * (b.say_who >= 0)[..., None]
        x = torch.cat([self.mouth.expand(B, 1, -1), known[:, :-1]], 1)
        up = torch.zeros(B, L, L, device=x.device)          # the node at place j is the one before; it hangs on place up + 1, the first on the mouth
        j = torch.arange(1, L, device=x.device)
        up[torch.arange(B, device=x.device)[:, None], j, (b.say_up[:, :-1] + 1).clamp(min=0)] = 1.0      # each reply its own
        who = torch.cat([torch.zeros(B, 1, b.who.shape[1], device=x.device), ((b.say_who[:, :-1, None] == b.who[:, None]) & (b.who[:, None] >= 0)).float()], 1)
        who = who / who.sum(-1, keepdim=True).clamp(min=1)
        z, k, r = self._speaking(b, begun, m, (x, up, who))
        return self._said(z, b, m, k, r)

    def loss(self, o, b: Batch, s: Space, begun):
        """(loss of every reply [B], whether every node of it is right [B])"""
        real, node = b.say_kind >= 0, b.say_kind > 0
        pick = (lambda lp, y: -lp.gather(-1, y.clamp(min=0)[..., None])[..., 0])
        among = torch.cat([b.row.flatten(), b.say_row.flatten()]).unique()
        among = among[s.meant[among]]              # it has to be told from every other point that is spoken of here
        far, _own = self.far(o["of"], o["free"], b, s, begun.seen_out, among)
        size, at = s.size, torch.searchsorted(among, b.say_row).clamp(max=len(among) - 1)
        meant, named = b.say_kind == MEANT, b.say_kind == NAMED
        off = (far.gather(-1, at[..., None])[..., 0].clamp(min=0) / size[b.say_row].clamp(min=1e-6))
        back = F.log_softmax(-far * self.sharp.exp(), -1)            # can it be told from all others?
        whom = (o["who"].exp() * (b.who[:, None] == b.say_who[..., None])).sum(-1).clamp(min=1e-9)
        up = b.say_up + 1
        # the point itself must be right, however far off it is: only to be nearer to the right one than to others would leave it free to grow without end
        each = (pick(o["kind"], b.say_kind) * real + (pick(o["rel"], b.say_rel) + pick(o["tag"], b.say_tag) + pick(o["up"], up)) * node
                + (4 * torch.where(off < 1, off, 2 * off.clamp(min=1).sqrt() - 1) + pick(back, at)) * meant - whom.log() * named)
        best = o["who"].argmax(-1)
        right = ((o["kind"].argmax(-1) == b.say_kind) | ~real) & (((o["rel"].argmax(-1) == b.say_rel) & (o["up"].argmax(-1) == up)) | ~node)
        right = right & ((far.argmin(-1) == at) | ~meant) & ((b.who.gather(1, best) == b.say_who) | ~named)
        return each.sum(1), right.all(1), {"off": (off * meant).sum() / meant.sum().clamp(min=1)}

    def learn(self, b: Batch, s: Space, steps: int, write: bool = True, on: int = 0):
        """-> (loss, share of whole replies right). It thinks for ``steps`` steps and says the reply. ``on``: then it thinks on for so many, and says it again; so
        it learns whether that helps."""
        begun, m = self.begin(b, s), None
        for _ in range(steps if write else 0):
            m = self.step(b, begun, m)
        each, right, more = self.loss(self.reply(b, begun, m), b, s, begun)
        m = self.look(b, begun, m)
        sure, loss = self.sure(m), each.mean()
        told = F.binary_cross_entropy_with_logits(sure[:, 0], right.float())
        if on:
            for _ in range(on):
                m = self.step(b, begun, m)
            later, then, _more = self.loss(self.reply(b, begun, m), b, s, begun)
            loss = (loss + later.mean()) / 2
            told = told + F.binary_cross_entropy_with_logits(sure[:, 1], then.float())
        return loss + 0.2 * told, right, {**more, "ready": sure.detach()[:, 0]}

    @torch.no_grad()
    def answer(self, b: Batch, s: Space, budget: int = 1000):
        """One conversation: thinks until it is ready and says its tree. -> ([node], steps), or (None, steps) if time was up.
        It is ready when it does not expect to be surer after thinking on, or when it did, thought on for as long as that was about (``AHEAD``), and is
        less sure than it had expected."""
        begun, m = self.begin(b, s), None
        N, t, best, expected = b.row.shape[1], 0, None, []
        while True:
            m = self.look(b, begun, m)
            now, later = self.sure(m)[0].tolist()
            if best is None or now > best[0]:
                best = now, t, m
            expected.append(later)
            if now >= later or t >= AHEAD and now < expected[t - AHEAD]:
                break
            if t >= budget:
                return None, t
            m = self.step(b, begun, m)
            t += 1
        m = best[2]
        x, nodes = self.mouth.expand(1, 1, -1), []
        up, who = torch.zeros(1, 1, 1, device=x.device), torch.zeros(1, 1, N, device=x.device)
        while len(nodes) < budget:
            z, k, r = self._speaking(b, begun, m, (x, up, who))
            o = {n: v[:, -1:] for n, v in self._said(z, b, m, k, r).items()}
            kind = int(o["kind"].argmax())
            if kind == END:
                break
            rel, on = int(o["rel"].argmax()), int(o["up"].argmax())
            one = torch.zeros(1, 1, N, device=x.device)
            if kind == NAMED:
                one[0, 0, int(o["who"].argmax())] = 1.0
                seen = self.somebody + (one @ (begun.seen[b.row] * (b.row > 0)[..., None]))
            else:
                seen = o["of"] @ begun.seen[b.row] + o["free"] @ (self.says().T @ self.point)
            nodes.append(dict(kind=kind, rel=rel, up=on - 1, tag=int(o["tag"].argmax()), who=int(o["who"].argmax()), of=o["of"][0, 0], free=o["free"][0, 0]))
            x = torch.cat([x, seen + self.rel.weight[rel] + self.source.weight[SAID]], 1)
            up = F.pad(up, (0, 1, 0, 1))
            up[0, -1, on] = 1.0
            who = torch.cat([who, one], 1)
        return nodes, t

    def point_of(self, node, b: Batch, points: List[Dict[int, float]]) -> Dict[int, float]:
        """The dimensions of a node that it made, for the decoder."""
        full = self.says() @ node["free"]
        full = (full[self.stands] if self.kinds else full).detach().cpu().numpy()
        out = {int(a): float(full[a]) for a in np.flatnonzero(np.abs(full) > 1e-3)}
        for r, w in zip(b.row[0].tolist(), node["of"].tolist()):
            for a, v in points[r].items() if abs(w) > 1e-4 else ():
                out[a] = out.get(a, 0.0) + w * v
        return out
