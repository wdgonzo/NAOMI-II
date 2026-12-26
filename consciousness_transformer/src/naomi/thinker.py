"""The mind that writes: it loops over a conversation, writes thoughts into its temporary space, and says a tree of its own.

Given is storage only: the words of the conversation as points of USVS, how they hang together, what was told, asked, thought and said, and who is the same
as whom. No dimension is named in this file, and nothing here says what one means.

**What it can write.** A node, whether thought or said, is a free point: any blend of points that it has in view, with weights of its own, and beside that a part that is
in none of them. "The red ball" can be one node. A name has no meaning of its own: that a node is this somebody is a link to them, never a guess. Each
node says what it hangs on and as what, so what is written is a tree like any that was read, and the next step reads it like the rest.

**The loop.** In every step it reads everything again, its own thoughts included, writes one more, and says how much each earlier one still counts (to correct one is to
let go of it and write another). Nothing else is carried on: what is not written down is forgotten. After every step it tells two things: how likely its reply
would be right now, and how likely if it thought on. It is ready when the second is no more than the first. No price is put on time, and how many steps it takes is not limited here; whoever runs it says when time is up, and then there is no answer rather than a forced one.

**It speaks from what it wrote** (``own``): then the reply is built from its thoughts alone and cannot look at the conversation, so that a thought is not decoration and
where a reply came from can be followed. Without ``own`` it may do both.

**Points without their size.** There are 32,000 dimensions. A free point is kept as what it is made of (weights over the points in view, and ``free``
numbers that ``Thinker.out`` turns into dimensions), and all that is asked of it, how far it lies from another point above all, follows from that exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .mind import RELATIONS

LINKS = ("head", "dependent", "sibling", "same_statement", "same_somebody", "earlier", "later", "just_before", "just_after", "close", "within", "around", "made_of", "part_of")
END, NAMED, MEANT = 0, 1, 2                     # what the next node of a reply is: none, somebody, a point
TOLD, ASKED, STORED, THOUGHT, SAID = range(5)   # where a node comes from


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

    @classmethod
    def of(cls, points: Sequence[Dict[int, float]], usual: np.ndarray, meant: np.ndarray, device="cpu", single: Optional[int] = None) -> "Space":
        """``usual`` [dimensions]: how much a dimension says, for closeness."""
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
        return cls(*(x.to(device) for x in (torch.from_numpy(at), torch.from_numpy(row), torch.from_numpy(value), m[:P] @ m.T, (m * m).sum(1), n @ n.T, within, torch.from_numpy(meant))))


class See(nn.Module):
    """Every node looks at the nodes it may see, by what they mean and along every kind of link at once."""

    def __init__(self, width: int, heads: int, drop: float, along: int = 16):
        super().__init__()
        n = len(LINKS)
        self.h, self.along = heads, along
        self.qkv, self.link, self.out = nn.Linear(width, 3 * width), nn.Linear(n, heads, bias=False), nn.Linear(width, width)
        self.give, self.get = nn.Linear(width, n * along), nn.Linear(n * (along + 1), width)
        self.n1, self.n2, self.drop = nn.LayerNorm(width), nn.LayerNorm(width), nn.Dropout(drop)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, links, may):
        """``links`` [B, kinds, N, N], ``may`` [B, N, N]: whom each may see."""
        B, N, W = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        bias = self.link(links.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~may[:, None], torch.finfo(bias.dtype).min / 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        n = links.sum(-1, keepdim=True)
        m = torch.cat([links @ self.give(y).view(B, N, len(LINKS), self.along).transpose(1, 2), n], -1) / (n + 1)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, N, W)) + self.get(m.transpose(1, 2).reshape(B, N, -1)))
        return x + self.drop(self.ff(self.n2(x)))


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


class Thinker(nn.Module):
    def __init__(self, n_axes: int, tags: int, width: int = 128, heads: int = 8, layers: int = 3, drop: float = 0.1, own: bool = False):
        super().__init__()
        self.half: Optional[torch.dtype] = None             # numbers of half the size, on a GPU
        self.thrifty = False                    # works things out twice rather than keep them
        self.config = dict(tags=tags, width=width, heads=heads, layers=layers, drop=drop, own=own)
        W, R = width, len(RELATIONS) + 1
        self.point, self.out = nn.Parameter(torch.randn(n_axes, W) * 0.05), nn.Parameter(torch.zeros(n_axes, W))
        self.rel, self.source, self.somebody = nn.Embedding(R, W), nn.Embedding(5, W), nn.Parameter(torch.randn(W) * 0.05)
        self.me, self.mouth = nn.Parameter(torch.randn(W) * 0.05), nn.Parameter(torch.randn(W) * 0.05)
        self.see, self.norm = nn.ModuleList(See(W, heads, drop) for _ in range(layers)), nn.LayerNorm(W)
        self.key = nn.Linear(W, 3 * W)          # to be blended in, to be the one meant, to be hung on
        self.think, self.speak = nn.Linear(W, 3 * W), nn.Linear(W, 3 * W)
        self.much_t, self.much_s = nn.Linear(W, 2), nn.Linear(W, 1)             # how much of a blend (and how far it is somebody)
        self.free_t, self.free_s = nn.Linear(W, W), nn.Linear(W, W)
        self.keep_q, self.keep_k, self.ready = nn.Linear(W, W), nn.Linear(W, W), nn.Linear(W, 2)
        self.rel_t = nn.Linear(W, R)
        self.kind, self.say_rel, self.say_tag = nn.Linear(W, 3), nn.Linear(W, R), nn.Linear(W, tags)
        self.sharp = nn.Parameter(torch.tensor(0.0))
        nn.init.constant_(self.keep_q.bias, 0.0), nn.init.zeros_(self.keep_q.weight)

    # ---- points
    def rows(self, s: Space):
        """Of every row: itself seen, and what it has in common with what ``free`` numbers can say."""
        add = (lambda of: torch.zeros(len(s.size), of.shape[1], device=of.device).index_add(0, s.row, of[s.at].float() * s.value[:, None]))
        return add(self.point), add(self.out)

    def far(self, of, free, b: Batch, s: Space, seen_out, among):
        """(squared distance of each made point to every row of ``among`` [..., C], its own square)"""
        cross = of @ s.gram[b.row][:, :, among] + free @ seen_out[among].T                  # [B, K, C]
        in_view = of @ s.gram[b.row[:, :, None], b.row[:, None]] + free @ seen_out[b.row].transpose(1, 2)       # [B, K, N] with every point in view
        own = (of * in_view).sum(-1) + ((of @ seen_out[b.row]) * free).sum(-1) + ((free @ (self.out.T @ self.out)) * free).sum(-1)
        return own[..., None] - 2 * cross + s.size[among], own

    # ---- reading everything
    def _links(self, b: Batch, s: Space):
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
                                                s.close[i, j] * some, within, within.transpose(1, 2), none, none)], 1)

    def _all(self, b: Batch, base, first, m: Optional[Made], reply=None):
        """The states of everything in view: itself, the conversation, its thoughts, and what it said so far. ``reply``: (seen, up, who)"""
        B, N = b.row.shape
        dev, K, L = first.device, 0 if m is None else m.of.shape[1], 0 if reply is None else reply[0].shape[1]
        T = 1 + N + K + L
        x = [self.me.expand(B, 1, -1), first] + ([m.seen] if K else []) + ([reply[0]] if L else [])
        links = torch.zeros(B, len(LINKS), T, T, device=dev)
        c, k, r = slice(1, 1 + N), slice(1 + N, 1 + N + K), slice(1 + N + K, T)
        links[:, :, c, c] = base
        same = self._same(b)
        may = torch.ones(B, T, T, dtype=torch.bool, device=dev)
        may[:, :, c] = (b.turn >= 0)[:, None]
        name = {n: i for i, n in enumerate(LINKS)}

        def both(way, back, at, to, w):
            links[:, name[way], at, to] = w
            links[:, name[back], to, at] = w.transpose(1, 2)
        if K:
            alive = m.counts[:, :, None]
            both("made_of", "part_of", k, c, m.of * alive)
            both("same_somebody", "same_somebody", k, c, (m.who @ same).clamp(max=1) * alive)
            both("head", "dependent", k, c, m.up[:, :, :N] * alive)
            both("head", "dependent", k, k, m.up[:, :, N:] * alive * m.counts[:, None])
            order = torch.ones(K, K, device=dev).tril(-1).expand(B, K, K)
            both("earlier", "later", k, k, order)
        if L:
            links[:, name["head"], r, r] = reply[1]
            links[:, name["same_somebody"], r, c] = (reply[2] @ same).clamp(max=1)
            links[:, name["earlier"], r, r] = torch.ones(L, L, device=dev).tril(-1).expand(B, L, L)
            may[:, :r.start, r] = False                                     # what is not said yet is seen by nobody
            may[:, r, r] = torch.ones(L, L, dtype=torch.bool, device=dev).tril()
        x = torch.cat(x, 1)
        with torch.autocast(x.device.type, dtype=self.half or torch.float16, enabled=self.half is not None):
            for see in self.see:
                x = checkpoint(see, x, links, may, use_reentrant=False) if self.training and self.thrifty else see(x, links, may)
        return self.norm(x.float()), c, k, r

    def _choose(self, q, key, may):
        s = q @ key.transpose(1, 2) / q.shape[-1] ** 0.5
        return F.log_softmax(s.float().masked_fill(~may, -1e9), -1)

    # ---- the loop
    def begin(self, b: Batch, s: Space):
        seen, seen_out = self.rows(s)
        first = seen[b.mix] * (b.mix > 0)[..., None] + self.rel(b.rel) + self.source(b.source) + self.somebody * (b.who >= 0)[..., None]
        return seen, seen_out, first, self._links(b, s)

    def step(self, b: Batch, begun, m: Optional[Made]):
        """One more thought. -> all its thoughts"""
        _seen, _out, first, base = begun
        B, N = b.row.shape
        z, c, k, _r = self._all(b, base, first, m)
        me = z[:, :1]
        K = 0 if m is None else m.of.shape[1]
        blend, which, hang = self.key(z[:, 1:]).chunk(3, -1)
        q_blend, q_which, q_hang = self.think(me).chunk(3, -1)
        has = torch.cat([b.row > 0, torch.ones(B, K, dtype=torch.bool, device=z.device)], 1)[:, None]
        here = torch.cat([b.turn >= 0, torch.ones(B, K, dtype=torch.bool, device=z.device)], 1)[:, None]
        much = self.much_t(me)
        w = self._choose(q_blend, blend, has).exp() * F.softplus(much[..., :1].float())
        who = self._choose(q_which, which[:, :N], (b.who >= 0)[:, None] | ~(b.who >= 0).any(1)[:, None, None]).exp() * torch.sigmoid(much[..., 1:].float()) * (b.who >= 0).any(1)[:, None, None]
        up = self._choose(q_hang, hang, here).exp()
        free = self.free_t(me).float()
        of = w[:, :, :N]
        if K:                                   # a thought about thoughts is made of what they are made of
            of, free = of + w[:, :, N:] @ m.of, free + w[:, :, N:] @ m.free
        new = Made(of, free, who, torch.cat([up, up.new_zeros(B, 1, 1)], -1), None, torch.ones(B, 1, device=z.device))
        seen = of @ begun[0][b.row] + free @ (self.out.T @ self.point) + self.source.weight[THOUGHT] + self.somebody * who.sum(-1, keepdim=True)
        seen = seen + self.rel_t(me).float().softmax(-1) @ self.rel.weight
        if not K:
            new.seen = seen
            return new
        keep = torch.sigmoid((self.keep_q(me) * self.keep_k(z[:, k])).sum(-1).float() / me.shape[-1] ** 0.5 + 3.0)
        return Made(torch.cat([m.of, of], 1), torch.cat([m.free, free], 1), torch.cat([m.who, who], 1), torch.cat([F.pad(m.up, (0, 1)), new.up], 1),
                    torch.cat([m.seen, seen], 1), torch.cat([m.counts * keep, new.counts], 1))

    def ready_now(self, b: Batch, begun, m: Optional[Made]) -> torch.Tensor:
        """Above 0 when to think on would not make it likelier to be right."""
        now, later = self.sure(b, begun, m).unbind(-1)
        return now - later + 1e-6

    def sure(self, b: Batch, begun, m: Optional[Made]) -> torch.Tensor:
        """[B, 2] log-odds that its reply would be right: now, and after thinking on."""
        return self.ready(self._all(b, begun[3], begun[2], m)[0][:, 0]).float()

    # ---- saying
    def _speaking(self, b: Batch, begun, m: Optional[Made], reply):
        """The states of its thoughts and of what it said so far, with nothing else in view."""
        if not self.config["own"]:
            z, _c, k, r = self._all(b, begun[3], begun[2], m, reply)
            return z, k, r
        x, up, who = reply
        B, K, L = len(x), 0 if m is None else m.of.shape[1], x.shape[1]
        T, dev = 1 + K + L, x.device
        k, r = slice(1, 1 + K), slice(1 + K, T)
        links, may = torch.zeros(B, len(LINKS), T, T, device=dev), torch.ones(B, T, T, dtype=torch.bool, device=dev)
        name = {n: i for i, n in enumerate(LINKS)}
        if K:
            alive = m.counts[:, :, None] * m.counts[:, None]
            links[:, name["head"], k, k] = m.up[:, :, -K:] * alive
            links[:, name["dependent"], k, k] = (m.up[:, :, -K:] * alive).transpose(1, 2)
            links[:, name["same_somebody"], k, k] = (m.who @ self._same(b) @ m.who.transpose(1, 2)).clamp(max=1) * alive
            links[:, name["earlier"], k, k] = torch.ones(K, K, device=dev).tril(-1).expand(B, K, K)
            links[:, name["later"], k, k] = torch.ones(K, K, device=dev).triu(1).expand(B, K, K)
            links[:, name["same_somebody"], r, k] = (who @ self._same(b) @ m.who.transpose(1, 2)).clamp(max=1) * m.counts[:, None]
        links[:, name["head"], r, r] = up
        links[:, name["earlier"], r, r] = torch.ones(L, L, device=dev).tril(-1).expand(B, L, L)
        may[:, :r.start, r] = False
        may[:, r, r] = torch.ones(L, L, dtype=torch.bool, device=dev).tril()
        z = torch.cat([self.me.expand(B, 1, -1), *([m.seen] if K else []), x], 1)
        with torch.autocast(z.device.type, dtype=self.half or torch.float16, enabled=self.half is not None):
            for see in self.see:
                z = see(z, links, may)
        return self.norm(z.float()), k, r

    @staticmethod
    def _same(b: Batch):
        return ((b.who[:, :, None] == b.who[:, None]) & (b.who[:, :, None] >= 0)).float()

    def _said(self, z, b: Batch, m: Optional[Made], k, r):
        """What each node of the reply is, from the states."""
        h, N, K, own = z[:, r], b.row.shape[1], 0 if m is None else m.of.shape[1], self.config["own"]
        blend, which, hang = self.key(z).chunk(3, -1)
        q_blend, q_which, q_hang = self.speak(h).chunk(3, -1)
        L, much, free, dev = h.shape[1], F.softplus(self.much_s(h).float()), self.free_s(h).float(), z.device
        of, some = torch.zeros(len(z), L, N, device=dev), b.who >= 0
        if own:
            who = torch.full((len(z), L, N), 1.0 / N, device=dev)
            if K:
                there = torch.ones(len(z), 1, K, dtype=torch.bool, device=dev)
                w = self._choose(q_blend, blend[:, k], there).exp() * much * m.counts[:, None]
                of, free = w @ m.of, free + w @ m.free
                who = self._choose(q_which, which[:, k], there).exp() @ m.who
            who = (who + 1e-9).log()
        else:
            c = slice(1, 1 + N)
            has = torch.cat([b.row > 0, torch.ones(len(z), K, dtype=torch.bool, device=dev)], 1)[:, None]
            w = self._choose(q_blend, blend[:, 1:1 + N + K], has).exp() * much
            of = w[:, :, :N]
            if K:
                w = w[:, :, N:] * m.counts[:, None]
                of, free = of + w @ m.of, free + w @ m.free
            who = self._choose(q_which, which[:, c], some[:, None] | ~some.any(1)[:, None, None])
        before = torch.ones(L, L, dtype=torch.bool, device=dev).tril()          # the first stands for "on nothing"
        return dict(kind=F.log_softmax(self.kind(h).float(), -1), of=of, free=free, who=who, rel=F.log_softmax(self.say_rel(h).float(), -1),
                    tag=F.log_softmax(self.say_tag(h).float(), -1), up=self._choose(q_hang, hang[:, r], before.expand(len(z), L, L)))

    def reply(self, b: Batch, begun, m: Optional[Made]):
        """While learning: every node of the right reply, each from those before it."""
        seen, _out, first, _base = begun
        B, L = b.say_kind.shape
        known = seen[b.say_row] * (b.say_row > 0)[..., None] + self.rel(b.say_rel) + self.source.weight[SAID] + self.somebody * (b.say_who >= 0)[..., None]
        x = torch.cat([self.mouth.expand(B, 1, -1), known[:, :-1]], 1)
        up = torch.zeros(B, L, L, device=x.device)          # the node at place j is the one before; it hangs on place up + 1, the first on the mouth
        j = torch.arange(1, L, device=x.device)
        up[:, j, (b.say_up[:, :-1] + 1).clamp(min=0)] = 1.0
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
        far, _own = self.far(o["of"], o["free"], b, s, begun[1], among)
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
        sure, loss = self.sure(b, begun, m), each.mean()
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
        """One conversation: thinks until it is ready and says its tree. -> ([node], steps), or (None, steps) if time was up."""
        begun, m = self.begin(b, s), None
        N, t = b.row.shape[1], 0
        while float(self.ready_now(b, begun, m)[0]) <= 0:
            if t >= budget:
                return None, t
            m = self.step(b, begun, m)
            t += 1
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
                seen = self.somebody + (one @ (begun[0][b.row] * (b.row > 0)[..., None]))
            else:
                seen = o["of"] @ begun[0][b.row] + o["free"] @ (self.out.T @ self.point)
            nodes.append(dict(kind=kind, rel=rel, up=on - 1, tag=int(o["tag"].argmax()), who=int(o["who"].argmax()), of=o["of"][0, 0], free=o["free"][0, 0]))
            x = torch.cat([x, seen + self.rel.weight[rel] + self.source.weight[SAID]], 1)
            up = F.pad(up, (0, 1, 0, 1))
            up[0, -1, on] = 1.0
            who = torch.cat([who, one], 1)
        return nodes, t

    def point_of(self, node, b: Batch, points: List[Dict[int, float]]) -> Dict[int, float]:
        """The dimensions of a node that it made, for the decoder."""
        full = (self.out @ node["free"]).detach().cpu().numpy()
        out = {int(a): float(full[a]) for a in np.flatnonzero(np.abs(full) > 1e-3)}
        for r, w in zip(b.row[0].tolist(), node["of"].tolist()):
            for a, v in points[r].items() if abs(w) > 1e-4 else ():
                out[a] = out.get(a, 0.0) + w * v
        return out
