"""The mind of dev/design/MODEL_DEFINITION.md, writing meanings of its own: every piece of its draft IS a point in USVS, and it may be any point, not only one that somebody has said.

It goes round as in ``naomi.builder`` (cycles and steps, and everything it goes by is on the desk), but nothing in its draft points into memory. In a step it may WRITE: the piece gets a new point, made number by number out of three things,
what the piece says so far, what it stands at in memory, and what it adds by itself. So it can take a meaning over, keep only some of it, push it along a quality, turn it round, put two together, or write something that is nowhere in view ("no",
"she", "cold" where only "hot" was said). TAKE copies the points of a whole tree as a first draft. Only somebody in particular is no point: NAME links the piece to who it is, and what is known of them comes along.

Which word a point is to be said by is the decoder's to find (``naomi.words_near``), among all words. No dimension is named in this file, and nothing here says what one means."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .builder import DONE, DOWN, FAIL, FILL as WRITE, FILLED, JUMP, MISSED, OPEN, OVER, REST, SAY, TAKE, TAKEN, UP, WORK, hangs_below
from .mind import REL_ID, RELATIONS
from .thinker import ASKED, Batch
from .words_near import Near, points

NOTHING, ADD, DROP, NAME, DEEDS = 9, 10, 11, 12, 13        # beside those of the builder; NOTHING: what it did last when it has done nothing yet
TOP = REL_ID["ROOT"]
WAYS = 8                    # of comparing two points, learned
FITS = 5 + 3 + 2 + WAYS     # the same somebody, how close, the very same, one within the other and the other way; the same for all that hangs below; hardest against each other and most together; and the ways
NOBODY = 10 ** 9            # numbers from here on say who, not what


CPU = torch.zeros(0).device


@dataclass
class Meanings:
    """The points that memory is made of, and the words that a point can be said by."""
    at: torch.Tensor            # [P, D] every point, evened out
    basic: int                  # so many of the numbers are basic dimensions,
    kinds: int                  # and from here on they are broad kinds
    near: Near
    pairs: Optional[torch.Tensor] = None        # [P, P, 4] how every two of them stand, see ``Meanings.known``

    def known(self) -> torch.Tensor:
        """Of every two points: how much of the first lies in the second and the other way round (broad kinds), and how hard they stand against each other and how far they go together on the number that says it most. Worked out once."""
        if self.pairs is None:
            x = self.at
            self.pairs = torch.cat([stands(y[:, None], x[None], self.kinds) for y in x.split(64)]).to(torch.half if x.is_cuda else torch.float32)
        return self.pairs

    @classmethod
    def of(cls, place, basic: int, kinds: int, big, forms, small, dev=CPU) -> "Meanings":
        """From arrays, as they lie in storage; ``big``, ``forms`` and ``small``: see ``Near``"""
        t, half = (lambda x: torch.from_numpy(x).to(dev)), torch.float32 if torch.device(dev) == CPU else torch.half
        return cls(points(t(place).float(), basic), basic, kinds, Near(t(big).to(half), t(forms).float(), t(small).float()))


def stands(x, y, kinds: int) -> torch.Tensor:
    """[..., 4] see ``Meanings.known``"""
    p, q, z = x[..., kinds:].clamp(min=0), y[..., kinds:].clamp(min=0), x * y
    share = torch.minimum(p, q).sum(-1)
    return torch.stack([share / p.sum(-1).clamp(min=1e-3), share / q.sum(-1).clamp(min=1e-3), torch.tanh(16 * z.amin(-1)), torch.tanh(16 * z.amax(-1))], -1)


@dataclass
class Memory:
    """What was said and is stored, looked at once."""
    up: torch.Tensor            # [B, N] what each hangs on, -1 for nothing
    turn: torch.Tensor          # [B, N] when it was said, -1 where there is no node
    rel: torch.Tensor           # [B, N] as what it hangs there
    who: torch.Tensor           # [B, N] the same number for the same somebody, -1 for what is nobody in particular
    below: torch.Tensor         # [B, N, N] whether the second is the first or hangs somewhere below it
    point: torch.Tensor         # [B, N, D] what it means as it was said, between all that the word may mean; nothing for somebody: they are compared by who they are
    usual: torch.Tensor         # [B, N, D] and by its usual meaning, which is what is taken over; for somebody what is known of them (she, he)
    fits: torch.Tensor          # [B, N, N, F] how each two stand to each other
    view: torch.Tensor          # [B, N, W] with its children and what it hangs on
    start: torch.Tensor         # [B] the top of what was said last


@dataclass
class Desk:
    """How things stand. All of it can be read."""
    point: torch.Tensor         # [B, D, K] what each piece of the draft means; for somebody what is known of them
    who: torch.Tensor           # [B, D] or who it is, -1
    up: torch.Tensor            # [B, D] what it hangs on in the draft
    rel: torch.Tensor           # [B, D] and as what
    how: torch.Tensor           # [B, D] OPEN, TAKEN, FILLED or MISSED; -1 where there is no piece
    hand: torch.Tensor          # [B] the piece in hand, -1 between two cycles
    at: torch.Tensor            # [B] where it stands in memory
    last: torch.Tensor          # [B] what it did last
    been: torch.Tensor          # [B, N] where it has been since it took the piece in hand
    said: torch.Tensor          # [B] the draft was said


ROOM = 8                    # pieces that there is room for at first; a draft gets as large as it has to be


def begin(m: Memory) -> Desk:
    B, N = m.up.shape
    dev = m.up.device
    none = (lambda: torch.full((B, ROOM), -1, dtype=torch.long, device=dev))
    how, rel = none(), none()
    how[:, 0], rel[:, 0] = OPEN, TOP
    return Desk(torch.zeros(B, ROOM, m.point.shape[-1], device=dev), none(), none(), rel, how, none()[:, 0], m.start.clone(), torch.full((B,), NOTHING, device=dev), torch.zeros(B, N, dtype=torch.bool, device=dev), torch.zeros(B, dtype=torch.bool, device=dev))


def wider(d: Desk, more: int) -> Desk:
    if more <= 0:
        return d
    who, up, rel, how = (F.pad(x, (0, more), value=-1) for x in (d.who, d.up, d.rel, d.how))
    return replace(d, point=F.pad(d.point, (0, 0, 0, more)), who=who, up=up, rel=rel, how=how)


def may(m: Memory, d: Desk) -> torch.Tensor:
    """[B, DEEDS] what can be done at all as things stand."""
    out = torch.ones(len(d.hand), DEEDS, dtype=torch.bool, device=d.hand.device)
    cycle = d.hand < 0
    out[:, :UP], out[:, UP:] = (cycle & (d.how >= 0).any(1))[:, None], ~cycle[:, None]
    out[:, UP] &= m.up.gather(1, d.at[:, None])[:, 0] >= 0
    out[:, DOWN] &= (m.up == d.at[:, None]).any(1)
    out[:, NAME] &= m.who.gather(1, d.at[:, None])[:, 0] >= 0
    out[:, NOTHING], out[:, ADD] = False, True
    return out & ~d.said[:, None]


def act(m: Memory, d: Desk, deed: torch.Tensor, to: torch.Tensor, made: torch.Tensor) -> Desk:
    """Does it. ``to``: a piece of the draft for WORK, a node of memory for DOWN and JUMP, for ADD as what the new piece hangs there; ``made`` [B, K]: the point for WRITE. Whoever has said the draft does nothing any more."""
    i, live = torch.arange(len(to), device=to.device), ~d.said
    is_ = (lambda x: (deed == x) & live)
    take, add = is_(TAKE), is_(ADD)
    rest = None
    if take.any():                                              # the tree that hangs there, into free places of the draft
        rest = m.below[i, d.at] & take[:, None]
        rest[i, d.at] = False
        d = wider(d, int((rest.sum(1) - (d.how < 0).sum(1)).max()))
    if bool(((d.how >= 0).all(1) & add).any()):
        d = wider(d, ROOM)
    point, who, up, rel, how, hand, at, been = d.point, d.who.clone(), d.up.clone(), d.rel.clone(), d.how.clone(), d.hand, d.at, d.been.clone()
    fresh = add & (hand < 0)
    begins = fresh | is_(WORK)
    at, been = torch.where(begins, m.start, at), been & ~begins[:, None]
    hand = torch.where(is_(WORK), to, hand)
    at = torch.where(is_(UP), m.up[i, at], at)
    at = torch.where(is_(DOWN) | is_(JUMP), to, at)
    been[i, at] |= ((hand >= 0) | fresh) & live
    piece, write, name, drop, miss = hand.clamp(min=0), is_(WRITE), is_(NAME), is_(DROP), is_(FAIL)
    gone = hangs_below(up)[i, piece] & (take | drop)[:, None]   # to write a piece anew leaves what hangs on it; to take a tree over, or the piece away, does not
    gone[i, piece] = drop
    who, up, rel, how = (x.masked_fill(gone, -1) for x in (who, up, rel, how))
    edit = write | name | take
    if edit.any() or drop.any():
        point = point.masked_fill(gone[..., None], 0.0)
        new = torch.where(write[:, None], made.to(point.dtype), m.usual[i, at])
        point[i[edit], piece[edit]] = new[edit]
        who[i[edit], piece[edit]] = torch.where(write, -1, m.who[i, at])[edit]
        how[i[edit], piece[edit]] = torch.where(take, TAKEN, FILLED)[edit]
    if rest is not None:
        free = (how >= 0).long().argsort(dim=1, stable=True)
        place = torch.zeros_like(m.up)
        b, x = torch.nonzero(rest, as_tuple=True)
        place[b, x] = free[b, rest.long().cumsum(1)[b, x] - 1]
        place[i[take], at[take]] = piece[take]
        y = place[b, x]
        point[b, y], who[b, y], up[b, y], rel[b, y], how[b, y] = m.usual[b, x], m.who[b, x], place[b, m.up[b, x]], m.rel[b, x], TAKEN
    if add.any():                                               # an open piece under the one in hand, or beside all others
        new = (how < 0).long().argmax(1)
        up[i[add], new[add]], rel[i[add], new[add]], how[i[add], new[add]], who[i[add], new[add]] = hand[add], to[add], OPEN, -1
        hand = torch.where(add, new, hand)
    how[i[miss], piece[miss]] = MISSED
    hand = torch.where(is_(DONE) | miss | drop, -1, hand)
    return Desk(point, who, up, rel, how, hand, at, torch.where(live, deed, d.last), been, d.said | is_(SAY))


@dataclass
class Look:
    """What it would do as things stand: log shares, and the point if it writes."""
    deed: torch.Tensor          # [B, DEEDS]
    down: torch.Tensor          # [B, N] of every node of memory, if it goes down
    jump: torch.Tensor          # [B, N] or jumps
    work: torch.Tensor          # [B, D] of every piece of the draft, if it takes one up
    new: torch.Tensor           # [B, relations] as what it puts in a new one
    made: torch.Tensor          # [B, K]


class Maker(nn.Module):
    def __init__(self, dims: int, basic: int, width: int = 128, inner: int = 0):
        super().__init__()
        self.config = dict(dims=dims, basic=basic, width=width, inner=inner)
        self.basic = basic
        W, I = width, inner or 2 * width
        two = (lambda a, b, last=True: nn.Sequential(nn.Linear(a, I), nn.GELU(), nn.Linear(I, b), *([nn.GELU()] if last else [])))
        self.take_in = nn.Linear(dims, W, bias=False)
        self.count = nn.Parameter(torch.randn(WAYS, dims) * 0.5)                                    # which numbers count when two points are compared
        self.rel, self.source, self.how, self.last = nn.Embedding(len(RELATIONS) + 1, W), nn.Embedding(5, W), nn.Embedding(4, W), nn.Embedding(DEEDS, W)
        self.somebody, self.child, self.around, self.see = nn.Parameter(torch.randn(W) * 0.05), nn.Linear(W, W), two(3 * W, W, False), nn.LayerNorm(W)
        self.place, self.piece, self.stand, self.all = two(3 * W + 7 * FITS + 5, W), two(5 * W + 5, W), two(4 * W + 5 * FITS, W), two(6 * W, W)
        self.check = two(W + FITS, W)                                                               # a piece of the draft against all of the statement in which it stands: is that there, or something else in its place?
        self.first, self.rival, self.under, self.which = nn.Linear(W, 1), two(W + 2, 1, False), nn.Linear(W, 1), nn.Linear(W, 1)
        self.deed, self.new = nn.Linear(W, DEEDS), nn.Linear(W, len(RELATIONS) + 1)
        self.keep, self.lean, self.own = nn.Linear(W, dims), nn.Linear(W, dims), two(W, dims, False)     # by how much more or less of each number of what the piece says, and of what it stands at; and what it adds
        self.open = nn.Linear(W, 6)                                                                 # how far each of the three is open, for the basic dimensions and for the others: shut is shut, or something of what it only looks at is in all that it writes
        for x in (self.keep, self.lean):
            nn.init.normal_(x.weight, std=0.01), nn.init.zeros_(x.bias)
        self.seek, self.sharp = nn.Linear(W, dims), nn.Parameter(torch.tensor(0.0))                 # the point that it looks for when it jumps

    # ---- two sets of points against each other
    def compare(self, x, y, whox, whoy, kinds: int, known=None) -> torch.Tensor:
        """``x`` [B, X, K], ``y`` [B, Y, K] -> [B, X, Y, FITS] with nothing yet for the three about all that hangs below; ``known``: how each two stand, if that has been worked out"""
        u, v = F.normalize(x, dim=-1, eps=1e-4), F.normalize(y, dim=-1, eps=1e-4)
        close = u @ v.transpose(1, 2)
        some = ((x != 0).any(-1)[:, :, None] & (y != 0).any(-1)[:, None]).float()
        with torch.no_grad():
            far = torch.cdist(x.float(), y.float())
            same = ((whox[:, :, None] == whoy[:, None]) & (whox >= 0)[:, :, None]).float()
            if known is None:
                known = torch.zeros(*close.shape, 4, device=x.device)
                b, k = torch.nonzero((x != 0).any(-1), as_tuple=True)          # only pieces that are there
                for part in torch.arange(len(b), device=x.device).split(max(1, 2 ** 28 // max(1, y.shape[1] * y.shape[2]))):
                    known[b[part], k[part]] = stands(x[b[part], k[part]][:, None], y[b[part]], kinds)
            known = known.float()
        w = F.softplus(self.count)
        w = w / w.mean(1, keepdim=True)
        ways = [(u * w[k]) @ v.transpose(1, 2) for k in range(WAYS)]
        none = torch.zeros_like(close)
        return torch.stack([same, close * some, torch.exp(-8 * far ** 2) * some, known[..., 0] * some, known[..., 1] * some, none, none, none, known[..., 2] * some, known[..., 3] * some, *ways], -1)

    @staticmethod
    def all_below(fits, x, y, lowx, lowy, whox, whoy):
        """Puts in how close the sums of all that hangs below each two are, and how many of the somebodies of each are among those of the other."""
        a, b = F.normalize(lowx @ x, dim=-1, eps=1e-4), F.normalize(lowy @ y, dim=-1, eps=1e-4)
        among = lowx @ fits[..., 0] @ lowy.transpose(1, 2)
        nx, ny = (lowx @ (whox >= 0).float()[..., None]).clamp(min=1), (lowy @ (whoy >= 0).float()[..., None]).clamp(min=1)
        return torch.cat([fits[..., :5], torch.stack([a @ b.transpose(1, 2), among / nx, among / ny.transpose(1, 2)], -1), fits[..., 8:]], -1)

    # ---- once
    def remember(self, b: Batch, s: Meanings) -> Memory:
        B, N = b.row.shape
        here, some = b.turn >= 0, b.who >= 0
        point, usual = s.at[b.mix] * (here & ~some)[..., None], s.at[b.row] * here[..., None]
        who = torch.where(here, b.who, -1)
        below = hangs_below(b.up) & here[:, :, None] & here[:, None]
        fits = self.all_below(self.compare(point, point, who, who, s.kinds, s.known()[b.mix[:, :, None], b.mix[:, None]]), point, point, below.float(), below.float(), who, who)
        full = self.take_in(s.at[b.mix]) + self.somebody * some[..., None] + self.rel(b.rel) + self.source(b.source)
        full = full * here[..., None]
        hung = (b.up[:, :, None] == torch.arange(N, device=here.device)).float()
        view = full + self.around(torch.cat([full, hung @ full, hung.transpose(1, 2) @ torch.tanh(self.child(full))], -1))
        start = ((b.source == ASKED) & (b.up < 0) & here).float().argmax(1)
        return Memory(b.up, b.turn, b.rel, who, below, point, usual, fits, self.see(view) * here[..., None], start)

    # ---- one deed
    def look(self, m: Memory, d: Desk, kinds: int) -> Look:
        B, N = m.up.shape
        D = int(((d.how >= 0).any(0) * torch.arange(1, d.how.shape[1] + 1, device=d.how.device)).max().clamp(min=1))
        x, who, up, how = d.point[:, :D].float(), d.who[:, :D], d.up[:, :D], d.how[:, :D]
        i, real, hand, busy = torch.arange(B, device=x.device), how >= 0, d.hand.clamp(min=0, max=D - 1), d.hand >= 0
        low = (hangs_below(up) & real[:, :, None] & real[:, None])
        thing = x * (who < 0)[..., None]
        fits = self.all_below(self.compare(thing, m.point, who, m.who, kinds), thing, m.point, low.float(), m.below.float(), who, m.who) * real[..., None, None]
        over = up.gather(1, hand[:, None])[:, 0]
        pieces = torch.arange(D, device=x.device)[None]
        here, above = pieces == hand[:, None], (pieces == over[:, None]) & (over >= 0)[:, None]
        beside, under = (up == over[:, None]) & (over >= 0)[:, None] & ~here, low[i, hand] & ~here
        role = torch.stack([here, above, beside, under, ~(here | above | beside | under)], 1) & real[:, None] & busy[:, None, None]
        role[:, REST] |= real & ~busy[:, None]

        def strongest(r):                                       # opposed counts as much as alike
            f = fits * role[:, r, :, None, None]
            high, low_ = f.amax(1), f.amin(1)
            return torch.where(high >= -low_, high, low_)
        most = torch.cat([strongest(r) for r in range(5)], -1)                                      # [B, N, 5 F]
        own = (self.take_in(x) + self.somebody * (who >= 0)[..., None] + self.how(how.clamp(min=0)) + self.rel(d.rel[:, :D].clamp(min=0))) * real[..., None]       # the pieces, as it takes them in
        twin = torch.maximum(fits[..., 0], fits[..., 2])                                            # who or what is the same in the draft: what it is there
        twin = torch.einsum("bdn,bdw->bnw", twin / twin.sum(1, keepdim=True).clamp(min=1), own)
        there_ = fits * (m.turn == m.turn[i, d.at][:, None])[:, None, :, None]
        high, low_ = there_.amax(2), there_.amin(2)
        check = self.check(torch.cat([own, torch.where(high >= -low_, high, low_)], -1)) * real[..., None]
        checked = check.masked_fill(~real[..., None], -1e4).amax(1) * real.any(1)[:, None]           # what stands out most
        from_, turn, now, child = m.fits[i, d.at], m.turn, m.turn[i, d.at], m.up == d.at[:, None]
        on = busy[:, None].float()
        marks = torch.stack([turn > now[:, None], turn < now[:, None], child, d.been, busy[:, None].expand(B, N)], -1).float()
        all_draft, piece = own.sum(1) / real.sum(1, keepdim=True).clamp(min=1), own[i, hand] * on
        stand = self.stand(torch.cat([m.view[i, d.at] * on, piece, twin[i, d.at] * on, self.last(d.last), most[i, d.at] * on], -1))                    # where it stands, against the draft
        n = FITS
        head = most[..., OVER * n:(OVER + 1) * n].gather(1, m.up.clamp(min=0)[..., None].expand(-1, -1, n)) * (m.up >= 0)[..., None]                   # how what a node hangs on stands to the head of the piece
        h = self.place(torch.cat([m.view, stand[:, None].expand_as(m.view), twin, most, from_, head, marks], -1))
        there = turn >= 0
        mine = torch.where(((thing[i, hand] != 0).any(-1) & busy)[:, None], thing[i, hand], m.point[i, d.at])
        sought = F.normalize(mine + self.seek(stand), dim=-1, eps=1e-4)
        first = self.first(h)[..., 0] + (F.normalize(m.point, dim=-1, eps=1e-4) @ sought[..., None])[..., 0] * self.sharp.exp() * on
        one = first.masked_fill(~there, -1e4).softmax(-1)
        later, before = ((one[:, None] * ((turn[:, None] > turn[:, :, None]) & there[:, None])).sum(-1), (one[:, None] * ((turn[:, None] < turn[:, :, None]) & there[:, None])).sum(-1))
        jump = (first + self.rival(torch.cat([h, later[..., None], before[..., None]], -1))[..., 0]).masked_fill(~there, -1e4).log_softmax(-1)
        down = self.under(h)[..., 0].masked_fill(~child, -1e4).log_softmax(-1)
        level = torch.stack([up < 0, here & busy[:, None], (up[:, :, None] == pieces[:, None]).any(1), under & busy[:, None], real], -1).float()
        p = self.piece(torch.cat([own, own.gather(1, up.clamp(min=0)[..., None].expand_as(own)) * (up >= 0)[..., None], torch.tanh(low.float() @ own - own), check, all_draft[:, None].expand_as(own), level], -1))
        work = self.which(p)[..., 0].masked_fill(~real, -1e4).log_softmax(-1)
        g = self.all(torch.cat([stand, piece, torch.einsum("bn,bnw->bw", jump.exp(), h) * on, torch.einsum("bd,bdw->bw", work.exp(), p), torch.tanh(all_draft), checked], -1))
        # a point of its own: number by number, some of what the piece says, some of what it stands at, and what it adds
        gate = self.open(g).sigmoid()[..., None]
        K = self.basic
        gate = torch.cat([gate[:, :3].expand(-1, -1, K), gate[:, 3:].expand(-1, -1, x.shape[-1] - K)], -1)         # [B, 3, numbers]
        made = gate[:, 0] * x[i, hand] * (1 + self.keep(g)) * on + gate[:, 1] * m.usual[i, d.at] * (1 + self.lean(g)) + gate[:, 2] * self.own(g)
        return Look(self.deed(g).masked_fill(~may(m, d), -1e4).log_softmax(-1), down, jump, work, self.new(g).log_softmax(-1), made)

    @staticmethod
    def of_deed(out, deed, to):
        """[B] the log share of doing just that; how well it wrote is another matter."""
        got = out.deed.gather(1, deed[:, None])[:, 0]
        for x, share in ((DOWN, out.down), (JUMP, out.jump), (WORK, out.work), (ADD, out.new)):
            got = got + torch.where(deed == x, share.gather(1, to.clamp(min=0, max=share.shape[1] - 1)[:, None])[:, 0], 0.0)
        return got

    @torch.no_grad()
    def go(self, m: Memory, limit: int, kinds: int, draw: Optional[torch.Generator] = None, keep: bool = False):
        """By itself until it has said the draft; ``limit`` is for whoever runs it, and who is not done then has not answered. ``draw``: it tries things out.
        -> (how things stand at the end, deeds done [B], [(desk before, deed, to, made)] if they are to be kept)"""
        d, n, story = begin(m), torch.zeros(len(m.up), dtype=torch.long, device=m.up.device), []
        choose = (lambda lp: lp.argmax(-1) if draw is None else torch.multinomial(lp.float().exp(), 1, generator=draw)[:, 0])
        for _ in range(limit):
            if d.said.all():
                break
            out = self.look(m, d, kinds)
            deed = choose(torch.where(d.said[:, None], torch.zeros_like(out.deed), out.deed))
            to = torch.full_like(deed, -1)
            for x, share in ((DOWN, out.down), (JUMP, out.jump), (WORK, out.work), (ADD, out.new)):
                to = torch.where(deed == x, choose(share), to)
            if keep:
                story.append((d, deed, to, out.made))
            n, d = n + ~d.said, act(m, d, deed, to, out.made)
        return d, n, story


def says(d: Desk, near: Near) -> torch.Tensor:
    """[B, D] what the decoder makes of each piece: a number for somebody, or for the nearest of all words; -1 for no piece, -2 for one that is still open."""
    out = torch.where(d.how >= 0, -2, -1)
    full = (d.how == TAKEN) | (d.how == FILLED)
    out = torch.where(full & (d.who >= 0), NOBODY + d.who, out)
    b, x = torch.nonzero(full & (d.who < 0), as_tuple=True)
    out[b, x] = near(d.point[b, x])[0]
    return out


def tree(d: Desk, near: Near) -> torch.Tensor:
    """[B, 2] a number for the whole reply as the decoder's words have it: the same for two that say the same, piece by piece, each hanging on the same as the same, in whatever order (two that differ have the same one by chance only)."""
    real = d.how >= 0

    def mixed(x):
        for k in (0x9E3779B97F4A7C15 - 2 ** 64, 0xBF58476D1CE4E5B9 - 2 ** 64):
            x = (x ^ (x >> 29)) * k
        return x ^ (x >> 32)
    own = mixed((says(d, near) + 3) * 64 + d.rel.clamp(min=0))
    below = torch.zeros_like(own)
    while True:                                                 # from the leaves up
        now = mixed(own + below)
        next_ = torch.zeros_like(below).scatter_add(1, d.up.clamp(min=0), torch.where(real & (d.up >= 0), now, 0))
        if torch.equal(next_, below):
            return torch.stack([torch.where(real & (d.up < 0), now, 0).sum(1), real.sum(1)], 1)
        below = next_
