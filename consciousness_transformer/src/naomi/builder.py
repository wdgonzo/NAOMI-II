"""The mind as defined in dev/design/MODEL_DEFINITION.md: it goes round in cycles, picks one piece of its draft in each, and works on that piece in small steps.

**All that there is** (``Desk``) can be read: what was said and stored (memory), the draft of the reply, the piece in hand, where it stands, what it did last and where it has been since it took the piece in hand.
Nothing else goes from one deed to the next, so every deed can be learned by itself: there is nothing to go back through.

**A cycle** picks a piece of the draft to WORK on, begins another sentence (ADD), or SAYs the draft. **A step** goes along a link (UP, DOWN), JUMPs by meaning to whatever in memory fits best, TAKEs over the tree
where it stands into the piece, FILLs the piece with what stands there, puts an open piece under it and goes on with that one (ADD, and as what: subject, object ...), or hands back: DONE, FAIL when it was not to be found,
or DROP, which takes the piece away with all that hangs below it. A piece can be taken in hand again at any time. Reading what is told into the layers of memory, looking up what is far
away, and thoughts apart from the draft are in the definition and not in here yet.

**Jumping by meaning.** Every node of memory is held against the draft at once: is it the same somebody, how close are the two points, how much of the one lies in the other, are they alike by each kind of dimension, and the same for
the sums of all that hangs below each: "the patient of Dennis" is one sum, and so is "red ball". What of all that counts is learned. No dimension is named in this file, and nothing here says what one means.

**One network** does both loops; what it is shown tells it which of the two it is in.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mind import REL_ID, RELATIONS
from .thinker import ASKED, STORED, Batch, Space

WORK, SAY, UP, DOWN, JUMP, TAKE, FILL, DONE, FAIL, NOTHING, ADD, DROP = range(12)            # NOTHING is no deed: what it did last when it has done nothing yet
DEEDS = 12
OPEN, TAKEN, FILLED, MISSED = range(4)          # how it stands with a piece: nothing there yet, taken over as it was, found, looked for and not found
HERE, OVER, BESIDE, UNDER, REST = range(5)      # where a node of the draft is, seen from the piece in hand
TOP = REL_ID["ROOT"]
FITS = 8                                        # beside those by kinds of dimensions


@dataclass
class Memory:
    """What was said and is stored, looked at once."""
    up: torch.Tensor            # [B, N] what each hangs on, -1 for nothing
    turn: torch.Tensor          # [B, N] when it was said, -1 where there is no node
    below: torch.Tensor         # [B, N, N] whether the second is the first or hangs somewhere below it
    fits: torch.Tensor          # [B, N, N, F] how the two stand to each other by what they mean
    close: torch.Tensor         # [B, N, N] how close, for sums
    same: torch.Tensor          # [B, N, N] the same somebody
    node: torch.Tensor          # [B, N, W] itself
    view: torch.Tensor          # [B, N, W] with its children and what it hangs on
    start: torch.Tensor         # [B] the top of what was said last
    says: torch.Tensor          # [B, N] a number for what each says: the same for the same
    rel: torch.Tensor           # [B, N] as what each hangs there
    point: torch.Tensor         # [B, N, D] what each means, number by number; [B, N, 0] for a mind that is not given that


@dataclass
class Desk:
    """How things stand. All of it can be read."""
    of: torch.Tensor            # [B, D] what each piece of the draft is made of: a node of memory, -1 for nothing
    up: torch.Tensor            # [B, D] what it hangs on in the draft
    rel: torch.Tensor           # [B, D] and as what
    how: torch.Tensor           # [B, D] OPEN, TAKEN, FILLED or MISSED; -1 where there is no piece
    hand: torch.Tensor          # [B] the piece in hand, -1 between two cycles
    at: torch.Tensor            # [B] where it stands in memory
    last: torch.Tensor          # [B] what it did last, NOTHING at the beginning
    been: torch.Tensor          # [B, N] where it has been since it took the piece in hand
    said: torch.Tensor          # [B] the draft was said

    def pick(self, i) -> "Desk":
        return Desk(**{f.name: getattr(self, f.name)[i] for f in fields(self)})


def begin(m: Memory) -> Desk:
    """One open piece."""
    B, N = m.up.shape
    dev = m.up.device
    none = (lambda *shape: torch.full(shape, -1, dtype=torch.long, device=dev))
    how, rel = none(B, N), none(B, N)
    how[:, 0], rel[:, 0] = OPEN, TOP
    return Desk(none(B, N), none(B, N), rel, how, none(B), m.start.clone(), torch.full((B,), NOTHING, device=dev), torch.zeros(B, N, dtype=torch.bool, device=dev), torch.zeros(B, dtype=torch.bool, device=dev))


def hangs_below(up: torch.Tensor) -> torch.Tensor:
    """[B, N, N] whether the second is the first, or hangs below it."""
    B, N = up.shape
    out = torch.eye(N, dtype=torch.bool, device=up.device).repeat(B, 1, 1)
    at = up
    while (at >= 0).any():
        out = out | (F.one_hot(at.clamp(min=0), N).bool() & (at >= 0)[..., None]).transpose(1, 2)
        at = torch.where(at >= 0, up.gather(1, at.clamp(min=0)), at)
    return out


def may(m: Memory, d: Desk) -> torch.Tensor:
    """[B, DEEDS] what can be done at all as things stand."""
    N = m.up.shape[1]
    out = torch.ones(len(d.hand), DEEDS, dtype=torch.bool, device=d.hand.device)
    cycle = d.hand < 0
    out[:, :UP], out[:, UP:] = cycle[:, None], ~cycle[:, None]
    out[:, UP] &= m.up.gather(1, d.at[:, None])[:, 0] >= 0
    out[:, DOWN] &= (m.up == d.at[:, None]).any(1)
    out[:, NOTHING], out[:, ADD] = False, True
    out[:, :UP] &= (d.how >= 0).any(1)[:, None]                 # with nothing on the desk there is nothing to work on or to say
    return out & ~d.said[:, None]


def act(m: Memory, d: Desk, deed: torch.Tensor, to: torch.Tensor) -> Desk:
    """Does it. ``to``: a piece of the draft for WORK, a node of memory for DOWN and JUMP, for ADD as what the new piece hangs there. Whoever has said the draft does nothing any more."""
    B, D = d.of.shape
    i, live = torch.arange(B, device=to.device), ~d.said
    of, up, rel, how, hand, at, been = d.of.clone(), d.up.clone(), d.rel.clone(), d.how.clone(), d.hand, d.at, d.been
    is_ = (lambda x: (deed == x) & live)
    # a cycle
    fresh = is_(ADD) & (hand < 0)
    at, been = torch.where(fresh, m.start, at), torch.where(fresh[:, None], torch.zeros_like(been), been)
    hand = torch.where(is_(WORK), to, hand)
    at = torch.where(is_(WORK), m.start, at)
    been = torch.where(is_(WORK)[:, None], torch.zeros_like(been), been)
    # going
    at = torch.where(is_(UP), m.up[i, at], at)
    at = torch.where(is_(DOWN) | is_(JUMP), to, at)
    been = been.clone()
    been[i, at] |= (hand >= 0) | fresh
    # the piece: what hung below it goes with what it was
    edit, drop, piece = is_(FILL) | is_(TAKE), is_(DROP), hand.clamp(min=0)
    gone = hangs_below(up)[i, piece] & (edit | drop)[:, None]
    gone[i, piece] = drop
    of, up, rel, how = (x.masked_fill(gone, -1) for x in (of, up, rel, how))
    of[i[edit], piece[edit]] = at[edit]
    how[i[edit], piece[edit]] = torch.where(is_(FILL), FILLED, TAKEN)[edit]
    take = is_(TAKE)
    if take.any():                                              # the tree that hangs there, into free places of the draft
        rest = m.below[i, at] & take[:, None]
        rest[i, at] = False
        more = int((rest.sum(1) - (how < 0).sum(1)).max())
        if more > 0:                                            # a draft is as large as it has to be
            of, up, rel, how = (F.pad(x, (0, more), value=-1) for x in (of, up, rel, how))
        free = (how >= 0).long().argsort(dim=1, stable=True)
        place = free.gather(1, (rest.long().cumsum(1) - 1).clamp(min=0))
        place[i, at] = piece
        b, x = torch.nonzero(rest, as_tuple=True)
        y = place[b, x]
        of[b, y], up[b, y], rel[b, y], how[b, y] = x, place[b, m.up[b, x]], m.rel[b, x], TAKEN
    add = is_(ADD)
    if add.any():                                               # an open piece under the one in hand, or beside all others
        if bool(((how >= 0).all(1) & add).any()):
            of, up, rel, how = (F.pad(x, (0, 1), value=-1) for x in (of, up, rel, how))
        new = (how < 0).long().argmax(1)
        up[i[add], new[add]], rel[i[add], new[add]], how[i[add], new[add]] = hand[add], to[add], OPEN
        hand = torch.where(add, new, hand)
    miss = is_(FAIL)
    how[i[miss], piece[miss]] = MISSED
    hand = torch.where(is_(DONE) | miss | drop, -1, hand)
    return Desk(of, up, rel, how, hand, at, torch.where(live, deed, d.last), been, d.said | is_(SAY))


class Builder(nn.Module):
    def __init__(self, rows: list, wide: int, kinds: int, width: int = 128, inner: int = 0):
        """``rows``: which row stands for each dimension (as in ``Walker``); ``kinds`` of dimensions. ``inner``: how wide its layers are inside, twice the width if not said."""
        super().__init__()
        self.config = dict(rows=rows, wide=wide, kinds=kinds, width=width, inner=inner)
        W, Fs, I = width, FITS + kinds, inner or 2 * width
        self.register_buffer("stands", torch.tensor(rows), persistent=False)
        self.point = nn.Parameter(torch.randn(max(rows) + 1, W) * 0.05)
        self.rel, self.source, self.somebody, self.how, self.last = nn.Embedding(len(RELATIONS) + 1, W), nn.Embedding(5, W), nn.Parameter(torch.randn(W) * 0.05), nn.Embedding(4, W), nn.Embedding(DEEDS, W)
        self.as_, self.new = nn.Embedding(len(RELATIONS) + 1, W), nn.Linear(W, len(RELATIONS) + 1)            # as what a piece of the draft hangs there, and as what a new one is to
        self.child, self.around, self.see = nn.Linear(W, W), nn.Sequential(nn.Linear(3 * W, I), nn.GELU(), nn.Linear(I, W)), nn.LayerNorm(W)
        two = (lambda a, b: nn.Sequential(nn.Linear(a, I), nn.GELU(), nn.Linear(I, b), nn.GELU()))
        self.place, self.piece = two(3 * W + 7 * Fs + 5, W), two(4 * W + 5 + Fs, W)          # a node of memory, and a piece of the draft, as things stand
        self.first, self.rival, self.under = nn.Linear(W, 1), nn.Sequential(nn.Linear(W + 2, min(W, I)), nn.GELU(), nn.Linear(min(W, I), 1)), nn.Linear(W, 1)
        self.which = nn.Linear(W, 1)
        self.stand, self.all = two(4 * W + 5 * Fs, W), two(5 * W, W)
        self.deed = nn.Linear(W, DEEDS)

    # ---- what it is told of meanings
    def meaning(self, b: Batch, s: Space) -> torch.Tensor:
        """[B, N, W] what each node means, as this mind takes it in"""
        used = torch.zeros(len(s.size), dtype=torch.bool, device=b.row.device)
        used[b.mix.flatten()] = True
        e = torch.nonzero(used[s.row])[:, 0]
        points = torch.zeros(len(s.size), self.point.shape[1], device=b.row.device).index_add(0, s.row[e], self.point[self.stands[s.at[e]]] * s.value[e, None])
        return points[b.mix]

    def points_of(self, b: Batch, s: Space) -> torch.Tensor:
        return b.row.new_zeros(*b.row.shape, 0, dtype=torch.float32)

    def alike(self, b: Batch, s: Space) -> torch.Tensor:
        """[B, N, N, kinds] how alike two nodes are, by every kind of dimension"""
        return s.alike[b.mix[:, :, None], b.mix[:, None]].float()

    def sought(self, m: "Memory", stand: torch.Tensor, d: "Desk") -> Optional[torch.Tensor]:
        """[B, N] how well each node of memory fits a point that it makes itself; None: it makes none"""
        return None

    # ---- once
    def remember(self, b: Batch, s: Space) -> Memory:
        B, N = b.row.shape
        here, some = b.turn >= 0, b.who >= 0
        i, j = b.mix[:, :, None], b.mix[:, None]
        thing = ~some & (b.mix > 0) & here                      # somebody goes by who it is, all else by what it means
        things = thing[:, :, None] & thing[:, None]
        same = ((b.who[:, :, None] == b.who[:, None]) & some[:, :, None] & here[:, :, None]).float()
        close = s.close[i, j].float() * things
        below = hangs_below(b.up) & here[:, :, None] & here[:, None]
        sums = below.float()
        fits = [same, close, (close > 0.999).float(), s.within[i, j].float() * things, s.within[j, i].float() * things, *self._sums(sums, sums, close, same)]
        fits = torch.cat([torch.stack(fits, -1), self.alike(b, s) * things[..., None]], -1)
        node = (self.meaning(b, s) * (b.mix > 0)[..., None] + self.somebody * some[..., None]) * here[..., None]
        full = node + self.rel(b.rel) + self.source(b.source)
        hung = (b.up[:, :, None] == torch.arange(N, device=here.device)).float()
        view = full + self.around(torch.cat([full, hung @ full, hung.transpose(1, 2) @ torch.tanh(self.child(full))], -1))
        start = ((b.source == ASKED) & (b.up < 0) & here).float().argmax(1)
        says = torch.where(some, b.who, 10 ** 6 + b.row)
        return Memory(b.up, b.turn, below, fits, close, same, node, self.see(view) * here[..., None], start, torch.where(here, says, -1), b.rel, self.points_of(b, s))

    @staticmethod
    def _sums(a, c, close, same) -> list:
        """How close the sums of the points of ``a`` [B, X, N] and ``c`` [B, Y, N] are, and how many of the somebodies of each are among those of the other."""
        size = (lambda x: ((x @ close) * x).sum(-1).clamp(min=1e-6).sqrt())
        both = (a @ close @ c.transpose(1, 2)) / (size(a)[:, :, None] * size(c)[:, None]).clamp(min=1e-3)
        among = (a @ same @ c.transpose(1, 2))
        is_ = same.diagonal(dim1=1, dim2=2)
        return [both.clamp(-1, 1), among / (a @ is_[..., None]).clamp(min=1), among / (c @ is_[..., None]).transpose(1, 2).clamp(min=1)]

    # ---- one deed
    def look(self, m: Memory, d: Desk):
        """-> (log share of every deed [B, DEEDS], of every node of memory if it goes DOWN and if it JUMPs [B, N], of every piece if it takes up WORK [B, D], of as what it ADDs one [B, relations])"""
        B, N = m.up.shape
        D = int(((d.how >= 0).any(0) * torch.arange(1, d.how.shape[1] + 1, device=d.how.device)).max().clamp(min=1))        # as many places as the largest draft has
        of, up, how, role_ = d.of[:, :D], d.up[:, :D], d.how[:, :D], self.as_(d.rel[:, :D].clamp(min=0))
        i, real, filled = torch.arange(B, device=of.device), how >= 0, of >= 0
        src, hand, busy = of.clamp(min=0), d.hand.clamp(min=0, max=D - 1), d.hand >= 0
        # how every piece of the draft stands to every node of memory
        low = hangs_below(up) & real[:, :, None] & real[:, None]
        made = F.one_hot(src, N).float() * filled[..., None]                                       # [B, D, N]
        fits = m.fits.gather(1, src[..., None, None].expand(-1, -1, N, m.fits.shape[-1])) * filled[..., None, None]
        fits = torch.cat([fits[..., :5], torch.stack(self._sums(low.float() @ made, m.below.float(), m.close, m.same), -1), fits[..., FITS:]], -1)
        over = up.gather(1, hand[:, None])[:, 0]
        pieces = torch.arange(D, device=of.device)[None]
        here, above = pieces == hand[:, None], (pieces == over[:, None]) & (over >= 0)[:, None]
        beside, under = (up == over[:, None]) & (over >= 0)[:, None] & ~here, low[i, hand] & ~here
        role = torch.stack([here, above, beside, under, ~(here | above | beside | under)], 1) & real[:, None] & busy[:, None, None]
        role[:, REST] |= real & ~busy[:, None]
        def strongest(r):                                       # opposed counts as much as alike
            f = fits * role[:, r, :, None, None]
            high, low_ = f.amax(1), f.amin(1)
            return torch.where(high >= -low_, high, low_)
        most = torch.cat([strongest(r) for r in range(5)], -1)                                      # [B, N, 5 F]
        twin = torch.maximum(fits[..., 0], fits[..., 2]) * real[..., None]                          # the same somebody or the same meaning in the draft: what it is there
        twin = torch.einsum("bdn,bdw->bnw", twin / twin.sum(1, keepdim=True).clamp(min=1), m.view[i[:, None], src] * filled[..., None])
        # every node of memory, from where it stands and with the piece in hand
        from_ = m.fits[i, d.at]
        turn, now = m.turn, m.turn[i, d.at]
        child = m.up == d.at[:, None]
        marks = torch.stack([turn > now[:, None], turn < now[:, None], child, d.been, pieces.new_ones(B, N).bool() & busy[:, None]], -1).float()
        x, piece = m.view[i, d.at], (m.node[i, src[i, hand]] * filled[i, hand][:, None] + self.how(how[i, hand].clamp(min=0)) + role_[i, hand]) * busy[:, None]
        all_draft = torch.einsum("bdn,bnw->bw", made, m.node) / real.sum(1, keepdim=True).clamp(min=1)
        stand = self.stand(torch.cat([x * busy[:, None], piece, twin[i, d.at] * busy[:, None], self.last(d.last), most[i, d.at] * busy[:, None]], -1))       # where it stands, against the draft
        h = self.place(torch.cat([m.view, stand[:, None].expand_as(m.view), twin, most, from_, self._over(m, most), marks], -1))
        there = turn >= 0
        first, sought = self.first(h)[..., 0], self.sought(m, stand, d)
        first = first if sought is None else first + sought
        one = first.masked_fill(~there, -1e4).softmax(-1)
        later, before = ((one[:, None] * ((turn[:, None] > turn[:, :, None]) & there[:, None])).sum(-1), (one[:, None] * ((turn[:, None] < turn[:, :, None]) & there[:, None])).sum(-1))
        jump = (first + self.rival(torch.cat([h, later[..., None], before[..., None]], -1))[..., 0]).masked_fill(~there, -1e4).log_softmax(-1)
        down = self.under(h)[..., 0].masked_fill(~child, -1e4).log_softmax(-1)
        # every piece of the draft
        head = up.clamp(min=0)
        own = m.node.gather(1, src[..., None].expand(-1, -1, m.node.shape[-1])) * filled[..., None]
        level = torch.stack([up < 0, here & busy[:, None], (up[:, :, None] == pieces[:, None]).any(1), under & busy[:, None], real], -1).float()
        lower = low.float() @ own - own
        mine = m.fits[i[:, None], src, src] * filled[..., None]
        p = self.piece(torch.cat([own + self.how(how.clamp(min=0)) + role_, own.gather(1, head[..., None].expand_as(own)) * (up >= 0)[..., None], torch.tanh(lower), all_draft[:, None].expand_as(own), level, mine], -1))
        work = self.which(p)[..., 0].masked_fill(~real, -1e4).log_softmax(-1)
        # all of it together: what to do
        far = torch.einsum("bn,bnw->bw", jump.exp(), h) * busy[:, None]
        draft = torch.einsum("bd,bdw->bw", work.exp(), p)
        g = self.all(torch.cat([stand, piece, far, draft, torch.tanh(all_draft)], -1))
        deed = self.deed(g).masked_fill(~may(m, d), -1e4).log_softmax(-1)
        return deed, down, jump, work, self.new(g).log_softmax(-1)

    @staticmethod
    def _over(m: Memory, most):
        """How what a node hangs on stands to the head of the piece."""
        n = most.shape[-1] // 5
        return most[..., OVER * n:(OVER + 1) * n].gather(1, m.up.clamp(min=0)[..., None].expand(-1, -1, n)) * (m.up >= 0)[..., None]

    @staticmethod
    def of_deed(out, deed, to):
        """[B] the log share of doing just that."""
        what, down, jump, work, new = out
        got = what.gather(1, deed[:, None])[:, 0]
        for x, share in ((DOWN, down), (JUMP, jump), (WORK, work), (ADD, new)):
            got = got + torch.where(deed == x, share.gather(1, to.clamp(min=0, max=share.shape[1] - 1)[:, None])[:, 0], 0.0)
        return got

    @torch.no_grad()
    def go(self, m: Memory, limit: int, draw: Optional[torch.Generator] = None, keep: bool = False):
        """By itself until it has said the draft; ``limit`` is for whoever runs it, and who is not done then has not answered. ``draw``: it tries things out instead of doing what seems best.
        -> (how things stand at the end, deeds done [B], [(desk before, deed, to)] if they are to be kept)"""
        d, n, story = begin(m), torch.zeros(len(m.up), dtype=torch.long, device=m.up.device), []
        choose = (lambda lp: lp.argmax(-1) if draw is None else torch.multinomial(lp.float().exp(), 1, generator=draw)[:, 0])
        for _ in range(limit):
            if d.said.all():
                break
            what, down, jump, work, new = self.look(m, d)
            deed = choose(torch.where(d.said[:, None], torch.zeros_like(what), what))
            to = torch.full_like(deed, -1)
            for x, share in ((DOWN, down), (JUMP, jump), (WORK, work), (ADD, new)):
                to = torch.where(deed == x, choose(share), to)
            if keep:
                story.append((d, deed, to))
            n, d = n + ~d.said, act(m, d, deed, to)
        return d, n, story


def reply(m: Memory, d: Desk) -> torch.Tensor:
    """[B, D] what every piece of the draft says; -1 where there is none."""
    return torch.where(d.of >= 0, m.says.gather(1, d.of.clamp(min=0)), torch.where(d.how >= 0, -2, -1))


def tree(m: Memory, d: Desk) -> torch.Tensor:
    """[B, 2] a number for the whole draft: the same for two that say the same, piece by piece, each hanging on the same as the same, in whatever order. Two that differ have the same one by chance only (one in 2^60 or so)."""
    B, D = d.of.shape
    says, real = reply(m, d), d.how >= 0
    def mixed(x):
        for k in (0x9E3779B97F4A7C15 - 2 ** 64, 0xBF58476D1CE4E5B9 - 2 ** 64):
            x = (x ^ (x >> 29)) * k
        return x ^ (x >> 32)
    own, below = mixed((says + 3) * 64 + d.rel.clamp(min=0)), torch.zeros_like(says)
    for _ in range(int(hangs_below(d.up).sum(1).max())):         # from the leaves up, as often as the deepest piece is deep
        now = mixed(own + below)
        next_ = torch.zeros_like(below).scatter_add(1, d.up.clamp(min=0), torch.where(real & (d.up >= 0), now, 0))
        if torch.equal(next_, below):
            break
        below = next_
    now = mixed(own + below)
    return torch.stack([torch.where(real & (d.up < 0), now, 0).sum(1), real.sum(1)], 1)
