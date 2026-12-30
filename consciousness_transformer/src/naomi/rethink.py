"""The mind of dev/design/MODEL_DEFINITION_V2.md: a workspace of trees that rewrites itself, round after round, until it judges that it is ready to speak or to stay quiet.

**All that there is** is one table of nodes (``Ground``): what was said and is stored, what it keeps, the draft of its reply, and its thoughts. A node of the draft or of a thought is a *piece*. Every piece has a meaning of its own (any point in USVS),
hangs somewhere, and looks at one spot, which may be any node: of memory, of the draft, or of a thought. Every piece also keeps a *note*:
a point in USVS that says what it is after. It is only ever a mixture of what the piece has seen, so it can be read and traced. Nothing else goes from one round to the next.

**A round.** Every piece sees itself, what it hangs on, what hangs on it and beside it, its spot, and what that hangs on and has hanging on it (``sight``). It does one thing (``act``), all pieces at the same time. Then the whole draft is judged: go on, or end the turn.

**It looks along links** (``linked``), never at a place that nothing leads to: up and down a tree, to the same word or person elsewhere, to what was said just before or after, and back to the question. Which link to follow is learned, by meaning.

**Not only going along links.** Meanings are reckoned with: compared, summed over all that hangs below, and written new, number by number, with anything in sight put in or taken out. What a piece says is an object (``naomi.objects``): one vector with all that describes it, which need not be a word. What the decoder takes out of it is the decoder's work. As pieces can be added without end, read again, and
written over by what stands beside them, the workspace is a tape, and what is written on it says what to do next: any machine that can be written down can be run on it (tests/test_rethink.py runs one, by nothing but ``sight`` and ``act``).

No dimension is named in this file, and nothing here says what one means."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .builder import FILLED, OPEN as EMPTY
from .maker import Desk, Meanings, hangs_below
from .mind import REL_ID, RELATIONS
from .objects import held, whole
from .thinker import ASKED, SAID as DRAFT, STORED, THOUGHT, TOLD, Batch

KEPT, LAYERS = 5, 6                                             # what it put into memory itself, beside told, asked, stored; and thoughts and the draft
NOTHING, LOOK, WRITE, NAME, TAKE, ADD, APART, DROP, OPEN, KEEP, CORRECT, DEEDS = range(12)
BLANK, FULL = 0, 1
TOP = REL_ID["ROOT"]
SELF, OVER, UNDER, BESIDE, SPOT, SPOT_OVER, SPOT_UNDER, ROLES = range(8)    # what a node in sight is to the piece
WAYS = 8                                                        # of comparing two points, learned
FITS = 5 + WAYS                                                 # the same somebody, how close, how much of the one lies in the other and the other way, how close all that hangs below; and the ways


@dataclass
class Ground:
    """[B, G] each, G nodes that there is room for. What memory held at first comes first."""
    point: torch.Tensor         # [B, G, K] what it means: what is taken over, and what it is said by
    heard: torch.Tensor         # [B, G, K] the same between all that the word may mean, for comparing; nothing for somebody, who is compared by who they are
    note: torch.Tensor          # [B, G, K] what a piece is after: a mixture of what it has seen, nothing at first
    who: torch.Tensor           # who it is, -1 for nobody in particular
    up: torch.Tensor            # what it hangs on, -1 for nothing
    rel: torch.Tensor           # and as what
    layer: torch.Tensor         # where it is: -1 where there is no node
    turn: torch.Tensor          # when it was said or kept
    how: torch.Tensor           # BLANK: something belongs here and is not known yet; FULL
    at: torch.Tensor            # the spot that a piece looks at, -1 for whoever is no piece
    by: torch.Tensor            # what it was replaced by, -1
    been: torch.Tensor          # [B, G, G] where a piece has looked since it was last blank
    ended: torch.Tensor         # [B] the turn is over
    basic: int = 0              # so many of the numbers of a point are basic dimensions

    @property
    def piece(self):
        return (self.layer == DRAFT) | (self.layer == THOUGHT)


NAMES = [f.name for f in fields(Ground)]
POINTS, PLAIN, BEEN = NAMES[:3], NAMES[3:11], NAMES[11]        # by what they hold: a point, a number for each node, a mark for every two
ZERO = (PLAIN[2], PLAIN[5])                                    # as what it hangs there, and whether it is blank: 0 is nothing; for the others -1 is


def begin(b: Batch, s: Meanings, room: int = 8) -> Ground:
    """What was heard, and one blank piece that looks at the top of what was said last."""
    B, N = b.row.shape
    here, some, dev = b.turn >= 0, b.who >= 0, b.row.device
    start = ((b.source == ASKED) & (b.up < 0) & here).float().argmax(1)
    g = Ground(s.at[b.row] * here[..., None], s.at[b.mix] * (here & ~some)[..., None], torch.zeros_like(s.at[b.row]), torch.where(here, b.who, -1), torch.where(here, b.up, -1), torch.where(here, b.rel, 0), torch.where(here, b.source, -1), b.turn.clone(), here.long(),
               torch.full((B, N), -1, device=dev), torch.full((B, N), -1, device=dev), torch.zeros(B, N, N, dtype=torch.bool, device=dev), torch.zeros(B, dtype=torch.bool, device=dev), s.basic)
    g = wider(g, room)
    i = torch.arange(B, device=dev)
    g.layer[:, N], g.rel[:, N], g.at[:, N], g.how[:, N] = DRAFT, TOP, start, BLANK
    g.turn[:, N] = b.turn.amax(1) + 1
    g.been[i, N, start] = True
    return g


def wider(g: Ground, more: int) -> Ground:
    if more <= 0:
        return g
    return replace(g, point=F.pad(g.point, (0, 0, 0, more)), heard=F.pad(g.heard, (0, 0, 0, more)), note=F.pad(g.note, (0, 0, 0, more)), been=F.pad(g.been, (0, more, 0, more)), **{k: F.pad(getattr(g, k), (0, more), value=0 if k in ZERO else -1) for k in PLAIN})


def looks(g: Ground) -> torch.Tensor:
    """[B] a number for how things stand with all pieces, notes left aside: the same again means that it goes in circles."""
    i = torch.arange(1, g.up.shape[1] + 1, device=g.up.device, dtype=torch.float64)
    each = torch.stack([g.up + 1, g.rel, g.how, g.who + 1, g.at + 1, (g.point.double() * 1000).round().sum(-1)], -1).double() @ torch.tensor([7.77, 31.1, 211.3, 17.3, 1.37, 0.013], device=i.device, dtype=torch.float64)
    return ((each + 1) * (i * 0.7548776662466927 % 1 + 0.5) * g.piece).sum(1)


def back(now: torch.Tensor, before: list) -> torch.Tensor:
    """[B] who stands where it stood before"""
    out = torch.zeros_like(now, dtype=torch.bool)
    for x in before:
        out |= (x - now).abs() < 1e-6
    return out


def narrower(g: Ground) -> Ground:
    """Without the empty places at the end."""
    used = torch.nonzero((g.layer >= 0).any(0))
    G = int(used.max()) + 1 if len(used) else 1
    return replace(g, been=g.been[:, :G, :G], **{k: getattr(g, k)[:, :G] for k in (*POINTS, *PLAIN)})


def outgrown(g: Ground, room: int, most: int) -> torch.Tensor:
    """[B] whose workspace is more than the machine has room for: more than ``room`` nodes, or, where all together hold too many (pieces times places over ``most``), the largest."""
    size, pieces = (g.layer >= 0).sum(1), (g.piece & ~g.ended[:, None]).sum(1)
    much = size > room
    order = (pieces * ~much).argsort()
    return much.scatter(0, order, much[order] | ((pieces * ~much)[order].cumsum(0) * int(size.max().clamp(max=room)) > most))


def without(g: Ground, those) -> Ground:
    """``those`` [B] have no pieces any more."""
    g = replace(g, layer=torch.where(those[:, None] & g.piece, -1, g.layer))
    return narrower(g)


def below(g: Ground) -> torch.Tensor:
    """[B, G, G] whether the second is the first or hangs somewhere below it"""
    real = g.layer >= 0
    return hangs_below(g.up) & real[:, :, None] & real[:, None]


def linked(g: Ground, same=None) -> torch.Tensor:
    """[B, G, G] how far it is from the first to the second along one link, 0 where there is none. A link by a word that stands everywhere leads less than one by a rare word, and is longer. ``same``: which two are the same somebody or thing, if that is known already"""
    real, G = g.layer >= 0, g.up.shape[1]
    all_ = torch.arange(G, device=g.up.device)
    if same is None:
        u = F.normalize(g.heard.float(), dim=-1, eps=1e-4)
        same = (g.who[:, :, None] == g.who[:, None]) & (g.who >= 0)[:, :, None] | (u @ u.transpose(1, 2) > 0.999)
    pair = real[:, :, None] & real[:, None] & (all_[:, None] != all_)
    same = same & pair
    top = real & ~g.piece & (g.up < 0)
    when = torch.where(top, g.turn, 10 ** 6)
    later = torch.where(when[:, None] > when[:, :, None], when[:, None], 10 ** 6).amin(2)      # [B, G] when the next was said
    after = (top[:, :, None] & top[:, None]) & (when[:, None] == later[:, :, None])
    home = torch.zeros_like(real).scatter(1, (top & (g.layer == ASKED)).float().argmax(1, keepdim=True), True) & (g.layer == ASKED) & top
    over = g.up[:, :, None] == all_
    out = torch.where(home[:, None], 6, 0).expand(-1, G, -1)
    out = torch.where(after | after.transpose(1, 2), 6, out)
    out = torch.where(same, 1 + (2 * torch.log2(1.0 + same.sum(2, keepdim=True))).round().long(), out)
    return torch.where(over | over.transpose(1, 2), 2, out) * pair


def sight(g: Ground, b, i) -> torch.Tensor:
    """[n, ROLES, G] all that the pieces ``i`` of the talks ``b`` see, each as what it is to them. Nothing else tells them anything but where a search led."""
    G = g.up.shape[1]
    up, layer, all_ = g.up[b], g.layer[b], torch.arange(G, device=b.device)[None]
    mine, spot = g.up[b, i][:, None], g.at[b, i][:, None]
    over = g.up[b].gather(1, spot.clamp(min=0))
    real = layer >= 0
    beside = (up == mine) & (all_ != i[:, None]) & (layer == g.layer[b, i][:, None])        # those that hang on nothing are beside each other too
    return torch.stack([all_ == i[:, None], (all_ == mine), up == i[:, None], beside, all_ == spot, (all_ == over) & (spot >= 0), (up == spot) & (spot >= 0)], 1) & real[:, None]


def may(g: Ground, b, i, taught) -> torch.Tensor:
    """[n, DEEDS] what can be done at all."""
    out = torch.zeros(len(i), DEEDS, dtype=torch.bool, device=i.device)
    out[:, list(taught)] = True
    spot = g.at[b, i]
    out[:, NAME] &= (spot >= 0) & (g.how[b, spot.clamp(min=0)] == FULL)      # be the same as what is there: somebody, or any word
    out[:, TAKE] &= spot >= 0
    out[:, CORRECT] &= (spot >= 0) & ~g.piece[b, spot.clamp(min=0)]
    out[:, OPEN] &= g.how[b, i] == FULL
    out[:, NOTHING] = True
    return out


ALL = tuple(range(DEEDS))
FIRST = (NOTHING, LOOK, WRITE, NAME, TAKE, ADD, DROP, OPEN)     # what the first run is taught; the others are there and are not chosen yet


def act(g: Ground, b, i, deed, to, made, end=None, note=None) -> Ground:
    """All pieces do what they chose, at the same time, each going by how things stood before. ``b``, ``i`` [n]: which piece; ``to``: a node for LOOK, as what the new piece hangs there for ADD (as TOP: beside this one); ``made`` [n, K]: the point for WRITE; ``note`` [n, K]: what each notes, whatever else it does (none: the notes stay)."""
    if end is None:
        end = torch.zeros_like(g.ended)
    if note is None:
        note = g.note[b, i]
    live = ~(g.ended | end)[b]
    note = note[live]
    b, i, deed, to, made = b[live], i[live], deed[live], to[live], made[live]
    low, was, now = below(g), g, g.turn.amax(1) + 1
    is_ = (lambda x: deed == x)
    # what goes, with all that hangs on it; to take a tree over leaves nothing of what hung there
    gone = torch.zeros_like(g.up, dtype=torch.bool)
    for x, itself in ((DROP, True), (TAKE, False)):
        k = is_(x)
        if k.any():
            lost = low[b[k], i[k]].clone()
            if not itself:
                lost[torch.arange(int(k.sum()), device=b.device), i[k]] = False
            t, x = torch.nonzero(lost, as_tuple=True)
            gone[b[k][t], x] = True
    stays = ~gone[b, i]
    note = note[stays]
    b, i, deed, to, made = b[stays], i[stays], deed[stays], to[stays], made[stays]
    spot = was.at[b, i]
    # what is new: (which piece makes it, what it is a copy of or -1)
    copies = is_(TAKE) | is_(KEEP) | is_(CORRECT)
    into, objects = torch.zeros_like(gone), was.point           # who takes a tree over takes things, each with all that describes it in its one vector
    if is_(TAKE).any():
        into = held(was.up, was.rel, was.layer >= 0, was.who, was.point, g.basic)
        objects = whole(was.point, was.up, into)
    source = torch.where(is_(TAKE), spot, i)
    c, x = torch.nonzero(low[b, source.clamp(min=0)] & copies[:, None] & ~(into[b] & is_(TAKE)[:, None] & (torch.arange(g.up.shape[1], device=b.device) != source[:, None])), as_tuple=True)
    itself = is_(TAKE)[c] & (x == source[c])                    # a tree is taken over into the piece itself
    fresh = torch.nonzero(is_(ADD) | is_(APART))[:, 0]
    who_makes = torch.cat([c[~itself], fresh])
    copy_of = torch.cat([x[~itself], torch.full_like(fresh, -1)])
    G = g.up.shape[1]
    free = (g.layer < 0) | gone
    need = torch.zeros(len(g.up), dtype=torch.long, device=b.device).scatter_add_(0, b[who_makes], torch.ones_like(who_makes))
    short = int((need - free.sum(1)).max()) if len(who_makes) else 0
    g = replace(g, **{k: getattr(g, k).clone() for k in (*POINTS, BEEN, *PLAIN)}, ended=g.ended | end)
    if gone.any():
        g.point[gone], g.heard[gone], g.note[gone] = 0.0, 0.0, 0.0
        for k in PLAIN:
            getattr(g, k)[gone] = 0 if k in ZERO else -1
        g.been[gone] = False
        g.been &= ~gone[:, None]
        lost = torch.nonzero((g.at >= 0) & gone.gather(1, g.at.clamp(min=0)))       # whoever looked at what is gone looks at itself
        g.at[lost[:, 0], lost[:, 1]] = lost[:, 1]
    if short > 0:
        g = wider(g, max(short, 8))
        free, G = F.pad(free, (0, g.up.shape[1] - G), value=True), g.up.shape[1]
    # the pieces themselves
    g.note[b, i] = note.to(g.note.dtype)
    k = is_(LOOK)
    goal = torch.where(gone[b[k], to[k]], i[k], to[k])          # it may go in the very round in which somebody turns to it
    g.at[b[k], i[k]] = goal
    g.been[b[k], i[k], goal] = True
    k = is_(WRITE)
    g.point[b[k], i[k]] = made[k].to(g.point.dtype)
    g.heard[b[k], i[k]] = made[k].to(g.point.dtype)
    g.who[b[k], i[k]] = -1
    k = is_(NAME) | is_(TAKE)
    g.point[b[k], i[k]], g.who[b[k], i[k]] = was.point[b[k], spot[k]], was.who[b[k], spot[k]]
    g.heard[b[k], i[k]] = was.point[b[k], spot[k]] * (was.who[b[k], spot[k]] < 0)[:, None]
    k = is_(TAKE)
    g.point[b[k], i[k]] = objects[b[k], spot[k]]
    g.heard[b[k], i[k]] = objects[b[k], spot[k]] * (was.who[b[k], spot[k]] < 0)[:, None]
    k = is_(WRITE) | is_(NAME) | is_(TAKE)
    g.how[b[k], i[k]] = FULL
    k = is_(OPEN)
    g.point[b[k], i[k]], g.heard[b[k], i[k]] = 0.0, 0.0
    g.who[b[k], i[k]], g.how[b[k], i[k]] = -1, BLANK
    g.been[b[k], i[k]] = False
    if len(who_makes):
        order = free.long().argsort(dim=1, descending=True, stable=True)
        bb = b[who_makes]
        sort = bb.argsort(stable=True)
        rank = torch.empty_like(bb)
        first = torch.cumsum(need, 0) - need
        rank[sort] = torch.arange(len(bb), device=bb.device) - first[bb[sort]]
        new = order[bb, rank]
        one, cp = i[who_makes], copy_of >= 0
        d = deed[who_makes]
        keeps = (d == KEEP) | (d == CORRECT)
        g.layer[bb, new] = torch.where(keeps, KEPT, torch.where(d == APART, THOUGHT, was.layer[bb, one]))
        g.turn[bb, new], g.by[bb, new] = now[bb], -1
        g.at[bb, new] = torch.where(keeps, -1, torch.where(cp, torch.where(gone[bb, copy_of.clamp(min=0)], new, copy_of), g.at[bb, one]))
        # as what, and on what
        width = was.up.shape[1]
        where = torch.full((len(b) * width,), -1, dtype=torch.long, device=b.device)        # the new place of what is copied
        where[who_makes[cp] * width + copy_of[cp]] = new[cp]
        t = torch.nonzero(is_(TAKE))[:, 0]
        where[t * width + spot[t]] = i[t]
        src = copy_of.clamp(min=0)
        over, top = was.up[bb, src], src == source[who_makes]
        hung = where[(who_makes * width + over.clamp(min=0))]
        g.up[bb, new] = torch.where(cp, torch.where(top, -1, hung), torch.where((d == APART) | (to[who_makes] == TOP), torch.where((d == APART), -1, was.up[bb, one]), one))
        g.rel[bb, new] = torch.where(cp, torch.where(top, TOP, was.rel[bb, src]), torch.where(d == APART, TOP, to[who_makes]))
        full = torch.where((d == TAKE)[:, None], objects[bb, src], was.point[bb, src]) * cp[:, None]
        g.point[bb, new] = full
        g.who[bb, new] = torch.where(cp, was.who[bb, src], -1)
        g.heard[bb, new] = full * (g.who[bb, new] < 0)[:, None]
        g.how[bb, new] = torch.where(cp, was.how[bb, src], BLANK)
        g.note[bb, new] = (note[who_makes] * ~keeps[:, None]).to(g.note.dtype)      # who is made knows what for
        g.been[bb, new] = False
        see = torch.nonzero(g.at[bb, new] >= 0)[:, 0]
        g.been[bb[see], new[see], g.at[bb[see], new[see]]] = True
        k = torch.nonzero((d == CORRECT) & top & cp)[:, 0]      # the old one stays, and says what it was replaced by
        g.by[bb[k], spot[who_makes[k]]] = new[k]
    return g


@dataclass
class Choice:
    """What each piece would do, as log shares, and the judgement."""
    b: torch.Tensor             # [n] which talk
    i: torch.Tensor             # [n] which piece
    deed: torch.Tensor          # [n, DEEDS]
    look: torch.Tensor          # [n, G]
    rel: torch.Tensor           # [n, relations]
    made: torch.Tensor          # [n, K]
    end: torch.Tensor           # [B] log odds that it is ready
    note: torch.Tensor          # [n, K] what it notes


class Rethinker(nn.Module):
    def __init__(self, dims: int, basic: int, width: int = 160, heads: int = 4, deep: int = 2):
        super().__init__()
        self.config = dict(dims=dims, basic=basic, width=width, heads=heads, deep=deep)
        W, self.basic, self.heads = width, basic, heads
        two = (lambda a, b_: nn.Sequential(nn.Linear(a, 2 * W), nn.GELU(), nn.Linear(2 * W, b_)))
        self.take_in = nn.Linear(dims, W, bias=False)
        self.count = nn.Parameter(torch.randn(WAYS, dims) * 0.5)                                    # which numbers count when two points are compared
        self.rel, self.layer, self.how, self.role = nn.Embedding(len(RELATIONS) + 1, W), nn.Embedding(LAYERS, W), nn.Embedding(2, W), nn.Embedding(ROLES, W)
        self.somebody, self.fit, self.flags = nn.Parameter(torch.randn(W) * 0.05), two(3 * FITS + 4, W), nn.Linear(5, W)
        self.ask, self.tell, self.mix, self.calm, self.calm2 = (nn.ModuleList(x) for x in zip(*[(nn.Linear(W, W), nn.Linear(W, 2 * W), two(W, W), nn.LayerNorm(W), nn.LayerNorm(W)) for _ in range(deep)]))
        self.out = nn.LayerNorm(W)
        self.deed, self.new = nn.Linear(W, DEEDS), nn.Linear(W, len(RELATIONS) + 1)
        self.want, self.node, self.seek, self.sharp = nn.Linear(W, W), nn.Linear(W, W), nn.Linear(W, dims), nn.Parameter(torch.zeros(()))
        self.led = two(4 * FITS + 12 + W, 1)
        self.keep, self.lean, self.own, self.open = nn.Linear(W, dims), nn.Linear(W, dims), two(W, dims), nn.Linear(W, 6)
        for x in (self.keep, self.lean):
            nn.init.normal_(x.weight, std=0.01), nn.init.zeros_(x.bias)
        self.ready = two(2 * W, 1)
        self.give, self.part = nn.Linear(W, W), nn.Linear(W, W)                                     # how much of the point of each node in sight goes into a new one, or is taken out of it
        nn.init.normal_(self.give.weight, std=0.01), nn.init.zeros_(self.give.bias)
        self.after, self.jot, self.what, self.hold = nn.Linear(dims, W, bias=False), nn.Linear(W, W), nn.Linear(W, W), nn.Linear(W, 1)     # what the note says to it; which of what it sees it notes, and how much of the old note stays

    def compare(self, g: Ground, low, kinds: int) -> torch.Tensor:
        """[B, G, G, FITS] how each two stand to each other"""
        u = F.normalize(g.heard.float(), dim=-1, eps=1e-4)
        sums = low.float() @ g.heard.float()
        v = F.normalize(sums, dim=-1, eps=1e-4)
        same = ((g.who[:, :, None] == g.who[:, None]) & (g.who >= 0)[:, :, None]).float()
        w = F.softplus(self.count)
        w = w / w.mean(1, keepdim=True)
        with torch.no_grad():                                   # how much of the broad kinds of the one the other has too
            p = g.heard[..., kinds:].float().clamp(min=0)
            size = p.sum(-1).clamp(min=1e-3)
            share = torch.stack([torch.minimum(x[:, None], p).sum(-1) for x in p.unbind(1)], 1)     # one node after the other: nothing large lies about
        return torch.stack([same, u @ u.transpose(1, 2), share / size[:, :, None], share / size[:, None], v @ v.transpose(1, 2), *[(u * w[k]) @ u.transpose(1, 2) for k in range(WAYS)]], -1)

    def look(self, g: Ground, s: Meanings, taught=FIRST) -> Choice:
        B, G = g.up.shape
        real, low = g.layer >= 0, below(g)
        fits = self.compare(g, low, s.kinds)
        e = self.take_in(g.heard.float()) + self.somebody * (g.who >= 0)[..., None] + self.take_in(g.point.float()) * (g.who >= 0)[..., None] + self.rel(g.rel) + self.layer(g.layer.clamp(min=0)) + self.how(g.how) + self.after(g.note.float())
        e = e * real[..., None]
        b, i = torch.nonzero(g.piece & ~g.ended[:, None], as_tuple=True)
        n = len(b)
        spot, over = g.at[b, i], g.up[b, i]
        seen = sight(g, b, i)
        S = int(seen.sum((1, 2)).max()) if n else 1
        flat = seen.flatten(1).float()
        where = flat.topk(S, dim=1).indices                     # what is in sight, and nothing else goes on from here
        there, role, j = flat.gather(1, where) > 0, where // G, where % G
        row = b[:, None].expand_as(j)

        def held(x):                                            # how a node, if there is one, stands to those in sight
            return fits[row, x.clamp(min=0)[:, None].expand_as(j), j] * (x >= 0)[:, None, None]
        spot_of = g.at[row, j]                                  # where those beside it look, and how they stand to that
        theirs = fits[row, j, spot_of.clamp(min=0)] * (spot_of >= 0)[..., None]
        says = torch.where((g.who >= 0)[..., None], g.point, g.heard).float()                       # what a note is made of: somebody is noted by what is known of them
        noted = (F.normalize(g.note[b, i].float(), dim=-1, eps=1e-4)[:, None] @ F.normalize(says, dim=-1, eps=1e-4)[b].transpose(1, 2))[:, 0]     # [n, G] how close each is to what it is after
        clock = (g.turn[row, j] - g.turn[b, spot.clamp(min=0)][:, None]).sign().float()
        t = e[row, j] + self.role(role) + self.fit(torch.cat([held(i), held(spot), theirs, clock[..., None], (g.by[row, j] >= 0).float()[..., None], (g.turn[row, j] == g.turn[b, spot.clamp(min=0)][:, None]).float()[..., None], noted.gather(1, j)[..., None]], -1))
        h, H = e[b, i], self.heads
        for ask, tell, mix, calm, calm2 in zip(self.ask, self.tell, self.mix, self.calm, self.calm2):
            q = ask(calm(h)).view(n, H, 1, h.shape[-1] // H)
            k, v = tell(t).view(n, S, H, 2 * h.shape[-1] // H).permute(0, 2, 1, 3).chunk(2, -1)
            a = (q @ k.transpose(-1, -2) / k.shape[-1] ** 0.5).masked_fill(~there[:, None, None], -1e4).softmax(-1)
            h = h + (a @ v).reshape(n, h.shape[-1])
            h = h + mix(calm2(h))
        h = self.out(h)
        # where to look next: along one of the links from where it stands
        u = F.normalize(g.heard.float(), dim=-1, eps=1e-4)
        sought = F.normalize(self.seek(h) + g.heard[b, i].float(), dim=-1, eps=1e-4)
        near = (torch.zeros_like(u).index_put((b, i), sought.to(u.dtype)) @ u.transpose(1, 2))[b, i]          # talk by talk: all points once for every piece would fill the machine
        elsewhere = (fits[..., 0] > 0) | (fits[..., 1] > 0.999)                                     # the same somebody or the very same thing
        after = (g.turn[:, None] > g.turn[:, :, None]) & elsewhere
        last, first = (~after.any(2)).float(), (~after.transpose(1, 2).any(2)).float()             # nobody spoke of it later, or before
        all_ = torch.arange(G, device=b.device)[None]
        mine = g.turn[b, spot.clamp(min=0)][:, None]
        links = torch.stack([(g.up[b] == spot[:, None]), all_ == g.up[b, spot.clamp(min=0)][:, None], elsewhere[b, spot.clamp(min=0)], g.been[b, i], g.turn[b] > mine, g.turn[b] < mine, last[b] > 0, first[b] > 0, g.by[b] >= 0], -1).float()
        far = linked(g, elsewhere)[b, spot.clamp(min=0)]
        links = torch.cat([links, noted[..., None], far[..., None] / 8, ((g.layer[b] == ASKED) & (g.up[b] < 0)).float()[..., None]], -1)
        head, their = over.clamp(min=0), g.up[b].clamp(min=0)
        f = [fits[b, i], fits[b, spot.clamp(min=0)], fits[b, head] * (over >= 0)[:, None, None], fits[b, head].gather(1, their[..., None].expand(-1, -1, FITS)) * ((over >= 0)[:, None] & (g.up[b] >= 0))[..., None]]
        view = self.node(e)[b]
        score = (self.want(h)[:, None] * view).sum(-1) / h.shape[-1] ** 0.5 + near * self.sharp.exp() + self.led(torch.cat([*f, links, self.want(h)[:, None] * view], -1))[..., 0]
        score = score.masked_fill(far == 0, -1e4).log_softmax(-1)
        # a point of its own: number by number, some of what the piece says, some of what it looks at, and what it adds
        gate, K = self.open(h).sigmoid()[..., None], self.basic
        gate = torch.cat([gate[:, :3].expand(-1, -1, K), gate[:, 3:].expand(-1, -1, g.point.shape[-1] - K)], -1)
        made = gate[:, 0] * g.point[b, i].float() * (1 + self.keep(h)) + gate[:, 1] * g.point[b, spot.clamp(min=0)].float() * (spot >= 0)[:, None] * (1 + self.lean(h)) + gate[:, 2] * self.own(h)
        # and anything in sight, more or less of it, put in or taken out: so a thing gets what describes it, or is freed of it
        much = 1.5 * torch.tanh((self.give(h)[:, None] * self.part(t)).sum(-1) / h.shape[-1] ** 0.5) * there
        made = made + (torch.zeros_like(fits[..., 0]).index_put((row, i[:, None].expand_as(j), j), much.to(fits.dtype), accumulate=True) @ (g.point.float() * (g.who < 0)[..., None]))[b, i]
        # what it notes: some of the old note, and some of what is in sight
        pick = ((self.jot(h)[:, None] * self.what(t)).sum(-1) / h.shape[-1] ** 0.5).masked_fill(~there, -1e4).softmax(-1)
        stays = self.hold(h).sigmoid()
        note = stays * g.note[b, i].float() + (1 - stays) * (torch.zeros_like(fits[..., 0]).index_put((row, i[:, None].expand_as(j), j), (pick * there).to(fits.dtype), accumulate=True) @ says)[b, i]
        # the draft as a whole
        mine_ = (g.layer[b, i] == DRAFT).float()[:, None]
        most = torch.full((B, h.shape[-1]), -1e4, device=h.device, dtype=h.dtype).scatter_reduce(0, b[:, None].expand_as(h), torch.where(mine_ > 0, h, torch.full_like(h, -1e4)), "amax")
        count = torch.zeros(B, 1, device=h.device).index_add(0, b, mine_)
        mean = torch.zeros(B, h.shape[-1], device=h.device).index_add(0, b, h.float() * mine_) / count.clamp(min=1)
        end = self.ready(torch.cat([torch.where(count > 0, most, torch.zeros_like(most)), mean], -1))[:, 0]
        return Choice(b, i, self.deed(h).masked_fill(~may(g, b, i, taught), -1e4).log_softmax(-1), score, self.new(h).log_softmax(-1), made, end, note)

    @staticmethod
    def choose(c: Choice, draw=None, again=None):
        """(deed, to, end). ``again`` [B]: who is back where it was: the first choice led there, so it draws among all, each as likely as it is sure of it"""
        pick = (lambda lp: lp.argmax(-1) if draw is None else torch.multinomial(lp.float().exp(), 1, generator=draw)[:, 0]) if len(c.b) else (lambda lp: lp.new_zeros(0, dtype=torch.long))
        deed = pick(c.deed)
        to = torch.where(deed == LOOK, pick(c.look), torch.where(deed == ADD, pick(c.rel), -1))
        if again is not None and again.any() and len(c.b):
            other = [torch.multinomial(x.float().exp(), 1)[:, 0] for x in (c.deed, c.look, c.rel)]
            k = again[c.b]
            deed, to = torch.where(k, other[0], deed), torch.where(k, torch.where(other[0] == LOOK, other[1], torch.where(other[0] == ADD, other[2], -1)), to)
        p = c.end.sigmoid()
        return deed, to, (p > 0.5) if draw is None else torch.rand(p.shape, generator=draw, device=p.device) < p

    @torch.no_grad()
    def go(self, g: Ground, s: Meanings, limit: int, taught=FIRST, draw=None, keep: bool = False, notes: bool = True, room: int = 300):
        """By itself until the turn is over. ``limit`` is for whoever runs it: who is not done then has not answered. ``notes``: whether it may keep any, to see what they are worth. ``room``: whose workspace holds more nodes than the machine has room for has not answered either. -> (how things stand, rounds [B], [(before, choice, deed, to, end)])"""
        rounds, story, lost, stood = torch.zeros_like(g.ended, dtype=torch.long), [], torch.zeros_like(g.ended), []
        for _ in range(limit):
            if (g.ended | lost).all():
                break
            c = self.look(g, s, taught)
            now = looks(g)
            deed, to, end = self.choose(c, draw, back(now, stood))
            stood.append(now)
            if keep:
                story.append((g, c, deed, to, end))
            rounds = rounds + ~g.ended
            g = act(g, c.b, c.i, deed, to, c.made, end & ~lost, c.note if notes else None)
            much = outgrown(g, room, 10 ** 6)
            if much.any():
                lost, g = lost | much & ~g.ended, without(g, much & ~g.ended)
        return g, rounds, story


def draft(g: Ground) -> Desk:
    """The draft alone, as ``naomi.maker.tree`` reads one."""
    mine = g.layer == DRAFT
    D = max(1, int(mine.sum(1).max()))
    order = mine.long().argsort(dim=1, descending=True, stable=True)[:, :D]
    there = mine.gather(1, order)
    new = torch.full_like(g.up, -1).scatter(1, order, torch.where(there, torch.arange(D, device=order.device).expand_as(order), -1))
    up = g.up.gather(1, order)
    up = torch.where(there & (up >= 0), new.gather(1, up.clamp(min=0)), -1)
    how = torch.where(there, torch.where(g.how.gather(1, order) == FULL, FILLED, EMPTY), -1)
    none = torch.zeros(len(g.up), dtype=torch.long, device=g.up.device)
    return Desk(g.point.gather(1, order[..., None].expand(-1, -1, g.point.shape[-1])) * there[..., None], torch.where(there, g.who.gather(1, order), -1), up, torch.where(there, g.rel.gather(1, order), -1), how, none - 1, none, none, torch.zeros_like(there), g.ended)
