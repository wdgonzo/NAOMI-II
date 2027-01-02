"""One small net that resolves one clause at a time, and says a clause.

A clause is slots: what it says, and one for each relation in which something hangs directly on that. In every slot is one thing with all that hangs on it, folded (naomi.folding): the thing itself, and what hangs there. So a clause has always the same size, however much is in it, and what is inside a clause has been folded into its slot before it is its turn.
Talks of any length are read clause by clause by the same weights, with places to keep things in that do not get more: what the net has read is only there as far as it kept it. Nothing looks at all words at once.

At every clause it lines up the slots with those of the question and with what it keeps, and says for every place whether to keep what is there or to take what is in one of the slots. In the end it says for every slot of the reply where that comes from: the question, what it kept, a thing of its own making, or nothing.
Nothing that is a choice is mixed: a word is put together from parts, and each part is picked - what is meant, in which form, and whether the "yes" or "no" of the tag goes with it. Then they are added. What has a clause or a phrase in it that it did not read is ordered: the same net says a smaller clause for that slot, and in that one a smaller one again, and each is folded into its slot. What it said is read like any other clause, before it says the next.

Beside that it judges: with every clause it reads it holds that against the question, and sets a tag (TAGS): that it is so, that it is not so, that it cannot be known, or that this was not what was asked. A tag is one of these and never something between, and what it says is said with the tag in view.

Before it says a sentence, or thinks it, it holds that against the question, what it kept and how far the words that it made lie from any word there is, and judges whether it makes sense (``sense``). If not, it reads its own attempt as something doubted and says it again, for as long as that makes more sense than what it had.

While it speaks it goes back into the trees of what it read (naomi.walk): it takes an object from there, or starts from it when it makes one of its own, and what is to hang on a thing and was nowhere as a whole it puts together.

    s = net.start(question)                 # the clause of the question that all others are in
    s = net.read(s, clause, source)         # again and again
    reply = net.say(s)"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .folding import ROLES, turns
from .walk import Build, Objects, Walk

SLOTS = ROLES                   # what the clause says, the relations, and what stands beside it: "bread, milk and cheese" is "bread" with a smaller clause beside it
PARTS = 2                       # the thing itself, and what hangs there
DOUBTED = 5                     # where a clause comes from (naomi.thinker): its own, and it made no sense
MOST = 64                       # clauses in one sentence: only so that a net that has learned nothing yet comes to an end
TAGS = SO, NOT_SO, UNKNOWN, OTHER = range(4)            # nothing has been read that settles it: UNKNOWN


@dataclass
class State:
    asked: torch.Tensor         # [B, SLOTS, PARTS, K] the question
    kept: torch.Tensor          # [B, places, PARTS, K]
    mind: torch.Tensor          # [B, wide]
    one: torch.Tensor           # [B, PARTS, K] the question as one thing
    asks: torch.Tensor          # [B, ...] how the question looks to it
    judged: torch.Tensor        # [B, TAGS] how much speaks for each tag so far
    trees: Objects | None = None        # all objects of what it read

    @property
    def tag(self) -> torch.Tensor:
        """[B]"""
        return self.judged.argmax(1)


@dataclass
class Reply:
    """What it would say, before anything is picked; of N clauses, each in the talk ``of``"""
    of: torch.Tensor            # [N] which talk
    mind: torch.Tensor          # [N, wide] what it says this clause with; a smaller one is ordered from here
    there: torch.Tensor         # [N, SLOTS] whether there is anything in it
    more: torch.Tensor          # [N] whether another sentence follows
    whence: torch.Tensor        # [N, SLOTS, PARTS, sources] log of how likely each is taken; the last two: nothing, and its own
    sources: torch.Tensor       # [B, PARTS, sources - 1, K] what those are, by talk; its own is not in here
    own: torch.Tensor           # [N, SLOTS, PARTS, K]; of a net that walks only what it makes them from
    form: torch.Tensor          # [N, SLOTS, forms and small words + 1]; the last: as it is where the meaning is taken from
    answers: torch.Tensor       # [N, SLOTS] whether the word of the tag goes with it
    smaller: torch.Tensor       # [N, SLOTS] whether it is to be a smaller clause
    trees: Objects | None = None
    look: tuple | None = None   # what the objects look like (Walk.look)

    def blend(self, n, slot, *more) -> torch.Tensor:
        """``mixed`` of some slots alone; ``more``: what was fetched and made for them [n, PARTS, K], in the order of ``whence``"""
        p = self.whence[n, slot].exp()
        return torch.einsum("npt,nptk->npk", p[..., :-len(more)], self.sources[self.of[n]]) + sum(p[..., i - len(more), None] * x for i, x in enumerate(more))

    def mixed(self) -> torch.Tensor:
        """[N, SLOTS, PARTS, K] all sources by how likely they are: only to learn from"""
        p = self.whence.exp()
        return torch.einsum("nspt,nptk->nspk", p[..., :-1], self.sources[self.of]) + p[..., -1:] * self.own


def alike(a, b, turned=None) -> tuple:
    """[B, A, PARTS, K], [B, C, PARTS, K] -> ([B, A * C * PARTS * 2] how near each of the one is to each of the other, and whether they are the same; [B, A * C * PARTS] how much they clash: on how much of what both say they say opposite things).
    ``turned`` ([B, A], [B, C]), 1 to -1: a thing that something turns over ("not") is set against others as if it lay on the other side of everything that it says"""
    a, b = a.transpose(1, 2).float(), b.transpose(1, 2).float()
    dot, a2, b2 = a @ b.transpose(2, 3), (a ** 2).sum(-1), (b ** 2).sum(-1)
    with torch.no_grad():                                       # how much both say at all: nothing is learned by that, and it would have to be kept
        both = a.abs() @ b.abs().transpose(2, 3)
    if turned is not None:
        s = turned[0][:, :, None] * turned[1][:, None]
        dot = dot * torch.stack([s, torch.ones_like(s)], 1)
    some = (a2[..., None] > 1e-6) & (b2[..., None, :] > 1e-6)
    far = (a2[..., None] + b2[..., None, :] - 2 * dot).clamp(min=0)
    size = (a2[..., None] * b2[..., None, :]).clamp(min=1e-6).sqrt()
    return torch.cat([(dot / size * some).flatten(1), (torch.exp(-8 * far) * some).flatten(1)], 1), ((both - dot) / 2 / size * some).flatten(1)


class ClauseNet(nn.Module):
    def __init__(self, dims: int, wide: int = 384, narrow: int = 32, places: int = 16, sources: int = 8, basic: int = 0, words: int = 0, chooses: bool = False, doubts: bool = False, walks: bool = False):
        """``walks``: it goes back into what it read while it speaks. ``doubts``: it judges what it is about to say. ``chooses``: what it keeps in a place is one thing, as it was read, and never a blend of several. ``basic``: how many of the dimensions are those of forms and small words; ``words``: how many forms and small words there are"""
        super().__init__()
        self.config = dict(dims=dims, wide=wide, narrow=narrow, places=places, sources=sources, basic=basic, words=words, chooses=chooses, doubts=doubts, walks=walks)
        self.places, self.wide, self.basic, self.chooses, self.doubts, self.walks = places, wide, basic, chooses, doubts, walks
        self.sure = 1.0 if chooses else 0.0                     # how often it has to choose while it practises; when it is asked, always or never
        self.seen = nn.ModuleList(nn.Linear(dims, narrow, bias=False) for _ in range(PARTS))        # what of a meaning matters to where things go
        self.source = nn.Embedding(sources, 32)
        self.turns_over = nn.Linear(dims, 1)                    # whether what hangs on a thing turns it over ("not"); at first nothing does
        nn.init.zeros_(self.turns_over.weight), nn.init.constant_(self.turns_over.bias, -5.0)
        S, R = SLOTS, places
        size = (2 * S + R) * PARTS * (narrow + 1)
        self.take_in = nn.Sequential(nn.Linear(size + 2 * PARTS * (S * S + S * R) + 32 + PARTS * (S * S + S * R), wide), nn.GELU(), nn.LayerNorm(wide), nn.Linear(wide, wide), nn.GELU())          # how things clash comes last: a net of before did not know it (``clashing``)
        self.go_on = nn.GRUCell(wide, wide)
        self.keep = nn.Linear(2 * wide, R * PARTS * (S + 2))    # as it was, one of the slots, or the clause as a whole
        self.think = nn.Sequential(nn.Linear(wide + (S + R) * PARTS * (narrow + 1) + 3 * PARTS * S * R, wide), nn.GELU(), nn.LayerNorm(wide), nn.Linear(wide, wide), nn.GELU())
        self.choose = nn.Linear(wide, S * PARTS * (R + S + 3 + walks))  # a place, a slot of the question, the question as a whole, nothing, (an object of what it read,) its own
        self.there, self.more = nn.Linear(wide, S), nn.Linear(wide, 1)
        self.own = nn.Linear(wide, S * PARTS * 64)
        self.point = nn.Linear(64, dims)
        self.link = nn.Linear(wide, S * (R + 2 * S))    # its own thing may bear another: which, and how that hangs there
        self.judge = nn.Sequential(nn.Linear(2 * PARTS * (S * S + S * R) + 2 * wide + len(TAGS) + PARTS * (S * S + S * R), 256), nn.GELU(), nn.LayerNorm(256), nn.Linear(256, 2 * len(TAGS)))
        self.told = nn.Embedding(len(TAGS), wide)               # what a tag does to what is said
        self.form, self.answers, self.smaller = nn.Linear(64, words + 1), nn.Linear(wide, S), nn.Linear(wide, S)
        self.slot = nn.Embedding(S, 64)
        if walks:
            self.walk, self.build = Walk(dims, wide, S), Build(wide, R + S, words)
            self.start_from = nn.Linear(dims, 64, bias=False)   # what it makes itself it makes from something
            nn.init.zeros_(self.start_from.weight)
        if doubts:
            self.sound = nn.Sequential(nn.Linear((2 * S + R) * PARTS * (narrow + 1) + 2 * PARTS * (S * S + S * R) + wide + len(TAGS) + S + PARTS * (S * S + S * R), 256), nn.GELU(), nn.LayerNorm(256), nn.Linear(256, 1))
        self.order = nn.Sequential(nn.Linear(wide + 64, wide), nn.GELU(), nn.LayerNorm(wide), nn.Linear(wide, wide), nn.GELU())
        self.register_buffer("forms", torch.zeros(words, basic))                    # where the forms and small words lie: from the language's words, not learned
        self.register_buffer("tagged", torch.zeros(len(TAGS), dims - basic))        # and what is said for a tag; zeros where nothing is
        self.register_buffer("thinks", torch.zeros(dims - basic))                   # what a sentence says that is only thought
        self.register_buffer("reach", torch.tensor(1e6))                   # how far out the farthest word lies: a thing that it makes lies no farther
        self.register_buffer("turn", turns(dims), persistent=False)
        with torch.no_grad():                                   # at first everything is kept as it is, and what is read goes nowhere
            self.keep.weight *= 0.1
            b = self.keep.bias.view(R, PARTS, S + 2)
            b.zero_()
            b[..., 0] = 2.0
            self.smaller.bias.fill_(-2.0)
            self.told.weight.zero_()

    def turned(self, x) -> torch.Tensor:
        """[..., PARTS, K] -> [...] 1: the thing is as it is, -1: what hangs on it turns it over. Nothing is changed: whoever looks at the thing sees both, and it can be taken off again"""
        return 1 - 2 * self.turns_over(x[..., 1, :].to(self.turns_over.weight.dtype)).sigmoid()[..., 0].float()

    def against(self, a, b) -> tuple:
        """``alike``, with what is turned over"""
        return alike(a, b, (self.turned(a), self.turned(b)))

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
        same, clash = (torch.cat(x, 1) for x in zip(self.against(clause, s.asked), self.against(clause, s.kept)))
        x = self.take_in(torch.cat([self.view(clause), s.asks, self.view(s.kept), same, self.source(source), clash], 1))
        mind, judged = self.go_on(x, s.mind), s.judged
        if torch.is_tensor(judge) or judge:
            new, much = self.judge(torch.cat([same, x, mind, judged.softmax(-1), clash], 1)).chunk(2, 1)
            judged = judged + much.sigmoid() * (new - judged)
            on_ = judge if torch.is_tensor(judge) else on       # of some it may bear on it, and of others not
            judged = judged if on_ is None else torch.where(on_[:, None], judged, s.judged)
        how = self.keep(torch.cat([mind, x], 1)).view(len(x), self.places, PARTS, SLOTS + 2).softmax(-1)
        if self.chooses and (not self.training or self.sure >= 1 or self.sure > 0 and float(torch.rand(())) < self.sure):
            how = F.one_hot(how.argmax(-1), how.shape[-1]).to(how.dtype) + (how - how.detach())       # it goes on with the one; what it learns it learns by how likely each was
        new = torch.cat([clause, one[:, None]], 1)
        kept = how[..., :1] * s.kept + torch.einsum("brps,bspk->brpk", how[..., 1:], new)
        if on is not None:
            mind, kept = torch.where(on[:, None], mind, s.mind), torch.where(on[:, None, None, None], kept, s.kept)
        return replace(s, mind=mind, kept=kept, judged=judged)

    def say(self, s: State, tag=None) -> Reply:
        """The next sentence. ``tag`` [B]: to be said with this one, not with its own"""
        h = self.think(torch.cat([s.mind, self.view(s.kept), s.asks, *self.against(s.asked, s.kept)], 1)) + self.told(s.tag if tag is None else tag)
        things = torch.cat([s.kept, s.asked, s.one[:, None]], 1)
        look = self.walk.look(s.trees, s.asked[:, :, 0], self.turned(s.trees.at), self.turned(s.asked)) if self.walks else None
        return self.parts(h, torch.arange(len(h), device=h.device), torch.cat([things, torch.zeros_like(things[:, :1])], 1).transpose(1, 2), s.trees, look)

    def within(self, r: Reply, n, slot) -> Reply:
        """A smaller clause for each ``slot`` [M] of the clauses ``n`` [M] of ``r``"""
        return self.parts(self.order(torch.cat([r.mind[n], self.slot(slot)], 1)), r.of[n], r.sources, r.trees, r.look)

    def parts(self, h, of, sources, trees=None, look=None) -> Reply:
        N, R = len(h), self.places
        code = self.own(h).view(N, SLOTS, PARTS, 64)
        if self.walks:
            return Reply(of, h, self.there(h), self.more(h)[:, 0], self.choose(h).view(N, SLOTS, PARTS, R + SLOTS + 4).log_softmax(-1), sources, code, self.form(code[:, :, 0]), self.answers(h), self.smaller(h), trees, look)
        own, link = self.point(code), self.link(h).view(N, SLOTS, R + 2 * SLOTS)
        which, how, any_ = link[..., :R + SLOTS].softmax(-1), link[..., R + SLOTS:-1].softmax(-1), link[..., -1:].sigmoid()
        bears = torch.einsum("nst,ntk->nsk", which, sources[:, :, :R + SLOTS].sum(1)[of])
        hung = sum(how[..., k, None] * (bears @ self.turn[k + 1]) for k in range(SLOTS - 1))
        within = self.within_reach
        own = torch.stack([torch.cat([own[:, :, 0, :self.basic], within(own[:, :, 0, self.basic:])], -1), within(own[:, :, 1]) + any_ * hung], 2)
        return Reply(of, h, self.there(h), self.more(h)[:, 0], self.choose(h).view(N, SLOTS, PARTS, R + SLOTS + 3).log_softmax(-1), sources, own, self.form(code[:, :, 0]), self.answers(h), self.smaller(h))

    def things(self, r: Reply, n) -> torch.Tensor:
        """[n, T, K] what there is to attach: what it kept and what was asked about, each with all that hangs on it, and the small words"""
        seen = r.sources[r.of[n]][:, :, :self.places + SLOTS].sum(1)
        return torch.cat([seen, F.pad(self.forms, (0, seen.shape[-1] - self.basic))[None].expand(len(n), -1, -1).to(seen.dtype)], 1)

    def fetch(self, r: Reply, n, slot, learn=False) -> tuple:
        """For some slots -> ([n, PARTS, K] what it fetches out of what it read, [n, K] the thing that it makes, starting from that one, and when it is to ``learn``: (which of them [m], twice as many: for the thing, then for what hangs there; which object [m]; log of how likely [m]))"""
        o, h, of, K = r.trees, r.mind[n].repeat(2, 1), r.of[n].repeat(2), r.sources.shape[-1]
        place = torch.cat([slot * PARTS, slot * PARTS + 1])
        if learn:
            q, k, lp = way = self.walk(o, r.look, h, of, place)
            part = (q >= len(n)).long()
            soft = torch.zeros(len(of), K, device=h.device).index_add(0, q, lp.exp()[:, None] * o.at[k, part].float())
            top = torch.full((len(of),), -torch.inf, device=h.device).scatter_reduce(0, q, lp.detach(), "amax")
            i = torch.nonzero(lp.detach() == top[q])[:, 0]
            hard = torch.zeros_like(soft).index_put((q[i],), o.at[k[i], part[i]].float())
            got = hard + soft - soft.detach()                   # it goes on with the one; what it learns it learns by how likely each was
        else:
            way, m = None, len(n)
            end = self.walk.go(o, r.look, h[m:], of[m:], place[m:])
            hangs = o.at[end.clamp(min=0), 1].float() * (end >= 0)[:, None] if len(o) else torch.zeros(m, K, device=h.device)
            got = torch.cat([self.walk.gather(o, r.look, h[:m], of[:m], place[:m]), hangs])
        got = got.view(PARTS, len(n), K).transpose(0, 1)
        own = self.point(r.own[n, slot, 0] + self.start_from(got[:, 0]))
        return got, torch.cat([own[:, :self.basic], self.within_reach(own[:, self.basic:])], 1), way

    def within_reach(self, x):
        """What lies too far out is set back, and learns as if it were not: otherwise nothing would tell it that it is too big"""
        return x + (x * ((self.reach / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0) - 1)).detach()

    def put_together(self, sources, own, whence, form, answers, tag) -> torch.Tensor:
        """[n, PARTS, K] from what was picked for n slots. ``sources`` [n, PARTS, T, K], ``own`` [n, PARTS, K], ``whence`` [n, PARTS], ``form`` [n], ``answers`` [n] bool, ``tag`` [n]"""
        K, every = self.basic, torch.cat([sources, own[:, :, None]], 2)
        out = every.gather(2, whence[..., None, None].expand(-1, -1, 1, every.shape[-1]))[:, :, 0].clone()
        given = form < len(self.forms)
        out[:, 0, :K] = torch.where(given[:, None], self.forms[form.clamp(max=len(self.forms) - 1)], out[:, 0, :K])
        out[:, 0, K:] += self.tagged[tag] * answers[:, None]
        return out

    def sense(self, s: State, y, off) -> torch.Tensor:
        """[B] above 0: the sentence ``y`` [B, SLOTS, PARTS, K] makes sense here. ``off`` [B, SLOTS]: ``attempt``"""
        (a, c), (b, d) = self.against(y, s.asked), self.against(y, s.kept)
        return self.sound(torch.cat([self.view(y), s.asks, self.view(s.kept), a, b, s.mind, s.judged.softmax(-1), off, c, d], 1).float())[:, 0]

    def picked(self, r: Reply, tag) -> torch.Tensor:
        """[N, SLOTS, PARTS, K] the clauses, every part of them picked and the smaller ones in their slots"""
        return self.attempt(r, tag)[0]

    @torch.no_grad()
    def attempt(self, r: Reply, tag, near=None, itself=0.0, left: int = 0, deep: int = MOST) -> tuple:
        """``near``: what tells how far a point lies from the nearest word (naomi.words_near). ``itself``: how often it has to make a thing that it would have taken from somewhere. -> (``picked``, [N, SLOTS] how far from any word the things lie that it made, the farthest where there is a smaller clause)"""
        N, left = len(r.of), left or MOST * len(r.of)
        there = r.there > 0
        n, slot = torch.nonzero(there, as_tuple=True)
        out, off = torch.zeros(N, SLOTS, PARTS, r.sources.shape[-1], device=r.own.device), torch.zeros(N, SLOTS, device=r.own.device)
        if len(n):
            whence, own = r.whence[n, slot].argmax(-1), r.whence.shape[-1] - 1
            if itself:
                whence[:, 0] = torch.where(torch.rand(len(n), device=whence.device) < itself, own, whence[:, 0])
            made, sources, mine = whence[:, 0] == own, r.sources[r.of[n]], None
            if self.walks:
                got, thing, _way = self.fetch(r, n, slot)
                hangs, k = torch.zeros_like(thing), torch.nonzero(whence[:, 1] == own)[:, 0]
                if len(k):
                    hangs[k] = self.build.make(r.mind[n[k]], slot[k], self.things(r, n[k]), self.turn).to(hangs.dtype)
                sources, mine = torch.cat([sources, got[:, :, None].to(sources.dtype)], 2), torch.stack([thing, hangs], 1).to(sources.dtype)
            else:
                mine = r.own[n, slot]
            if near is not None and made.any():
                x = out.new_zeros(int(made.sum()), out.shape[-1])
                x[:, self.basic:] = mine[made, 0, self.basic:].to(x.dtype)
                off[n[made], slot[made]] = near(x)[1].to(off.dtype)
            out[n, slot] = self.put_together(sources, mine, whence, r.form[n, slot].argmax(-1), r.answers[n, slot] > 0, tag[r.of[n]]).to(out.dtype)
        n, slot = torch.nonzero(there & (r.smaller > 0), as_tuple=True)
        if 0 < len(n) < left and deep:
            y, far = self.attempt(self.within(r, n, slot), tag, near, itself, left - len(n), deep - 1)
            out[n, slot], off[n, slot] = self.whole(y).to(out.dtype), far.amax(1)
        return out, off

    @torch.no_grad()
    def spoken(self, s: State, near, on) -> tuple:
        """What it says next, once it is content with it. ``on`` [B] who speaks at all -> (the sentence, [B] whether another follows, the state with the verdict that it came to, [B] how much sense it makes, [B] how often it said it again)"""
        r = self.say(s)
        y, off = self.attempt(r, s.tag, near)
        more, again = r.more > 0, torch.zeros_like(r.of)
        if not self.doubts:
            return y, more, s, torch.ones_like(r.more), again
        much, t, tried = self.sense(s, y, off), s, y
        going = on & (much < 0)
        for _ in range(MOST):
            if not going.any():
                break
            t = self.read(t, tried, torch.full_like(r.of, DOUBTED), going)
            r = self.say(t)
            tried, off = self.attempt(r, t.tag, near)
            now = self.sense(replace(s, judged=t.judged), tried, off)
            better = going & (now > much)
            y, more, much = torch.where(better[:, None, None, None], tried, y), torch.where(better, r.more > 0, more), torch.where(better, now, much)
            s, again = replace(s, judged=torch.where(better[:, None], t.judged, s.judged)), again + better
            going = better & (much < 0)                         # it goes on for as long as it gets better
        return y, more, s, much, again
