"""Can the net that resolves one clause at a time (src/naomi/clause.py) say the right clause, when the right statements are given to it? Only that is practised here; finding them is for the eyes.

    python scripts/train_clause.py --pack maker2.gz --out runs/clause --minutes 20

It learns from the right reply alone, through all that it read: nobody tells it what to keep. What is right is told by what the decoder takes out of each slot (naomi.folding.unfold)."""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from clauses import CODES, Clauses
from naomi.clause import DOUBTED, NOT_SO, OTHER, PARTS, SLOTS, SO, TAGS, UNKNOWN, ClauseNet
from naomi.facts import Facts
from naomi.folding import Sayable, same, unfold
from naomi.follow import Follow, Links, told
from naomi.seek import Seek, loss as seek_loss
from naomi.maker import Meanings
from naomi.objects import apart, named
from naomi.doubt import Doubt
from naomi.thinker import ASKED, SAID, SECOND, STORED, TOLD
from naomi.walk import of_clauses, sums, total
from naomi.words_near import Near
from train_maker import SHARP
from train_rethink import Lessons
from shared import ASTRAY, LONG, MEANINGS, Kinds, drills, kinds_asked, shares, words_free
from ways import joins, statements, ways, word_of

NEAR = 0.02                     # so near to what is right, nothing else can be read out of it
THERE = 1e-6
CALM = 0.65
PULL = 4.0                      # as hard as a point pulls that is two off


class Talks:
    """The clauses of a course, and of its exams"""

    def __init__(self, pack, dev, near=None, few=0):
        self.c = c = Lessons(pack, dev, near, few)
        self.train = Clauses(c, c.goals, c.train, dev)
        self.tests = {k: (Clauses(c, c.test_goals[k], d, dev), talks) for k, (d, talks) in c.tests.items()}
        self.order = c.order[self.train.fine[c.order]]
        self.practised = [(c.kinds[k], 0) for k in c.pack["train kinds"][:1400]][:len(self.train.fine)]
        for D in (self.train, *(D for D, _t in self.tests.values())):
            D.out = {}                                          # what is read out of a right reply, once it was asked for

    def some(self, n):
        N, wide = len(self.order), min(len(self.order), 16 * n)
        lo = int(torch.randint(N - wide + 1, ()))
        return self.order[lo + torch.randint(wide, (n,), device=self.order.device)]


def prepared(courses, path, says, senses, facts=None):
    """Writes ``courses`` as ``ready`` reads them. On a rented machine nothing has to be cut into clauses any more."""
    n, near = (lambda x: x.cpu().numpy()), courses[0].c.space.near
    if facts is not None:
        kinds = Kinds(facts["links"])
        for T in courses:                                       # what the sentences share, and what may be put between them
            word = word_of(T.train)
            for D in (T.train, *(D for D, _t in T.tests.values())):
                shares(D, word, kinds, 3 if T is not courses[-1] else 0)
        # and which links lead to what a reply needs
        big = near.big[says[:3]].float()
        plain = set(says) | {senses.index(x) for x in ("antonym.n.01", "state.v.01", "merely.r.01")}
        for T in courses[:-1]:                                  # the puzzles need none
            word = word_of(T.train)
            for D in (T.train, *(D for D, _t in T.tests.values())):
                tag = torch.cat([tags(D, D.folded(2, i, torch.arange(CODES))[0][:, :, :SLOTS], big) for i in torch.arange(len(D.fine)).split(512)])
                D.stand, D.way = ways(D, Facts(facts["links"], len(senses)), tag, plain, word)
        for T in courses:
            words_free(T.train, word_of(T.train), kinds, list(senses))
        K = courses[0].c.space.basic
        is_ = np.concatenate([joins(K), np.zeros(near.big.shape[1], np.float32)])
    out = {"facts": None if facts is None else {"links": facts["links"], "is": is_, "senses": senses}, "says": says, "words": [n(near.big.half()), n(near.forms), n(near.small)], "courses": []}
    for T in courses:
        c = T.c
        out["courses"].append({"at": n(c.space.at), "basic": c.space.basic, "kinds": c.space.kinds, **{k: n(getattr(c, k)) for k in ("lies", "words", "where", "said")}, "order": n(T.order), "train": T.train.small(),
                               "practised": [(c.kinds[k], 0) for k in c.pack["train kinds"][:1400]][:len(T.train.fine)], "tests": {k: (D.small(), talks) for k, (D, talks) in T.tests.items()}})
    with gzip.open(path, "wb", compresslevel=3) as f:
        pickle.dump(out, f, protocol=4)


def ready(d, dev) -> list:
    """What ``prepared`` wrote -> the courses"""
    t = (lambda x: torch.from_numpy(x).to(dev))
    big, forms, small = map(t, d["words"])
    near, out = Near(big if torch.device(dev).type == "cuda" else big.float(), forms.float(), small.float()), []
    for x in d["courses"]:
        T = Talks.__new__(Talks)
        T.c = SimpleNamespace(space=Meanings(t(x["at"]), x["basic"], x["kinds"], near), **{k: t(x[k]) for k in ("lies", "words", "where", "said")})
        T.train, T.tests, T.order, T.practised = Clauses.of(x["train"], T.c, dev), {k: (Clauses.of(D, T.c, dev), talks) for k, (D, talks) in x["tests"].items()}, t(x["order"]), x["practised"]
        for D in (T.train, *(D for D, _t in T.tests.values())):
            D.out = {}
        out.append(T)
    return out


ENOUGH = 30000                                                    # talks of one kind: with more of them the kind is not practised more often
SAYS = "yes.n.01", "no.a.01", "know.v.01"                      # meanings by which a right reply shows which tag was right
THINKS = "well.n.01"                                              # and the one by which a sentence is a thought: read, and not spoken


def tags(D, aim, words):
    """[B] the tag that is right, from the right reply ``aim`` [B, sentences, SLOTS, 2, K], or one sentence of it. ``words`` [3, meanings]: SAYS. Knowing is the main thing said only where it is not known"""
    if aim.dim() == 5:
        each = torch.stack([tags(D, aim[:, k], words) for k in range(aim.shape[1])], 1)
        said = each != OTHER
        return torch.where(said.any(1), each.gather(1, said.long().argmax(1, keepdim=True))[:, 0], OTHER)
    v = aim[:, :, 0, D.c.space.basic:].float()
    much = (v @ torch.linalg.pinv(words.float()))               # [B, SLOTS, 3] how much of each is in it
    yes, no = much[..., 0].amax(1), much[..., 1].amax(1)
    out = torch.full((len(aim),), OTHER, device=aim.device)
    out[much[:, 0, 2] > 0.8] = UNKNOWN
    out[(yes > 0.8) & (yes > no)] = SO
    out[(no > 0.8) & (no > yes)] = NOT_SO
    return out


def packed(x, on):
    """[B, C, ...] with those first that count, in their order, and no more than there are"""
    k = (~on).long().argsort(dim=1, stable=True)[:, :max(1, int(on.sum(1).max()))]
    return x.gather(1, k.view(*k.shape, *[1] * (x.dim() - 2)).expand(*k.shape, *x.shape[2:]))


def reading(D, ids, mix, more=0.0, hide=False, drop=None):
    """-> (the question, [B, C, ...] clauses, [B, C] where from, [B, C] whether there is one, the question as one thing, [B, C, 2, K] each clause as one): the question first, then what is needed, as it was said. ``more``: how often a statement comes too that is not. ``hide``: the question alone. ``drop`` [B]: nothing out of storage for these"""
    q, qn, q1 = D.folded(0, ids, mix, True)
    s, sn, s1 = D.folded(1, ids, mix, True)
    q, s = q[:, :, :SLOTS], s[:, :, :SLOTS]
    on = (sn[..., 1] == 1) & (not hide)
    if drop is not None:
        on = on & ~(drop[:, None] & (sn[..., 2] == STORED))
    if more:
        other = sn[..., 1] == 2
        one = torch.where(other, sn[..., 0], -1).gather(1, (other * torch.rand(other.shape, device=s.device)).argmax(1, keepdim=True))
        on = on | other & (sn[..., 0] == one) & (torch.rand(len(ids), 1, device=s.device) < more)
    x, on, src = torch.cat([q, s], 1), torch.cat([qn[..., 1] == 1, on], 1), torch.cat([qn[..., 2], sn[..., 2]], 1)
    last = (D.start[ids, 0] - 1).clamp(min=0)
    b = torch.arange(len(ids), device=q.device)
    return q[b, last], packed(x, on), packed(src, on), packed(on, on), q1[b, last], packed(torch.cat([q1, s1], 1), on)


def sentences(D, ids, mix, others=0.0, drop=None) -> SimpleNamespace:
    """All that was said in the talks ``ids`` [B], and of what is stored that which is needed (not for ``drop`` [B]). ``others`` [B] or a number: how likely each sentence of other talks that may stand here does.
    -> q, q1, qon, qsrc: the clauses of the question, and what is stored; x, x1, src [B, C, ...] all clauses that were said, in their order; of [B, C] of which sentence, -1 where there is none; open [B, M] whether there is such a sentence; need [B, M]; asks [B, M], among [B, M, M]: naomi.seek"""
    q, qn, q1 = D.folded(0, ids, mix, True)
    s, sn, s1 = D.folded(1, ids, mix, True)
    B, M, dev, b = len(ids), D.asks.shape[1], ids.device, torch.arange(len(ids), device=ids.device)
    stored = (sn[..., 1] == 1) & (sn[..., 2] == STORED)
    if drop is not None:
        stored = stored & ~drop[:, None]
    last = (D.start[ids, 0] - 1).clamp(min=0)
    out = SimpleNamespace(asked=q[b, last], asked1=q1[b, last])
    on = torch.cat([qn[..., 1] == 1, stored], 1)
    out.qon = packed(on, on)
    out.q, out.q1, out.qsrc = (packed(torch.cat(y, 1), on) for y in ((q, s), (q1, s1), (qn[..., 2], sn[..., 2])))
    said = (sn[..., 1] > 0) & (sn[..., 2] != STORED)
    many = D.far.shape[1] if hasattr(D, "far") and (torch.is_tensor(others) or others > 0) else 0
    of, x, x1, src = [torch.where(said, sn[..., 0] + many * M, -1)], [s], [s1], [sn[..., 2]]
    asks, among = torch.zeros(B, (2 * many + 1) * M, dtype=torch.long, device=dev), torch.zeros(B, (2 * many + 1) * M, (2 * many + 1) * M, dtype=torch.uint8, device=dev)
    asks[:, many * M:(many + 1) * M], among[:, many * M:(many + 1) * M, many * M:(many + 1) * M] = D.asks[ids].long(), D.among[ids]
    for k in range(many):                                       # said before or after, by somebody else who has other points
        v, vn, v1 = D.folded(1, D.far[ids, k], mix.roll(CODES // (many + 1) * (k + 1)), True)
        much = others[:, None] if torch.is_tensor(others) else others
        here = D.safe[ids, k] & (torch.rand(B, M, device=dev) < much)
        where = torch.where(torch.rand(B, M, device=dev) < 0.5, k * M, (many + 1 + k) * M) + torch.arange(M, device=dev)
        t = vn[..., 0]
        of.append(torch.where((vn[..., 1] > 0) & here.gather(1, t), where.gather(1, t), -1))
        x.append(v), x1.append(v1), src.append(vn[..., 2])
        for lo in (k * M, (many + 1 + k) * M):
            among[:, lo:lo + M, lo:lo + M] = D.among[D.far[ids, k]]
    of, x, x1, src = (torch.cat(y, 1) for y in (of, x, x1, src))
    open_ = torch.zeros(B, asks.shape[1] + 1, dtype=torch.bool, device=dev).scatter_(1, torch.where(of >= 0, of, asks.shape[1]), True)[:, :-1]
    need = torch.zeros_like(open_)
    need[:, many * M:(many + 1) * M] = torch.zeros(B, M + 1, dtype=torch.bool, device=dev).scatter_(1, torch.where(said & (sn[..., 1] == 1), sn[..., 0], M), True)[:, :-1]
    n = max(1, int(open_.sum(1).max()))                         # only as many places as there are sentences
    to = (~open_).long().argsort(dim=1, stable=True)
    new = torch.empty_like(to).scatter_(1, to, torch.arange(to.shape[1], device=dev).expand_as(to).contiguous())
    to = to[:, :n]
    of = torch.where(of >= 0, new.gather(1, of.clamp(min=0)), -1)
    c = torch.where(of >= 0, of, n).argsort(dim=1, stable=True)[:, :max(1, int((of >= 0).sum(1).max()))]
    pick = (lambda y: y.gather(1, c.view(*c.shape, *[1] * (y.dim() - 2)).expand(*c.shape, *y.shape[2:])))
    out.of, out.x, out.x1, out.src = map(pick, (of, x, x1, src))
    out.at, out.many, out.M, out.drop = to, many, M, drop     # which sentence each of them is: first those said before by others, then those of this talk, then those after
    out.open, out.need, out.asks = open_.gather(1, to), need.gather(1, to), asks.gather(1, to)
    out.second = torch.zeros(B, n + 1, dtype=torch.bool, device=dev).scatter_(1, torch.where((out.of >= 0) & (out.src == SECOND), out.of, n), True)[:, :-1]          # asked for, if a word is in doubt: until then they are not there
    out.among = among.gather(1, to[..., None].expand(-1, -1, among.shape[2])).gather(2, to[:, None].expand(-1, n, -1)).long()
    return out


def trees(D, ids, mix, w, take):
    """All objects of the question, of what is stored of it and of the sentences ``take`` [B, M] (``sentences``), as they were said"""
    M, many, dev = w.M, w.many, ids.device
    here = torch.zeros(len(ids), (2 * many + 1) * M, dtype=torch.bool, device=dev).scatter_(1, w.at, take & w.open)
    out = D.objects(0, ids, mix, lambda x, b: torch.ones_like(b, dtype=torch.bool))
    out.when = torch.full_like(out.when, -1)
    free = torch.ones_like(ids, dtype=torch.bool) if w.drop is None else ~w.drop
    o = D.objects(1, ids, mix, lambda x, b: torch.where(x[:, 8] == STORED, (x[:, 7] == 1) & free[b], here[b, many * M + x[:, 6]]))
    o.when = torch.where(o.source == STORED, 0, many * M + o.when)
    out = out.and_(o)
    for k in range(many):
        at = torch.stack([here[:, k * M:(k + 1) * M], here[:, (many + 1 + k) * M:(many + 2 + k) * M]], 2)
        o = D.objects(1, D.far[ids, k], mix.roll(CODES // (many + 1) * (k + 1)), lambda x, b: at[b, x[:, 6]].any(1))
        o.when = torch.where(at[o.of, o.when, 0], k * M, (many + 1 + k) * M) + o.when
        out = out.and_(o)
    return out


def chosen(w, take):
    """What ``read`` reads if it is the question, what is stored of it, and the sentences ``take`` [B, M], in the order in which they were said"""
    on = torch.cat([w.qon, (w.of >= 0) & take.gather(1, w.of.clamp(min=0))], 1)
    return w.asked, packed(torch.cat([w.q, w.x], 1), on), packed(torch.cat([w.qsrc, w.src], 1), on), packed(on, on), w.asked1, packed(torch.cat([w.q1, w.x1], 1), on)


def in_turn(w, k, rank):
    """The clauses of the talks ``k`` in the order in which it went to their sentences. ``rank`` [len(k), M]: 0, 1, ..., and -1 where it has not been"""
    of, C = w.of[k], w.of.shape[1]
    r = torch.where(of >= 0, rank.gather(1, of.clamp(min=0)), -1)
    c = torch.where(r >= 0, r, 10 ** 6).argsort(dim=1, stable=True)[:, :max(1, int((r >= 0).sum(1).max()))]
    pick = (lambda y: y[k].gather(1, c.view(*c.shape, *[1] * (y.dim() - 2)).expand(*c.shape, *y.shape[2:])))
    return pick(w.x), pick(w.src), r.gather(1, c) >= 0, pick(w.x1)


def on_with(net, s, x, src, on, x1):
    for j in range(x.shape[1]):
        if on[:, j].any():
            s = net.read(s, x[:, j], src[:, j], on[:, j], x1[:, j])
    return s


def looks(net, s, w, k, been, last):
    """What speaks for each sentence of the talks ``k``; ``been`` [len(k), M] where it has been"""
    of = w.of[k]
    b, c = torch.nonzero((of >= 0) & ~been.gather(1, of.clamp(min=0)), as_tuple=True)
    since = ((w.among[k][..., None] >> torch.arange(2, device=k.device) & 1) * been[:, None, :, None]).amax(2)
    open_ = w.open[k] & ~been
    if getattr(w, "far", None) is not None:                     # what is stored and not of this talk is only seen by what it shares with the question, or with what was read since
        open_ = open_ & (~w.far[k] | (w.asks[k] > 0) | since.any(-1))
        seen = open_[b, of[b, c]]
        b, c = b[seen], c[seen]
    return net.seek(net, s, w.x[k[b], c], b, of[b, c], open_, torch.stack([w.asks[k], since[..., 0] + 2 * since[..., 1]], -1), last)


def seeking(net, w, k):
    """It has been to some of what is needed, now and then to something else too, and is to go on -> (loss, how often it does what is right)"""
    need, open_, B = w.need[k], w.open[k], len(k)
    M, r, second = need.shape[1], torch.rand(need.shape, device=k.device), w.second[k]
    asked_ = second.any(1) & (torch.rand(B, device=k.device) < 0.5)             # it has been to all that it needed, had a doubt, and was given the other ways
    first = need & ~second
    need, open_ = torch.where(asked_[:, None], need, first), open_ & (~second | asked_[:, None])
    many = torch.where(asked_, first.sum(1) + (torch.rand(B, device=k.device) * ((need & second).sum(1) + 1)).long(), (torch.rand(B, device=k.device) * (need.sum(1) + 1)).long())
    near, been = (w.asks[k] > 0), torch.zeros_like(need)       # it finds first what speaks of the same as the question, and from there on
    rank = torch.full((B, M), -1, dtype=torch.long, device=k.device)
    for j in range(int(many.max())):
        left = need & ~been
        score_ = torch.where(left, r + 2.0 * (near | ((w.among[k] > 0) & been[:, None]).any(2)) + 4.0 * ~second, -1.0)
        go = (j < many) & left.any(1)
        to = score_.argmax(1)
        rank[go, to[go]], been[go, to[go]] = j, True
    other = open_ & ~need
    go = other.any(1) & (torch.rand(B, device=k.device) < 0.2)
    to = torch.where(other, r, -1.0).argmax(1)
    rank[go, to[go]], been[go, to[go]] = many[go], True
    last = torch.where(been.any(1), rank.argmax(1), -1)
    s = on_with(net, net.start(w.asked[k], w.asked1[k]), w.q[k], w.qsrc[k], w.qon[k], w.q1[k])
    seen = SimpleNamespace(**{**vars(w), "open": w.open.index_put((k,), open_)})
    z = looks(net, on_with(net, s, *in_turn(w, k, rank)), seen, k, been, last)
    left = need & ~been
    near = left & (near | ((w.among[k] > 0) & been[:, None]).any(2))
    right_ = torch.cat([torch.where(near.any(1, keepdim=True), near, left), ~left.any(1, keepdim=True)], 1)
    return seek_loss(z, right_), right_.gather(1, z.argmax(1, keepdim=True)).float().mean()


def wonders(net, D, ids, mix, w, take):
    """It has been to the sentences ``take`` [B, M] and looks at all that it read once more -> (the objects, what speaks for doubting each, and for doubting none)"""
    s = read(net, *chosen(w, take), turns=1)
    o = trees(D, ids, mix, w, take)
    nodes = net.walk.look(o, s.asked[:, :, 0], net.turned(o.at), net.turned(s.asked))[0]
    return (o, *net.doubt(o, nodes, s.mind, (o.source == TOLD) | (o.source == ASKED)))


def wondering(net, D, ids, mix, w) -> tuple:
    """It learns where to doubt: when it has read what it needed as it was first taken, and again when it has the right way to take it, or other ways that it had no need of -> (loss, how often it does what is right, and how often where a word was taken wrongly)"""
    after = w.second.any(1) & (torch.rand(len(ids), device=ids.device) < 0.4)
    need = w.need & (~w.second | after[:, None])
    o, z, none = wonders(net, D, ids, mix, w, need | w.open & ~w.second & (torch.rand(w.open.shape, device=ids.device) < 0.15))
    slip = torch.zeros_like(o.of) if o.slip is None else o.slip
    right_ = (slip == 1) & ~after[o.of]
    at = net.doubt.points(z.detach(), none.detach(), o.of)
    some = torch.zeros(len(ids), dtype=torch.bool, device=ids.device).index_put((o.of[right_],), torch.ones((), dtype=torch.bool, device=ids.device))
    hit = torch.where(some, (at >= 0) & right_[at.clamp(min=0)], at < 0) if len(o) else ~some
    return net.doubt.loss(z, none, o.of, right_), hit, some


@torch.no_grad()
def sought(net, w, D=None, ids=None, mix=None, asks=None):
    """By itself -> [B, M] where it went. With ``D`` and a net that doubts words: when it is done it may doubt one, and gets the other ways to take it. ``asks`` a list: it gets [B] which object that is, and the objects"""
    w_open = w.open
    if asks is None:                                            # nobody asked for them yet
        w.open = w_open & ~w.second
    been, k = goes(net, w, torch.zeros_like(w.open)), torch.arange(len(w.open), device=w.of.device)
    if D is not None and hasattr(net, "doubt"):
        o, z, none = wonders(net, D, ids, mix, w, been)
        at = net.doubt.points(z, none, o.of)
        if asks is not None:
            asks += [at, o, z, none]
        elif o.slip is not None and w.second.any():             # in an exam the ways to take the word that matters were all read beforehand
            slipped = torch.zeros(len(at), dtype=torch.bool, device=at.device).index_put((o.of[o.slip == 1],), torch.ones((), dtype=torch.bool, device=at.device))
            w.doubt = slipped, torch.where(slipped, (at >= 0) & (o.slip[at.clamp(min=0)] == 1), at < 0)
            gets = (at >= 0) & (o.slip[at.clamp(min=0)] > 0)
            mine = w.at.div(w.M, rounding_mode="floor") == w.many
            w.open = w_open & (~w.second | gets[:, None] & mine)
            been = goes(net, w, been, gets & (w.open & w.second).any(1))
    w.open = w_open
    return been


@torch.no_grad()
def goes(net, w, been, who=None):
    """From ``been`` [B, M] on; ``who`` [B]: these alone"""
    B, M = w.open.shape
    been, last, k = been.clone(), torch.full((B,), -1, dtype=torch.long, device=w.of.device), torch.arange(B, device=w.of.device)
    s = on_with(net, net.start(w.asked, w.asked1), w.q, w.qsrc, w.qon, w.q1)
    if been.any():                                              # what it read before, as it was said
        s = on_with(net, s, *in_turn(w, k, torch.where(been, torch.arange(M, device=w.of.device)[None], -1)))
        last = torch.where(been.any(1), torch.where(been, torch.arange(M, device=w.of.device)[None], -1).amax(1), -1)
    going = w.open.any(1) if who is None else who
    for _ in range(M):
        if not going.any():
            break
        to = looks(net, s, w, k, been, last).argmax(1)
        going = going & (to < M)
        been[going, to[going]] = True
        last = torch.where(going, to, last)
        s = on_with(net, s, *in_turn(w, k, torch.where(going[:, None] & (torch.arange(M, device=to.device) == to[:, None]), 0, -1)))
    return been


def read(net, asked, x, src, on, asked1=None, x1=None, turns=2):
    """All of it, ``turns`` times over: the second time it knows what is coming"""
    s = net.start(asked, asked1)
    for _ in range(turns):
        for k in range(x.shape[1]):
            s = net.read(s, x[:, k], src[:, k], on[:, k], None if x1 is None else x1[:, k])
    return s


def reads_facts(net, s, way, know):
    """It reads the links in ``way`` [B, J, 3] as statements, one after the other. ``know``: Known"""
    if way.shape[1] == 0 or not bool((way >= 0).any()):
        return s
    x = told(way, know.says, know.points, net.turn, net.basic)
    for j in range(way.shape[1]):
        if not bool((way[:, j, 0] >= 0).any()):
            continue
        s = net.read(s, x[:, j], torch.full((len(way),), STORED, device=way.device), way[:, j, 0] >= 0)
        if net.walks:
            s = replace(s, trees=s.trees.and_(of_clauses(x[:, j], net.whole(x[:, j]), way[:, j, 0] >= 0, 0, STORED)))
    return s


class Known:
    """What is known of the world, where the net is"""

    def __init__(self, d, near, basic, dev):
        self.kinds, self.points = int(d["links"][:, 1].max()), near.big
        self.links = Links(Facts(d["links"], len(d["senses"])), dev)
        self.says = {k: (torch.from_numpy(v[0]).float().to(dev), *v[1:]) for k, v in statements(near, basic, list(d["senses"]), d["is"]).items()}


def right(net, aim, inner, sources, of, tag) -> dict:
    """What is to be picked for each slot so that ``aim`` [N, SLOTS, 2, K] comes out. ``inner`` [N, SLOTS]: a clause of its own stands there; ``of`` [N] in which talk; ``tag`` [B].
    n, slot: the slots with anything in them [n]; for them ``fits`` [n, 2, sources] where it can be taken from, ``form``, ``answers``, ``smaller``, and ``to`` [n, 2, K] what is left to be taken or made"""
    K = net.basic
    n, slot = torch.nonzero((aim[:, :, 0] ** 2).sum(-1) > THERE, as_tuple=True)
    to, t = aim[n, slot].float().clone(), tag[of[n]]
    tagged = net.tagged[t]
    much = (to[:, 0, K:] @ torch.linalg.pinv(net.tagged[:2]))               # how much of yes and of no is in it
    answers = (t < 2) & (much.gather(1, t.clamp(max=1)[:, None])[:, 0] > 0.8)
    to[:, 0, K:] -= tagged * answers[:, None]
    far, form = torch.cdist(to[:, 0, :K], net.forms).min(1)
    form = torch.where(far < 0.03, form, len(net.forms))
    src = sources[of[n]].float()
    fits = torch.stack([((src[:, 0, :, K:] - to[:, 0, None, K:]) ** 2).sum(-1), ((src[:, 1] - to[:, 1, None]) ** 2).sum(-1)], 1) < 1e-2
    fits[:, 0] &= (form < len(net.forms))[:, None] | (((src[:, 0, :, :K] - to[:, 0, None, :K]) ** 2).sum(-1) < 1e-2)
    return dict(n=n, slot=slot, to=to, fits=fits, form=form, answers=answers, smaller=inner[n, slot] & ~fits[:, 1].any(-1), tag=t)


def apart_from(made, to, bank) -> torch.Tensor:
    """[n] how far what it made is from being nearer to what is right than to all in ``bank``"""
    far = (lambda x, y: (x ** 2).sum(1)[:, None] + (y ** 2).sum(1) - 2 * x @ y.T)
    d = ((made - to) ** 2).sum(1)
    others = far(made, bank).masked_fill(far(to, bank) < 1e-3, 1e4)
    return F.cross_entropy(-SHARP * torch.cat([d[:, None], others], 1), torch.zeros(len(made), dtype=torch.long, device=made.device), reduction="none") + d


def loss_of(net, out, aim, inner, tag, banks, last=None, near=None) -> dict:
    """``out``: Reply of N clauses, ``aim`` [N, SLOTS, 2, K], ``inner`` [N, SLOTS], ``tag`` [B], ``banks``: (meanings, things that hang) to be told apart from; ``last`` [N]: whether no sentence follows -> parts of the loss, each a mean"""
    K, p = net.basic, right(net, aim, inner, out.sources, out.of, tag)
    n, slot, to = p["n"], p["slot"], p["to"]
    want = torch.zeros_like(out.there)
    want[n, slot] = 1.0
    loss = {"there": F.binary_cross_entropy_with_logits(out.there, want, reduction="none").sum(1).mean()}
    if last is not None:
        loss["there"] = loss["there"] + F.binary_cross_entropy_with_logits(out.more, (~last).float())
    loss["smaller"] = F.binary_cross_entropy_with_logits(out.smaller[n, slot], p["smaller"].float())
    k = ~p["smaller"]                                           # what the smaller clause says is practised there
    n, slot, to, fits = n[k], slot[k], to[k], p["fits"][k]
    loss["form"], loss["answers"] = F.cross_entropy(out.form[n, slot], p["form"][k]), F.binary_cross_entropy_with_logits(out.answers[n, slot], p["answers"][k].float())
    if net.walks:
        o = out.trees
        got, thing, (q, obj, lp) = net.fetch(out, n, slot, learn=True)
        if thing.requires_grad:                                 # each thing that it makes is pulled only so hard, however far off it is: a few that lie far out would tear at all that it knows
            thing.register_hook(lambda g, most=PULL / max(1, len(n)): g * (most / g.norm(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(max=1.0))
        part, j = (q >= len(n)).long(), q % max(1, len(n))
        there = torch.zeros(len(n), PARTS, dtype=torch.bool, device=to.device)
        good = torch.zeros_like(q, dtype=torch.bool)
        for i in torch.arange(len(q), device=q.device).split(20000):        # which of the objects are what is right
            d = o.at[obj[i], part[i]].float() - to[j[i], part[i]]
            known = (p["form"][k][j[i]] < len(net.forms)) & (part[i] == 0)
            good[i] = ((d[:, K:] ** 2).sum(1) < 1e-2) & (known | ((d[:, :K] ** 2).sum(1) < 1e-2))
        there[j[good], part[good]] = True
        if good.any():
            best = total(lp[good], q[good], 2 * len(n))
            loss["walk"] = -(best.view(PARTS, len(n)).T * there.float()).sum() / max(1, len(n))
            i = torch.nonzero(there[:, 0])[:, 0]                # the thing as a whole is there: that one, and no more
            if len(i):
                top = torch.full((2 * len(n),), -torch.inf, device=to.device).scatter_reduce(0, q[good], lp.detach()[good].float(), "amax")
                mine = torch.nonzero(good & (lp.detach().float() == top[q]))[:, 0]
                end = torch.zeros(2 * len(n), dtype=torch.long, device=to.device).index_put((q[mine],), obj[mine])[i]
                loss["walk"] = loss["walk"] + F.softplus(net.walk.more(torch.cat([out.mind[n[i]], out.look[0][end]], 1))[:, 0].float()).sum() / len(n)
        sets, many = [], torch.zeros(len(n), dtype=torch.bool, device=to.device)
        k0 = torch.nonzero(~there[:, 0] & ~fits[:, 0].any(-1) & ((to[:, 0, K:] ** 2).sum(1) > 0.1))[:, 0]
        for i, x in zip(k0.tolist(), sums(to[k0, 0], out.of[n[k0]], o, K)):
            if x is not None and len(x) > 1:
                sets.append((i, x))
                many[i] = there[i, 0] = True
        if sets:
            i = torch.tensor([i for i, _x in sets], device=to.device)
            loss["gather"] = net.walk.gathering(o, out.look, out.mind[n[i]], out.of[n[i]], slot[i] * PARTS, [x for _i, x in sets]).sum() / len(n)
        some = fits.any(-1) | there
        goal = torch.cat([fits, there[..., None], ~some[..., None]], -1)
        own = torch.stack([thing, torch.zeros_like(thing)], 1).float()
        mixed = out.blend(n, slot, got.detach(), own.detach()).float()          # this tells what is worth keeping; to walk and to make it learns from what is right there
        k2 = torch.nonzero(~some[:, 1])[:, 0]
        if len(k2):                                             # it was nowhere as a whole: how it is put together
            things = net.things(out, n[k2]).float()
            steps = net.build.steps(to[k2, 1], things, net.turn.float())
            if steps:
                loss["build"] = net.build.loss(out.mind[n[k2]], slot[k2], steps, things).sum() / len(n)
    else:
        some = fits.any(-1)                                     # what lies in one of the sources is taken, else made
        goal = torch.cat([fits, ~some[..., None]], -1)
        mixed, own = out.mixed()[n, slot].float(), out.own[n, slot].float()
    loss["whence"] = -out.whence[n, slot].masked_fill(~goal, -1e4).logsumexp(-1).sum(1).mean()
    made = lambda x, w, v: apart_from(x[w, 0, K:], to[w, 0, K:], banks[0]).sum() + apart_from(x[v, 1], to[v, 1], banks[1]).sum()
    loss["mixed"] = made(mixed, ~many if net.walks else torch.ones_like(some[:, 0]), some[:, 1] if net.walks else torch.ones_like(some[:, 1])) / len(n)                 # how what is worth keeping gets kept
    if near is not None and not net.walks:                      # every word there is, it can make too. Not one that walks: that would put the words into its weights, and they belong in what it reads
        k = torch.nonzero(some[:, 0])[:, 0]
        k = k[near(torch.cat([torch.zeros_like(to[k, 0, :K]), to[k, 0, K:]], 1))[1] < 0.05]
        loss["own, any word"] = 0.5 * apart_from(own[k, 0, K:], to[k, 0, K:], banks[0]).sum() / len(n)
    loss["own"] = (apart_from(own[~some[:, 0], 0, K:], to[~some[:, 0], 0, K:], banks[0]).sum() + (0.0 if net.walks else apart_from(own[~some[:, 1], 1], to[~some[:, 1], 1], banks[1]).sum())) / len(n)
    return loss


def as_right(y, a, near) -> torch.Tensor:
    """[B] whether the sentences ``y`` say what ``a`` say, both [B, SLOTS, 2, K]: the same words in the same places, and nothing else hanging on them"""
    some, want = (y[:, :, 0] ** 2).sum(-1) > THERE, (a[:, :, 0] ** 2).sum(-1) > THERE
    ok = some == want
    b, r = torch.nonzero(some & want, as_tuple=True)
    u, v = y[b, r].float(), a[b, r].float()
    one = ((u[:, 0] - v[:, 0]) ** 2).sum(1) < NEAR
    k = torch.nonzero(~one)[:, 0]
    one[k] = near(u[k, 0])[0] == near(v[k, 0])[0]
    ok[b, r] &= one & (((u[:, 1] - v[:, 1]) ** 2).sum(1) < NEAR + 0.1 * (v[:, 1] ** 2).sum(1))
    return ok.all(1)


def doubting(net, D, s, right_, on, tag, blur) -> tuple:
    """It tries to say the sentence, at times with words of its own making only, and learns to judge that: its own mistakes are what it learns from. -> (the state to practise saying from: some of those who were wrong have read what they said and are to say it better, parts of the loss with how many each is of)"""
    near, B = D.c.space.near, len(on)
    itself = 0.4 if float(torch.rand(())) < 0.5 else 0.0
    with torch.no_grad():
        y, off = net.attempt(net.say(s), s.tag, near, itself)
        ok = as_right(y, right_, near)
        e = torch.randn_like(right_)
        good = right_ + e / e.norm(dim=-1, keepdim=True).clamp(min=1e-6) * blur * torch.rand(B, 1, 1, 1, device=on.device) * (right_ ** 2).sum(-1, keepdim=True).sqrt()
    n, told_ = int(on.sum()), F.one_hot(tag, len(TAGS)).float() * 4
    judged = F.binary_cross_entropy_with_logits(net.sense(s, y, off)[on], ok[on].float())
    fine = F.binary_cross_entropy_with_logits(net.sense(replace(s, judged=told_), good, torch.zeros_like(off))[on], torch.ones(n, device=on.device))
    out = {"sense": (judged + 0.5 * fine, n), "(said right)": (ok[on].float().mean(), n)}
    wrong = on & ~ok
    if wrong.any():
        t = net.read(s, y, torch.full_like(tag, DOUBTED), wrong)
        out["tag, once in doubt"] = (F.cross_entropy(t.judged[wrong], tag[wrong]), int(wrong.sum()))
        take = wrong & (torch.rand(B, device=on.device) < 0.5)
        s = replace(s, mind=torch.where(take[:, None], t.mind, s.mind), kept=torch.where(take[:, None, None, None], t.kept, s.kept), judged=torch.where(take[:, None], t.judged, s.judged))
    return s, out


def all_loss(net, D, ids, mix, s, tag, blur, some) -> dict:
    """Every sentence of the right reply, and every clause within it, said from ``s``; between two sentences the first is read, up to ``blur`` off. ``some`` [m, meanings]: words to be told apart from"""
    every = D.folded(3, ids, mix)[0][:, :, :SLOTS]
    stands, at = D.stands(ids, every.shape[1])
    K, sentences, B = net.basic, D.start[ids, 2], len(ids)
    inner = torch.zeros(B, every.shape[1], SLOTS, dtype=torch.bool, device=ids.device)
    b, c = torch.nonzero(stands >= 0, as_tuple=True)
    inner[b, stands[b, c], at[b, c]] = True
    flat = every.flatten(0, 2)
    things = flat[(flat[:, 0] ** 2).sum(-1) > THERE]
    banks = torch.cat([torch.zeros_like(some[:1]), things[:, 0, K:][:1500], some]), torch.cat([torch.zeros_like(flat[:1, 1]), things[:, 1][(things[:, 1] ** 2).sum(1) > THERE][:1500]])
    parts, count = defaultdict(float), defaultdict(float)
    for k in range(int(sentences.max())):
        on = torch.nonzero(sentences > k)[:, 0]
        thinks = thought(net, every[:, k])
        by = torch.where(thinks, s.tag, tag)                    # what it says is practised with the right tag, what it thinks with the one it has so far
        said_from = s                                           # what comes after is read from here: an attempt that was given up is forgotten
        if net.doubts:
            said_from, led = doubting(net, D, s, every[:, k], sentences > k, tag, blur)
            for name, (v, n) in led.items():
                parts[name], count[name] = parts[name] + v * n, count[name] + n
        r, which = net.say(said_from, by), torch.full((B,), k, device=ids.device)
        r = replace(r, **{f: getattr(r, f)[on] for f in ("of", "mind", "there", "more", "whence", "own", "form", "answers", "smaller")})
        which, first = which[on], True
        while len(r.of):
            for name, v in loss_of(net, r, every[r.of, which], inner[r.of, which], by, banks, sentences[r.of] == k + 1 if first else None, D.c.space.near if net.doubts else None).items():
                name = name if first or name in ("smaller",) else name + " within"
                parts[name], count[name] = parts[name] + v * len(r.of), count[name] + len(r.of)
            row = torch.full((B, every.shape[1]), -1, dtype=torch.long, device=ids.device)
            row[r.of, which] = torch.arange(len(r.of), device=ids.device)
            b, c = torch.nonzero((stands >= 0) & (row.gather(1, stands.clamp(min=0)) >= 0), as_tuple=True)
            if not len(b):
                break
            r, which, first = net.within(r, row[b, stands[b, c]], at[b, c]), c, False
        if k + 1 < int(sentences.max()):
            y = every[:, k]
            e = torch.randn_like(y)
            y = y + e / e.norm(dim=-1, keepdim=True) * blur * torch.rand(B, 1, 1, 1, device=ids.device) * (y ** 2).sum(-1, keepdim=True).sqrt()
            on = sentences > k + 1
            s = net.read(s, y, torch.full_like(ids, SAID), on, judge=thinks & on)
            s = tells(net, s, y, on)
    # it is judged when all that it thinks has been thought
    return {"tag": F.cross_entropy(s.judged, tag), **{k: v / count[k] for k, v in parts.items()}}


def tells(net, s, y, on):
    """What it said or thought is one more sentence to go back to"""
    return s if not net.walks else replace(s, trees=s.trees.and_(of_clauses(y, net.whole(y), on, int(s.trees.when.max()) + 1 if len(s.trees) else 0, SAID)))


def sayable(D, t, mix, words):
    """What there is a word for in the talk ``t``, and who is spoken of. ``words``: (meanings, forms, small words), the same for all talks and never copied"""
    pts, dev = {}, D.code.device
    for p in range(3):
        for x in D.rows[p][D.at[p][t]:D.at[p][t + 1]].tolist():
            if x[5] >= 0 and x[4] >= 0:
                pts.setdefault(x[5], x[4])
    who = torch.tensor(sorted(pts), device=dev, dtype=torch.long)
    at = torch.tensor([pts[w] for w in sorted(pts)], device=dev, dtype=torch.long)
    return Sayable(*words, D.c.space.at[at].float() + D.somebody(who, mix))


def called(x, near, s, whose):
    """[n] a number for each thing by its word, or by who it is. ``whose`` [n]: which of ``s``"""
    out = named(*apart(x, near))
    _w, far, _l = near(x)
    for k in whose.unique().tolist():
        i = torch.nonzero(whose == k)[:, 0]
        if len(s[k].somebody):
            d, w = torch.cdist(x[i].float(), s[k].somebody).min(1)
            out[i] = torch.where(d < far[i], -1000 - w, out[i])
    return out


def thought(net, y):
    """[B] whether the sentence ``y`` [B, SLOTS, 2, K] is a thought"""
    return (y[:, :, 0, net.basic:].float() @ net.thinks).amax(1) > 0.8 * (net.thinks ** 2).sum().clamp(min=1e-3)


@torch.no_grad()
def said(net, D, ids, mix, turns=2, limit=6, hide=False, note=None, know=None, find=False, others=0.0, doubts=None):
    """By itself -> [([B, SLOTS, 2, K], [B] whether it says that at all)] sentence after sentence, each cleaned as the decoder reads it: what is not there is nothing. ``know``: it gets nothing out of storage, and follows the links itself. ``find``: nobody tells it which sentences are needed; ``others``: ``sentences``"""
    drop = None if know is None else torch.ones_like(ids, dtype=torch.bool)
    if find:
        w = sentences(D, ids, mix, others, drop)
        if hasattr(D, "stored") and bool(D.sentences.any()):                                # [talks, sentences] which of them lie in storage; nothing else was put between them
            w.far = D.stored[ids][:, torch.nonzero(D.sentences[ids[0]])[:, 0]]
        been = sought(net, w, D, ids, mix, getattr(D, "doubted", None))
    s, out, going = read(net, *(chosen(w, been) if find else reading(D, ids, mix, hide=hide, drop=drop)), turns=turns), [], torch.ones(len(ids), dtype=torch.bool, device=ids.device)
    if net.walks:
        if not find:
            w = sentences(D, ids, mix, 0.0, drop)
            been = w.need
        s = replace(s, trees=trees(D, ids, mix, w, been & (not hide)))
    if know is not None:
        stand = D.stand[ids]
        if find:
            told = D.told_of(ids, here_of(w, been))
            stand = torch.cat([stand, told if getattr(D, "also", None) is None else D.also(told)], 1)
        way = net.follow.go(s.mind, s.asked[:, :, 0, net.basic:].float(), stand, know.links, know.points)
        meant = getattr(D, "meant", None)                       # another meaning of a word that is asked about -> the one that it is read with: what is told of the one is told of the word
        if meant is not None and way.numel():
            way = torch.stack([meant[way[..., 0].clamp(min=0)].where(way[..., 0] >= 0, way[..., 0]), way[..., 1], meant[way[..., 2].clamp(min=0)].where(way[..., 2] >= 0, way[..., 2])], -1)
        s = reads_facts(net, s, way, know)
    if note is not None:
        note.append(s.tag)
        note.append(None if know is None else way)
        note.append((been, w.need) if find else None)
        note.append(getattr(w, "doubt", None) if find else None)
    for _ in range(limit):
        y, more, s, much, times = net.spoken(s, D.c.space.near, going)
        out.append((y, going))
        if doubts is not None:
            doubts.append((much, times, going))
        going = going & more
        if not going.any():
            break
        s = net.read(s, y, torch.full_like(ids, SAID), going, judge=thought(net, y) & going)
        s = tells(net, s, y, going)
    if note is not None:
        note[0] = s.tag
    return out


@torch.no_grad()
def score(net, D, talks, most=0, size=128, turns=2, hide=False, know=None, find=False, others=0.0, chosen_on=0):
    """``chosen_on``: by so many of the first talks it was chosen which net is best; how it does on the others is told too. -> ({share right, both of a pair, how many slots were right ...}, right [n])"""
    net.eval()
    talks, near, rights, count = talks[:most] if most else talks, D.c.space.near, [], defaultdict(list)
    meant_ = []
    all_ = near.big.float(), near.forms.float(), near.small.float()
    for lo in range(0, len(talks), size):
        ids = torch.arange(lo, min(lo + size, len(talks)), device=D.start.device)
        mix = torch.randperm(CODES, device=ids.device)
        aim, n = D.folded(2, ids, mix)
        note = []
        doubts = []
        aim, got = aim[:, :, :SLOTS], said(net, D, ids, mix, turns, hide=hide, note=note, know=know, find=find, others=others, doubts=doubts)
        if note[2] is not None:                                 # did it go to all that is needed, and to nothing else?
            been, need = note[2]
            count["all that is needed"].append((been | ~need).all(1)[D.fine[ids]])
            count["nothing else"].append((~been | need).all(1)[D.fine[ids]])
        if note[3] is not None:                                 # of what it read, did it doubt the word that was taken wrongly, and none where none was?
            slipped, hit = note[3]
            count["doubts the right word"].append(hit[slipped & D.fine[ids]]), count["has no doubt where it need not"].append(hit[~slipped & D.fine[ids]])
        if note[1] is not None:                                       # did it go where it should, and nowhere if not?
            want, way = D.way[ids], note[1]
            end = (lambda w: torch.where((w[:, :, 0] >= 0).any(1), w[:, :, 2].gather(1, ((w[:, :, 0] >= 0).sum(1) - 1).clamp(min=0)[:, None])[:, 0], -1) if w.shape[1] else torch.full((len(w),), -1, device=w.device))
            some, none = want[:, 0, 0] >= 0, want[:, 0, 0] == -1
            count["fact found"].append((end(way) == end(want))[some])
            count["stays where nothing is needed"].append((end(way) == -1)[none])
        if note and getattr(D, "says", None) is not None:
            tag = tags(D, aim, D.says)
            count["tag"].append((note[0] == tag)[D.fine[ids]])
            for name, t in (("tag, it is so", SO), ("tag, it is not so", NOT_SO), ("tag, unknown", UNKNOWN)):
                count[name].append((note[0] == tag)[D.fine[ids] & (tag == t)])
        ok = D.fine[ids].clone()
        long_ = sum(going.long() for _y, going in got)
        count["sentences"].append((long_ == D.start[ids, 2])[ok])
        ok = ok & (long_ == D.start[ids, 2])
        words = {}
        for k in range(min(aim.shape[1], len(got))):
            here = torch.nonzero(D.start[ids, 2] > k)[:, 0]
            y, a = got[k][0][here], aim[here, k]
            some, want = (y[..., 0, :] ** 2).sum(-1) > THERE, (a[..., 0, :] ** 2).sum(-1) > THERE
            count["which slots"].append((some == want).all(1))
            fits = some == want
            b, r = torch.nonzero(some & want, as_tuple=True)
            for t in here[b].unique().tolist():
                words.setdefault(t, sayable(D, int(ids[t]), mix, all_))
            if len(b):
                w = called(y[b, r, 0], near, words, here[b]) == called(a[b, r, 0], near, words, here[b])
                count["things"].append(w)
                count["clear words"].append(near(y[b, r, 0])[1] < 0.3)          # whatever word it is: does what it says lie on one, or somewhere between?
                fits[b, r] &= w
                near_ = ((y[b, r, 1] - a[b, r, 1]) ** 2).sum(1) < NEAR
                for i in torch.nonzero(~near_ & fits.all(1)[b] & ok[here[b]])[:, 0].tolist():         # read out only where all depends on it: it takes time
                    t = int(here[b[i]])
                    v = (lambda z: same(unfold(z[b[i], r[i], 1].float(), net.turn, words[t])))
                    place = int(ids[t]), k, int(r[i])
                    if place not in D.out:
                        D.out[place] = v(a)
                    near_[i] = v(y) == D.out[place]
                count["what hangs there, at least"].append(near_)
                fits[b, r] &= near_
            ok[here] &= fits.all(1)
        if net.doubts:
            content = torch.stack([(m > 0) | ~g for m, _t, g in doubts]).all(0)
            again = torch.stack([(t > 0) & g for _m, t, g in doubts]).any(0)
            here = D.fine[ids]
            count["content with it when right"].append(content[here & ok]), count["not content when wrong"].append(~content[here & ~ok])
            count["said it again"].append(again[here]), count["right after saying it again"].append(ok[here & again])
        rights.append(ok)
        if note and getattr(D, "says", None) is not None:       # the same may be said in other words: where it is asked whether, yes, no or "nobody told me" is what counts; where it is asked who or what, all of it
            sense = torch.where((tag == SO) | (tag == NOT_SO) | (tag == UNKNOWN), note[0] == tag, ok) & D.fine[ids]
            meant_.append(sense)
    net.train()
    r = torch.cat(rights).cpu().numpy()
    both, by = r[::2] & r[1::2], defaultdict(list)
    for x, i in zip(both, range(0, len(r), 2)):
        by[talks[i][0]].append(x)
    m = torch.cat(meant_).cpu().numpy() if meant_ else r
    return {"right": round(float(r.mean()), 3), "both": round(float(both.mean()), 3), "both, by meaning": round(float((m[::2] & m[1::2]).mean()), 3), **({"both, of those it was not chosen by": round(float(both[chosen_on // 2:].mean()), 3)} if 0 < chosen_on < len(r) else {}), **{k: round(float(torch.cat(v).float().mean()), 3) for k, v in count.items() if sum(map(len, v))},
            **({"by kind": {k: round(float(np.mean(v)), 2) for k, v in sorted(by.items())}} if len(by) > 1 else {})}, r


def clashing(state: dict, now: dict) -> dict:
    """The weights of a net that did not see how things clash: that comes last in all that it is given, and at first weighs nothing; nothing turns anything over (ClauseNet.turned)"""
    out = {k: now[k].float() for k in ("turns_over.weight", "turns_over.bias") if k not in state}
    for k, v in state.items():
        more = len(now[k]) - len(v) if k in ("form.weight", "form.bias", "build.which.weight", "build.which.bias", "build.told.weight", "forms") and k in now else 0
        if more > 0:                                            # small words that it did not know: behind the others, each at first as any of them is; for these two, "none of them" stays the last
            last = 1 if k.startswith(("form.", "build.which.")) else 0
            old = v.float()[:len(v) - last]
            v = torch.cat([old, old[-100:].mean(0, keepdim=True).expand(more, *old.shape[1:]), v.float()[len(v) - last:]])
        more = now[k].shape[1] - v.shape[1] if k in now and v.dim() == 2 and v.shape[0] == now[k].shape[0] else 0
        out[k] = torch.nn.functional.pad(v.float(), (0, more)) if more > 0 else v
    return out


def grown(state: dict, old: dict, now: dict) -> dict:
    """The weights of a net that knew fewer slots (it could not order what stands beside a thing), each where it belongs in the net of today ``now``; what is new is as it is there"""
    S0, S = len(state["there.bias"]), len(now["there.bias"])
    if S0 == S:
        return state
    R, N, W = old["places"], old["narrow"], old["wide"]

    def places(*sizes):                                         # (how many there were, which of them each new one was) one after the other
        old_, new = 0, []
        for old_ids, new_ids in sizes:
            new.append(torch.where(new_ids.flatten() >= 0, new_ids.flatten() + old_, -1))
            old_ += old_ids
        return torch.cat(new)

    def grid(*dims):                                            # each dim: "S" for the slots, or a number that stays
        n0, ids = 1, torch.zeros([], dtype=torch.long)
        for d in dims:
            m0, own = (S0, torch.tensor([*range(S0), *[-1] * (S - S0)])) if d == "S" else (d, torch.arange(d))
            ids = torch.where((ids[..., None] >= 0) & (own >= 0), ids[..., None] * m0 + own, -1)
            n0 *= m0
        return n0, ids
    view = (lambda n: [grid(n, PARTS, N), grid(n, PARTS)])
    near = (lambda a, b: [grid(PARTS, a, b)] * 2)
    asks_kept = near("S", "S") + near("S", R)
    goes = [grid("S"), grid("S"), grid(1), grid(1)]
    ins = {"take_in.0": places(*view("S"), *view("S"), *view(R), *asks_kept, grid(32)), "think.0": places(grid(W), *view(R), *view("S"), *near("S", R)), "judge.0": places(*asks_kept, grid(2 * W + len(TAGS))),
           "follow.worth.0": places(grid(128 + 32 + 64), *goes, *goes, grid(1)), "follow.stop.0": places(grid(128 + 32), *goes, grid(1))}

    def ends(a, b, *cols):                                      # [a, b, columns] as one row of numbers
        width, ids = 0, []
        for n, i in map(grid, cols):
            ids.append(torch.where(i >= 0, i + width, -1))
            width += n
        n0, rows = grid(a, b)
        c = torch.cat(ids)
        return torch.where((rows.flatten()[:, None] >= 0) & (c >= 0), rows.flatten()[:, None] * width + c, -1).flatten()
    outs = {"keep": ends(R, PARTS, 1, "S", 1), "choose": ends("S", PARTS, R, "S", 3), "there": ends("S", 1, 1), "own": ends("S", PARTS, 64), "link": ends("S", 1, R, "S", S0, 1), "answers": ends("S", 1, 1), "smaller": ends("S", 1, 1)}
    out = {}
    for k, v in state.items():
        name, _dot, kind = k.rpartition(".")
        new = now[k].clone().float()
        if name in ins and kind == "weight":
            i = ins[name]
            assert len(i) == new.shape[1] and int(i.max()) == v.shape[1] - 1, k
            new[:, i >= 0], new[:, i < 0] = v[:, i[i >= 0]].float(), 0.0
        elif name in outs:
            i = outs[name]
            assert len(i) == new.shape[0] and int(i.max()) == v.shape[0] - 1, k
            new[i >= 0] = v[i[i >= 0]].float()
            if name in ("keep", "choose", "there", "smaller"):  # so that nothing of what it can do is disturbed before it has learned the new
                new[i < 0] = 0.0 if kind == "weight" else -4.0
        elif name == "slot":
            new[:S0] = v.float()
        else:
            new = v
        out[k] = new
    return out


def fetches(x, net):
    """The weights that say where a thing is taken from, with one more such place before its own"""
    T = net.places + SLOTS + 3
    x = x.view(SLOTS, PARTS, T, -1)
    return torch.cat([x[:, :, :-1], torch.zeros_like(x[:, :, :1]) if x.shape[-1] > 1 else x[:, :, :-1].mean(2, keepdim=True), x[:, :, -1:]], 2).flatten(0, 2).squeeze(-1)


def here_of(w, take):
    """[B, M] which sentences of its own talk ``take`` (``sentences``) are"""
    here = torch.zeros(len(take), (2 * w.many + 1) * w.M, dtype=torch.bool, device=take.device).scatter_(1, w.at, take & w.open)
    return here[:, w.many * w.M:(w.many + 1) * w.M]


def stands(D, ids, k, here=None):
    """[len(k), P] the meanings of the questions of the talks ``ids[k]``, as they are asked this time"""
    s, told = D.stand[ids[k]], None if here is None else D.told_of(ids[k], here[k])
    if D.trade is None:
        return s if told is None else torch.cat([s, told], 1)
    b = k[:, None].expand_as(s).flatten()
    s, (on, which) = D.other(b, ids[b], s.flatten()).view(s.shape), D.drilled(ids)
    if told is not None:                                        # and all that is told of in what it read
        b = k[:, None].expand_as(told).flatten()
        s = torch.cat([s, D.other(b, ids[b], told.flatten(), 1).view(told.shape)], 1)
    if D.pairs is None:
        return s
    return torch.cat([s, torch.where(on[k, None], D.drills[which[k], 2:2 + MEANINGS], -1)], 1)          # and what else the word can mean


def begun(near, says, space, path="", wide=384, kinds=0, chooses=False, doubts=False, walks=False, wonders=False):
    """A new net that knows where the forms, the small words, yes and no lie; or the one at ``path``, whatever it has not learned yet as new"""
    d = torch.load(path, map_location="cpu", weights_only=True) if path else {"config": {"dims": space.at.shape[1], "wide": wide}, "state": {}}
    words = torch.cat([near.forms, near.small]).float()
    net = ClauseNet(**{**d["config"], "basic": space.basic, "words": len(words), "chooses": chooses, "doubts": doubts, "walks": walks})
    if kinds:
        net.follow = Follow(space.at.shape[1], space.basic, kinds, net.wide)
        net.seek = Seek(net.wide, net.config["narrow"], net.places)
        if wonders:
            net.doubt = Doubt(net.wide, space.at.shape[1])
    if d["state"]:
        d["state"] = clashing(grown(d["state"], net.config, net.state_dict()), net.state_dict())
        if walks and not d["config"].get("walks"):              # one more place to take things from; at first it goes there as little as anywhere
            d["state"] |= {k: fetches(d["state"][k].float(), net) for k in ("choose.weight", "choose.bias")}
            d["state"] = {k: v for k, v in d["state"].items() if not k.startswith("link.")}
    lacks = net.load_state_dict({k: v.float() for k, v in d["state"].items()}, strict=False)
    assert not lacks.unexpected_keys, lacks
    net.forms.copy_(words)
    net.tagged[:2] = near.big[says[:2]].float().cpu()
    if doubts:                                                  # a net of before goes on as it was
        net.reach.copy_(near.size.max().sqrt().cpu())
    if len(says) > 3:
        net.thinks.copy_(near.big[says[3]].float().cpu())
    return net


def load(path, dev="cpu"):
    d = torch.load(path, map_location=dev, weights_only=True)
    net = ClauseNet(**d["config"])
    if "follow" in d:
        net.follow = Follow(**d["follow"])
    if "seek" in d:
        net.seek = Seek(**d["seek"])
    if "doubt" in d:
        net.doubt = Doubt(**d["doubt"])
    lacks = net.load_state_dict({k: v.float() for k, v in clashing(grown(d["state"], net.config, net.state_dict()), net.state_dict()).items()}, strict=False)
    assert not lacks.unexpected_keys and set(lacks.missing_keys) <= {"thinks", "reach"}, lacks          # those before could not think
    net = net.to(dev)
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack"), ap.add_argument("--out", default="runs/clause"), ap.add_argument("--minutes", type=float, default=20), ap.add_argument("--updates", type=int, default=0), ap.add_argument("--few", type=int, default=0), ap.add_argument("--first-few", type=int, default=0, help="only so many of --pack: to make ready the packs beside it apart (--join), where there is little memory"), ap.add_argument("--join", nargs=2, default=[], help="two files made by --prepare from the same --pack -> --prepare FILE"), ap.add_argument("--also", nargs="*", default=[], help="more packs of talks to practise on"), ap.add_argument("--examined", nargs="*", default=[], help="and packs whose exams count too"), ap.add_argument("--prepare", default="", help="only writes all of it, ready to train on, to FILE; that is a pack too"), ap.add_argument("--facts", default="", help="links to follow (scripts/build_facts.py); only with --prepare"), ap.add_argument("--begin", default="", help="a net to go on from")
    ap.add_argument("--wide", type=int, default=384), ap.add_argument("--batch", type=int, default=192), ap.add_argument("--lr", type=float, default=1e-3), ap.add_argument("--slow", type=float, default=0.3, help="how fast what it could do before changes, beside what is new, if it learns to walk now"), ap.add_argument("--turns", type=int, default=2, help="how many times it reads all")
    ap.add_argument("--others", type=float, default=0.0, help="how many of the words that nothing hangs on are others each time, any noun there is")
    ap.add_argument("--chooses", action="store_true", help="what it keeps is one thing and never a blend; it is asked of it more and more over the first third")
    ap.add_argument("--doubts", action="store_true", help="it learns to judge what it is about to say and to say it again, and to make every word itself")
    ap.add_argument("--walks", action="store_true", help="while it speaks it goes back into the trees of what it read, and builds on them")
    ap.add_argument("--fresh", type=int, default=0, help="so many kinds, the last before the puzzles, are new to it")
    ap.add_argument("--fresh-share", type=float, default=2.5, help="and come so much oftener than their number of talks says")
    ap.add_argument("--wonders", action="store_true", help="it learns to doubt a word of what it read, and to ask for the other ways to take it")
    ap.add_argument("--room", type=float, default=0, help="how much is worked through at once, in clauses of all talks of a batch: what is more is taken in pieces")
    ap.add_argument("--clutter", type=float, default=0.5, help="how many talks have sentences of other talks in them")
    ap.add_argument("--share", type=float, default=0.35, help="puzzles among the talks"), ap.add_argument("--more", type=float, default=0.0, help="how often a statement comes too that is not needed"), ap.add_argument("--blur", type=float, default=0.2, help="how far off its own first sentence may be when it says the second")
    ap.add_argument("--every", type=float, default=3), ap.add_argument("--exam", type=int, default=280), ap.add_argument("--watch", nargs="*", default=[], help="while it trains only the exams that begin like one of these, and without saying anything again; their mean says which net is best"), ap.add_argument("--ending", type=int, default=0, help="so many talks of each exam at the end, and only with nothing given; 0: all, and with help too"), ap.add_argument("--patience", type=int, default=4), ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out, dev, t0 = Path(a.out), torch.device(a.device), time.time()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    if a.join:
        one, two = (pickle.load(gzip.open(f, "rb")) for f in a.join)
        assert all(np.array_equal(x, y) for x, y in zip(one["words"], two["words"])) and one["says"] == two["says"]
        one["courses"][-1:-1] = two["courses"][1:-1]
        with gzip.open(a.prepare, "wb", compresslevel=3) as f:
            pickle.dump(one, f, protocol=4)
        return
    pack = pickle.load(gzip.open(a.pack, "rb"))
    if "courses" in pack:
        courses = ready(pack, dev)
    else:                                                       # talks, more talks, puzzles
        beside = pack.pop("beside")
        courses = [Talks(pack, dev, None, a.few or a.first_few)]
        for f in [*a.also, *a.examined]:
            also = pickle.load(gzip.open(f, "rb"))
            also["tests"] = {f"{Path(f).name.split('.')[0]}, {k}": v for k, v in also["tests"].items()} if f in a.examined else {}
            courses.append(Talks(also, dev, courses[0].c.space.near, a.few))
        courses.append(Talks(beside, dev, courses[0].c.space.near, a.few or a.first_few))
    senses = list(pack["plain"]["words"]["senses"]) if "plain" in pack else None
    says = pack["says"] if "says" in pack else [senses.index(x) for x in (*SAYS, THINKS)]
    if a.prepare:
        return prepared(courses, a.prepare, says, senses, np.load(a.facts) if a.facts else None)
    know = Known(pack["facts"], courses[0].c.space.near, courses[0].c.space.basic, dev) if pack.get("facts") else None
    facts = pack.get("facts")
    del pack
    for T in courses:                                           # the meanings by which the right tag is read off a right reply
        for D in (T.train, *(D for D, _t in T.tests.values())):
            D.says = courses[0].c.space.near.big[says[:3]].float()
            if hasattr(D, "free"):                              # "yes" and "no" are nouns too, and what is right hangs on nothing more than on them
                D.free &= torch.cdist(courses[0].c.space.near.big[says].float(), courses[0].c.space.near.big.float()).amin(0) > 0.3
    for T in courses:                                           # how many clauses the longest way through each talk has
        D = T.train
        D.much = D.start[:, 0].float() + torch.stack([torch.bincount(r[:, 0].long(), minlength=len(D.start)).float() for r in D.rows[1:3]]).sum(0) / 3
    for T in courses[:-1]:                                      # how many talks have a word that was taken wrongly: those come more often, as there are few
        D = T.train
        if hasattr(D, "slip"):
            D.slips = len(torch.cat([r[x == 1, 0] for r, x in zip(D.rows, D.slip)]).unique()) / len(T.order)
    often = [min(len(T.order), ENOUGH) * (1 + 10 * getattr(T.train, "slips", 0.0)) for T in courses[:-1]]             # of a kind that has more talks than this each comes more seldom, and not the kind oftener
    talks_of = torch.tensor([x * (a.fresh_share if k >= len(often) - a.fresh else 1.0) for k, x in enumerate(often)])
    print("one in so many of its talks is taken wrongly somewhere, and how often it comes:", [(round(getattr(T.train, "slips", 0.0), 2), round(float(x), 3)) for T, x in zip(courses, talks_of / talks_of.sum())], flush=True)
    near, big = courses[0].c.space.near, courses[0].c.space.near.big
    net = begun(near, says, courses[0].c.space, a.begin, a.wide, know.kinds if know else 0, a.chooses, a.doubts, a.walks, a.wonders).to(dev)
    print(f"clause net: {sum(p.numel() for p in net.parameters())} weights; {[len(c.order) for c in courses]} talks and puzzles; ready after {time.time() - t0:.0f}s", flush=True)
    if a.others and know:
        table = drills(Facts(facts["links"], len(facts["senses"])), list(facts["senses"])).to(dev)
        for T in courses[:-1]:
            D = T.train
            tag = torch.cat([tags(D, D.folded(2, i, torch.arange(CODES, device=dev))[0][:, :, :SLOTS], D.says) for i in torch.arange(len(D.fine), device=dev).split(512)])
            kinds_asked(D, tag)
            D.drills = table
            D.asking = torch.nonzero((D.pairs >= 0).any(1) | (D.told >= 0))[:, 0]
            D.way = F.pad(D.way, (0, 0, 0, LONG - D.way.shape[1]), value=-1)
        print("asked whether one is a kind of the other:", [int((T.train.pairs >= 0).any(1).sum()) for T in courses[:-1]], "and of what was told:", [int((T.train.told >= 0).sum()) for T in courses[:-1]], flush=True)
    young = [p for k, p in net.named_parameters() if a.begin and a.walks and k.startswith(("walk.", "build.", "start_from", "doubt.", "turns_over"))]
    was = {id(p) for p in young}
    groups = [(g, much) for g, much in (([p for p in net.parameters() if id(p) not in was], a.slow if young else 1.0), (young, 1.0)) if g]         # what it can do already changes more slowly than what is new to it
    opt = torch.optim.AdamW([{"params": g, "much": much} for g, much in groups], lr=a.lr, betas=(0.9, 0.98), weight_decay=0.02)
    live = [p.detach() for p in net.parameters()]
    calm, chance = [p.clone() for p in live], torch.Generator().manual_seed(0)
    n = since = worse = 0
    ahead = 0.0                                                 # what was skipped of its time
    best, tot, met, last, t0, done = -1.0, defaultdict(float), defaultdict(int), time.time(), time.time(), 0.0

    def exam(most, all_=False):
        """How it does with nothing given but what was said; the first of these says when to stop. ``all_``: and with help"""
        out, ask = {}, (lambda D, talks, **k: score(net, D, talks, most, turns=a.turns, chosen_on=a.exam, **k)[0])
        tests = [(k, D, talks, know if c is not courses[-1] else None) for c in courses for k, (D, talks) in c.tests.items() if all_ or not a.watch or any(k.startswith(w) for w in a.watch)]
        if know:
            out |= {k + ", finding all itself": ask(D, talks, know=facts, find=True) for k, D, talks, facts in tests}
            out |= {k + ", finding all itself among more": ask(D, talks, know=facts, find=True, others=1.0) for k, D, talks, facts in tests[:2] if hasattr(D, "far") and not a.watch}
        if all_ and not a.ending or not know:
            out |= {k: ask(D, talks) for k, D, talks, _facts in tests}
        return out
    def practise(D, ids, mix):
        """-> the parts of the loss"""
        D.others_for(len(ids) if a.others else 0, a.others)
        tag, way = tags(D, D.folded(2, ids, mix)[0][:, :, :SLOTS], D.says), D.way[ids] if know and hasattr(D, "way") else None
        find = None if way is None else (way[:, 0, 0] >= 0) & (torch.rand(len(ids), device=dev) < 0.6)           # these get what they need along the links
        led, given, w, off = {}, way, None, None
        if find is not None:
            on, which = D.drilled(ids)
            if on.any():
                way = torch.where(on[:, None, None], D.drills[which, 2 + MEANINGS:2 + MEANINGS + 3 * LONG].view(-1, LONG, 3), way)
                given, find = way.clone(), find | on
                given[on, 0, 0] = D.drills[which[on], 0]        # whichever of its meanings it was found by, it is told of the word
                off = D.drills[which, 2 + MEANINGS + 3 * LONG:].view(-1, ASTRAY, 3)
                off = torch.where((on & (torch.rand(len(ids), device=dev) < 0.4))[:, None, None], off, -1)
                seen = torch.where(off >= 0, off, -1)           # and where it went before it turned back is read as well
                seen[:, 0, 0] = torch.where(off[:, 0, 0] >= 0, D.drills[which, 0], -1)
                given = torch.cat([seen, given], 1)
        if know:
            w = sentences(D, ids, mix, torch.rand(len(ids), device=dev) * (torch.rand(len(ids), device=dev) < a.clutter), find)
            k = torch.nonzero(w.open.any(1) & (torch.rand(len(ids), device=dev) < 0.6))[:, 0]
            if len(k):
                led["seek"], hit = seeking(net, w, k)
                tot["(right sentence)"], met["(right sentence)"] = tot["(right sentence)"] + hit, met["(right sentence)"] + 1
            slips = D.slips > 0 if hasattr(D, "slips") else False
            if hasattr(net, "doubt") and (slips or float(torch.rand(())) < 0.1):                # where nothing was ever taken wrongly there is little to learn but never to doubt
                l, hit, some = wondering(net, D, ids, mix, w)
                led["doubt"] = (l[some].mean() if some.any() else 0.0) + (l[~some].mean() if (~some).any() else 0.0)            # few sentences are taken wrongly: both count alike
                for name, x in (("(doubts rightly)", hit[some]), ("(has no doubt)", hit[~some])):
                    if len(x):
                        tot[name], met[name] = tot[name] + x.float().mean(), met[name] + 1
            # what it reads is what is needed, and at times something that it should not have gone to
            take = w.need | w.open & (torch.rand(w.open.shape, device=dev) < 0.3) & (torch.rand(len(ids), 1, device=dev) < 0.25)
            s = read(net, *chosen(w, take), turns=a.turns)
            if net.walks:
                s = replace(s, trees=trees(D, ids, mix, w, take))
        else:
            s = read(net, *reading(D, ids, mix, a.more, drop=find), turns=a.turns)
        if find is not None:
            k = torch.nonzero(find | (way[:, 0, 0] == -1))[:, 0]
        if find is not None and len(k):
            led["follow"], hit = net.follow.loss(s.mind[k], s.asked[k, :, 0, net.basic:].float(), stands(D, ids, k, None if w is None else here_of(w, take)), way[k], know.links, know.points, astray=None if off is None else off[k])
            tot["(right link)"], met["(right link)"] = tot["(right link)"] + hit, met["(right link)"] + 1
        if find is not None:
            s = reads_facts(net, s, torch.where(find[:, None, None], given, -1), know)
        parts = {**led,         # what it says is practised with the right tag: to judge and to say it are learned apart
                 **all_loss(net, D, ids, mix, s, tag, a.blur, big[torch.randint(len(big), (2048,), device=dev)].float())}
        return parts

    while done < 1:
        done = ahead + max((time.time() - t0) / 60 / a.minutes, n / a.updates if a.updates else 0)
        net.sure = min(1.0, 3 * done)
        T = courses[-1] if float(torch.rand((), generator=chance)) < a.share else courses[int(torch.multinomial(talks_of, 1, generator=chance))]
        if n < len(courses):                                    # the longest talks of every course come first: if they are too much, that is seen at once
            T = courses[n]
        ids, mix, D = T.some(a.batch) if n >= len(courses) else T.order[T.train.much[T.order].argsort(descending=True)[:a.batch]], torch.randperm(CODES, device=dev), T.train
        if D.pairs is not None and len(D.asking):               # there are few of these talks, and with what is known of the world as many as one likes
            few = len(ids) // 10
            ids[:few] = D.asking[torch.randint(len(D.asking), (few,), device=dev)]
        opt.zero_grad(set_to_none=True)
        pieces = ids.split(max(1, int(len(ids) / max(1.0, float(D.much[ids].max()) * len(ids) / a.room))) if a.room else len(ids))
        for part in pieces:                                     # long talks are taken in pieces: what is learned from them is the same
            parts = practise(D, part, mix)
            (sum(parts.values()) * len(part) / len(ids)).backward()
            for k, v in parts.items():
                tot[k], met[k] = tot[k] + v.detach(), met[k] + 1
        D.others_for(0)
        for x in opt.param_groups:
            x["lr"] = x["much"] * a.lr * min(1.0, (n + 1) / 300) * max(0.03, 1 - done)
        pull = torch.stack([torch.nn.utils.clip_grad_norm_(g, 1.0) for g, _much in groups])
        if torch.isfinite(pull).all():
            opt.step()
        tot["(pull)"], met["(pull)"] = tot["(pull)"] + pull[0].detach(), met["(pull)"] + 1
        torch._foreach_lerp_(calm, live, max(1e-3, 1 / (n + 2)))
        since, n = since + 1, n + 1
        if done >= 1 or (time.time() - last) / 60 >= a.every:
            keep, paused = [p.clone() for p in live], time.time()
            torch._foreach_copy_(live, calm)
            net.doubts = a.doubts and not a.watch
            got = exam(a.exam)
            net.doubts = a.doubts
            first = float(np.mean([x["both"] for x in got.values()])) if a.watch else next(iter(got.values()))["both"]
            worse = 0 if first > best + 0.002 else worse + (first > 0)
            now = {"config": net.config, **({"follow": net.follow.config, "seek": net.seek.config} if know else {}), **({"doubt": net.doubt.config} if hasattr(net, "doubt") else {}), "state": {k: v.half().cpu() for k, v in net.state_dict().items()}, "score": got}
            torch.save(now, out / "last.pt")                    # one exam of a few talks says which is best: where that is a matter of luck, the last can be looked at too
            if first >= best:
                best = first
                torch.save(now, out / "best.pt")
            print(f"update {n} {(paused - t0) / 60:.1f} min {torch.cuda.max_memory_allocated() / 1e9 if dev.type == 'cuda' else 0:.1f} GB {' '.join(f'{k} {float(v) / met[k]:.3f}' for k, v in tot.items())} {json.dumps(got)}", flush=True)
            torch._foreach_copy_(live, keep)
            tot, met, since, last = defaultdict(float), defaultdict(int), 0, time.time()
            t0 += time.time() - paused
            if worse >= a.patience and done < CALM:             # no better at this pace: on to where it learns in small steps, which is where it gets surer
                ahead, worse = ahead + CALM - done, 0
                print(f"no better at this pace: on to the last {1 - CALM:.0%}", flush=True)
            elif worse >= a.patience:
                print("no better any more", flush=True)
                break
    net = load(out / "best.pt", dev)
    if a.minutes <= 1 and a.watch:
        return
    most = a.exam if a.minutes <= 1 else a.ending                      # a trial shows that it runs: all the talks would take longer than the trial
    end = {"with nothing given (finding all itself), and with what is needed given": exam(most, True)}
    if a.ending:
        json.dump(end, open(out / "score.json", "w"), indent=1)
        return print("end", json.dumps(end), flush=True)
    end["the question alone"] = {k: score(net, D, talks, most, turns=a.turns, hide=True)[0] for c in courses[:1] for k, (D, talks) in c.tests.items()}
    c = courses[0]                                              # talks it practised: does it know them, and only them?
    end["on talks it practised"] = score(net, c.train, c.practised, most, turns=a.turns)[0]
    json.dump(end, open(out / "score.json", "w"), indent=1)
    print("end", json.dumps(end), flush=True)


if __name__ == "__main__":
    main()
