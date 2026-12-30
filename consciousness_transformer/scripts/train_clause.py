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
from naomi.clause import NOT_SO, OTHER, SLOTS, SO, TAGS, UNKNOWN, ClauseNet
from naomi.facts import Facts
from naomi.folding import Sayable, same, unfold
from naomi.follow import Follow, Links, told
from naomi.maker import Meanings
from naomi.objects import apart, named
from naomi.thinker import SAID, STORED
from naomi.words_near import Near
from train_maker import SHARP
from train_rethink import Lessons
from ways import statements, ways, word_of

NEAR = 0.02                     # so near to what is right, nothing else can be read out of it
THERE = 1e-6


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
    if facts is not None:                                       # which links lead to what a reply needs
        big = near.big[says].float()
        plain = set(says) | {senses.index(x) for x in ("antonym.n.01", "state.v.01", "merely.r.01")}
        for T in courses[:-1]:                                  # the puzzles need none
            word = word_of(T.train)
            for D in (T.train, *(D for D, _t in T.tests.values())):
                tag = torch.cat([tags(D, D.folded(2, i, torch.arange(CODES))[0][:, 0, :SLOTS], big) for i in torch.arange(len(D.fine)).split(512)])
                D.stand, D.way = ways(D, Facts(facts["links"], len(senses)), tag, plain, word)
        x = courses[0].train.rows[1]
        is_ = n(courses[0].c.space.at[x[(x[:, 8] == STORED) & (x[:, 2] == 0)][0, 4]])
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


SAYS = "yes.n.01", "no.a.01", "know.v.01"                      # meanings by which a right reply shows which tag was right


def tags(D, aim, words):
    """[B] the tag that is right, from the right reply's first sentence ``aim`` [B, SLOTS, 2, K]. ``words`` [3, meanings]: SAYS. Knowing is the main thing said only where it is not known"""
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
        s = net.read(s, x[:, j], torch.full((len(way),), STORED, device=way.device), way[:, j, 0] >= 0)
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


def loss_of(net, out, aim, inner, tag, banks, last=None) -> dict:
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
    some = fits.any(-1)                                         # what lies in one of the sources is taken, else made
    goal = torch.cat([fits, ~some[..., None]], -1)
    loss["whence"] = -out.whence[n, slot].masked_fill(~goal, -1e4).logsumexp(-1).sum(1).mean()
    mixed, own = out.mixed()[n, slot].float(), out.own[n, slot].float()
    made = lambda x, w: apart_from(x[w, 0, K:], to[w, 0, K:], banks[0]).sum() + apart_from(x[w, 1], to[w, 1], banks[1]).sum()
    every = torch.ones_like(some[:, 0])
    loss["mixed"] = made(mixed, every) / len(n)                 # how what is worth keeping gets kept
    loss["own"] = (apart_from(own[~some[:, 0], 0, K:], to[~some[:, 0], 0, K:], banks[0]).sum() + apart_from(own[~some[:, 1], 1], to[~some[:, 1], 1], banks[1]).sum()) / len(n)
    return loss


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
        r, which = net.say(s, tag), torch.full((B,), k, device=ids.device)
        r = replace(r, **{f: getattr(r, f)[on] for f in ("of", "mind", "there", "more", "whence", "own", "form", "answers", "smaller")})
        which, first = which[on], True
        while len(r.of):
            for name, v in loss_of(net, r, every[r.of, which], inner[r.of, which], tag, banks, sentences[r.of] == k + 1 if first else None).items():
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
            s = net.read(s, y, torch.full_like(ids, SAID), sentences > k + 1, judge=False)
    return {k: v / count[k] for k, v in parts.items()}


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


@torch.no_grad()
def said(net, D, ids, mix, turns=2, limit=6, hide=False, note=None, know=None):
    """By itself -> [([B, SLOTS, 2, K], [B] whether it says that at all)] sentence after sentence, each cleaned as the decoder reads it: what is not there is nothing. ``know``: it gets nothing out of storage, and follows the links itself"""
    s, out, going = read(net, *reading(D, ids, mix, hide=hide, drop=None if know is None else torch.ones_like(ids, dtype=torch.bool)), turns=turns), [], torch.ones(len(ids), dtype=torch.bool, device=ids.device)
    if know is not None:
        way = net.follow.go(s.mind, s.asked[:, :, 0, net.basic:].float(), D.stand[ids], know.links, know.points)
        s = reads_facts(net, s, way, know)
    if note is not None:
        note.append(s.tag)
        if know is not None:
            note.append(way)
    for _ in range(limit):
        r = net.say(s)
        y = net.picked(r, s.tag)
        out.append((y, going))
        going = going & (r.more > 0)
        if not going.any():
            break
        s = net.read(s, y, torch.full_like(ids, SAID), going, judge=False)
    return out


@torch.no_grad()
def score(net, D, talks, most=0, size=128, turns=2, hide=False, know=None):
    """-> ({share right, both of a pair, how many slots were right ...}, right [n])"""
    net.eval()
    talks, near, rights, count = talks[:most] if most else talks, D.c.space.near, [], defaultdict(list)
    all_ = near.big.float(), near.forms.float(), near.small.float()
    for lo in range(0, len(talks), size):
        ids = torch.arange(lo, min(lo + size, len(talks)), device=D.start.device)
        mix = torch.randperm(CODES, device=ids.device)
        aim, n = D.folded(2, ids, mix)
        note = []
        aim, got = aim[:, :, :SLOTS], said(net, D, ids, mix, turns, hide=hide, note=note, know=know)
        if len(note) > 1:                                       # did it go where it should, and nowhere if not?
            want, way = D.way[ids], note[1]
            end = (lambda w: torch.where((w[:, :, 0] >= 0).any(1), w[:, :, 2].gather(1, ((w[:, :, 0] >= 0).sum(1) - 1).clamp(min=0)[:, None])[:, 0], -1) if w.shape[1] else torch.full((len(w),), -1, device=w.device))
            some, none = want[:, 0, 0] >= 0, want[:, 0, 0] == -1
            count["fact found"].append((end(way) == end(want))[some])
            count["stays where nothing is needed"].append((end(way) == -1)[none])
        if note and getattr(D, "says", None) is not None:
            tag = tags(D, aim[:, 0], D.says)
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
        rights.append(ok)
    net.train()
    r = torch.cat(rights).cpu().numpy()
    both, by = r[::2] & r[1::2], defaultdict(list)
    for x, i in zip(both, range(0, len(r), 2)):
        by[talks[i][0]].append(x)
    return {"right": round(float(r.mean()), 3), "both": round(float(both.mean()), 3), **{k: round(float(torch.cat(v).float().mean()), 3) for k, v in count.items() if sum(map(len, v))},
            **({"by kind": {k: round(float(np.mean(v)), 2) for k, v in sorted(by.items())}} if len(by) > 1 else {})}, r


def begun(near, says, space, path="", wide=384, kinds=0):
    """A new net that knows where the forms, the small words, yes and no lie; or the one at ``path``, whatever it has not learned yet as new"""
    d = torch.load(path, map_location="cpu", weights_only=True) if path else {"config": {"dims": space.at.shape[1], "wide": wide}, "state": {}}
    words = torch.cat([near.forms, near.small]).float()
    net = ClauseNet(**{**d["config"], "basic": space.basic, "words": len(words)})
    if kinds:
        net.follow = Follow(space.at.shape[1], space.basic, kinds, net.wide)
    lacks = net.load_state_dict({k: v.float() for k, v in d["state"].items()}, strict=False)
    assert not lacks.unexpected_keys, lacks
    net.forms.copy_(words)
    net.tagged[:2] = near.big[says[:2]].float().cpu()
    return net


def load(path, dev="cpu"):
    d = torch.load(path, map_location=dev, weights_only=True)
    net = ClauseNet(**d["config"])
    if "follow" in d:
        net.follow = Follow(**d["follow"])
    net = net.to(dev)
    net.load_state_dict({k: v.float() for k, v in d["state"].items()})
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack"), ap.add_argument("--out", default="runs/clause"), ap.add_argument("--minutes", type=float, default=20), ap.add_argument("--updates", type=int, default=0), ap.add_argument("--few", type=int, default=0), ap.add_argument("--also", nargs="*", default=[], help="more packs of talks to practise on"), ap.add_argument("--prepare", default="", help="only writes all of it, ready to train on, to FILE; that is a pack too"), ap.add_argument("--facts", default="", help="links to follow (scripts/build_facts.py); only with --prepare"), ap.add_argument("--begin", default="", help="a net to go on from")
    ap.add_argument("--wide", type=int, default=384), ap.add_argument("--batch", type=int, default=192), ap.add_argument("--lr", type=float, default=1e-3), ap.add_argument("--turns", type=int, default=2, help="how many times it reads all")
    ap.add_argument("--share", type=float, default=0.35, help="puzzles among the talks"), ap.add_argument("--more", type=float, default=0.0, help="how often a statement comes too that is not needed"), ap.add_argument("--blur", type=float, default=0.2, help="how far off its own first sentence may be when it says the second")
    ap.add_argument("--every", type=float, default=3), ap.add_argument("--exam", type=int, default=280), ap.add_argument("--patience", type=int, default=4), ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out, dev, t0 = Path(a.out), torch.device(a.device), time.time()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    pack = pickle.load(gzip.open(a.pack, "rb"))
    if "courses" in pack:
        courses = ready(pack, dev)
    else:                                                       # talks, more talks, puzzles
        beside = pack.pop("beside")
        courses = [Talks(pack, dev, None, a.few)]
        for f in a.also:
            also = pickle.load(gzip.open(f, "rb"))
            also["tests"] = {}
            courses.append(Talks(also, dev, courses[0].c.space.near, a.few))
        courses.append(Talks(beside, dev, courses[0].c.space.near, a.few))
    senses = list(pack["plain"]["words"]["senses"]) if "plain" in pack else None
    says = pack["says"] if "says" in pack else [senses.index(x) for x in SAYS]
    if a.prepare:
        return prepared(courses, a.prepare, says, senses, np.load(a.facts) if a.facts else None)
    know = Known(pack["facts"], courses[0].c.space.near, courses[0].c.space.basic, dev) if pack.get("facts") else None
    del pack
    for T in courses:                                           # the meanings by which the right tag is read off a right reply
        for D in (T.train, *(D for D, _t in T.tests.values())):
            D.says = courses[0].c.space.near.big[says].float()
    talks_of = torch.tensor([float(len(T.order)) for T in courses[:-1]])
    near, big = courses[0].c.space.near, courses[0].c.space.near.big
    net = begun(near, says, courses[0].c.space, a.begin, a.wide, know.kinds if know else 0).to(dev)
    print(f"clause net: {sum(p.numel() for p in net.parameters())} weights; {[len(c.order) for c in courses]} talks and puzzles; ready after {time.time() - t0:.0f}s", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.02)
    live = [p.detach() for p in net.parameters()]
    calm, chance = [p.clone() for p in live], torch.Generator().manual_seed(0)
    n = since = worse = 0
    best, tot, met, last, t0, done = -1.0, defaultdict(float), defaultdict(int), time.time(), time.time(), 0.0

    def exam(most):
        out = {k: score(net, D, talks, most, turns=a.turns)[0] for c in courses for k, (D, talks) in c.tests.items()}
        if know:
            out |= {k + ", finding its facts itself": score(net, D, talks, most, turns=a.turns, know=know)[0] for k, (D, talks) in courses[0].tests.items()}
        return out
    while done < 1:
        done = max((time.time() - t0) / 60 / a.minutes, n / a.updates if a.updates else 0)
        T = courses[-1] if float(torch.rand((), generator=chance)) < a.share else courses[int(torch.multinomial(talks_of, 1, generator=chance))]
        ids, mix, D = T.some(a.batch), torch.randperm(CODES, device=dev), T.train
        tag, way = tags(D, D.folded(2, ids, mix)[0][:, 0, :SLOTS], D.says), D.way[ids] if know and hasattr(D, "way") else None
        find = None if way is None else (way[:, 0, 0] >= 0) & (torch.rand(len(ids), device=dev) < 0.6)           # these get what they need along the links
        s = read(net, *reading(D, ids, mix, a.more, drop=find), turns=a.turns)
        led = {}
        if find is not None:
            k = torch.nonzero(find | (way[:, 0, 0] == -1))[:, 0]
            led["follow"], hit = net.follow.loss(s.mind[k], s.asked[k, :, 0, net.basic:].float(), D.stand[ids[k]], way[k], know.links, know.points)
            tot["(right link)"], met["(right link)"] = tot["(right link)"] + hit, met["(right link)"] + 1
            s = reads_facts(net, s, torch.where(find[:, None, None], way, -1), know)
        parts = {**led, "tag": F.cross_entropy(s.judged, tag),         # what it says is practised with the right tag: to judge and to say it are learned apart
                 **all_loss(net, D, ids, mix, s, tag, a.blur, big[torch.randint(len(big), (2048,), device=dev)].float())}
        for x in opt.param_groups:
            x["lr"] = a.lr * min(1.0, (n + 1) / 300) * max(0.03, 1 - done)
        opt.zero_grad(set_to_none=True)
        sum(parts.values()).backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
            opt.step()
        torch._foreach_lerp_(calm, live, max(1e-3, 1 / (n + 2)))
        for k, v in parts.items():
            tot[k], met[k] = tot[k] + v.detach(), met[k] + 1
        since, n = since + 1, n + 1
        if done >= 1 or (time.time() - last) / 60 >= a.every:
            keep, paused = [p.clone() for p in live], time.time()
            torch._foreach_copy_(live, calm)
            got = exam(a.exam)
            first = next(iter(got.values()))["both"]
            worse = 0 if first > best + 0.002 else worse + (first > 0)
            if first >= best:
                best = first
                torch.save({"config": net.config, **({"follow": net.follow.config} if know else {}), "state": {k: v.half().cpu() for k, v in net.state_dict().items()}, "score": got}, out / "best.pt")
            print(f"update {n} {(paused - t0) / 60:.1f} min {torch.cuda.max_memory_allocated() / 1e9 if dev.type == 'cuda' else 0:.1f} GB {' '.join(f'{k} {float(v) / met[k]:.3f}' for k, v in tot.items())} {json.dumps(got)}", flush=True)
            torch._foreach_copy_(live, keep)
            tot, met, since, last = defaultdict(float), defaultdict(int), 0, time.time()
            t0 += time.time() - paused
            if worse >= a.patience:
                print("no better any more", flush=True)
                break
    net = load(out / "best.pt", dev)
    most = a.exam if a.minutes <= 1 else 0                      # a trial shows that it runs: all the talks would take longer than the trial
    end = {"without help": exam(most)}
    end["the question alone"] = {k: score(net, D, talks, most, turns=a.turns, hide=True)[0] for c in courses for k, (D, talks) in c.tests.items()}
    c = courses[0]                                              # talks it practised: does it know them, and only them?
    end["on talks it practised"] = score(net, c.train, c.practised, most, turns=a.turns)[0]
    json.dump(end, open(out / "score.json", "w"), indent=1)
    print("end", json.dumps(end), flush=True)


if __name__ == "__main__":
    main()
