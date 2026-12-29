"""Teach the mind that rewrites its workspace (naomi.rethink) by repair, on talks and puzzles together (the pack of scripts/replies.py, the teacher of scripts/repair.py).

  python scripts/train_rethink.py --pack FILE --out runs/X --minutes 60

It begins from an empty page or from a right workspace that was damaged, and goes on round after round, partly by what the teacher would do (with slips) and partly by itself. In every round, wherever it has got to, it learns all that would bring it closer,
and whether it is ready. So its own mistakes are practice too. Every score is without any help, and what is right is told by the decoder's words."""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import repair
from naomi.maker import NOBODY, Meanings, tree
from naomi.mind import RELATIONS
from naomi.rethink import ADD, BLANK, DRAFT, DROP, FIRST, FULL, LOOK, NAME, NOTHING, OPEN, TAKE, WRITE, Ground, Rethinker, act, back, begin, draft, linked, looks, outgrown, wider, without
from naomi.thinker import ASKED
from train_maker import Course, goal_of, heard, written
from train_thinker import ROOT


class Lessons(Course):
    """A course with the right reply of every talk, piece by piece, and the way to each."""

    def __init__(self, pack, dev, near=None, few: int = 0):
        if few:
            pack = {**pack, "train": {k: v[:few] for k, v in pack["train"].items()}, "tests": {k: {**v, "numbers": {a: b[:few] for a, b in v["numbers"].items()}, "talks": v["talks"][:few]} for k, v in pack["tests"].items()}}
        super().__init__(pack, dev, near)
        s = self.space
        word, _far, self.lies = s.near(s.at)                    # what the decoder calls each point, and where that word lies
        self.word, name = word, word.cpu().numpy()
        self.goals = self.goals_of(pack["train"], self.train)
        self.order = self.order[torch.from_numpy(self.goals["fine"]).to(dev)[self.order]]
        words, first = np.unique(name, return_index=True)
        self.words, self.first = torch.from_numpy(words).to(dev), torch.from_numpy(first).to(dev)

    @torch.no_grad()
    def goals_of(self, d, on_dev) -> dict:
        """The right replies to the talks ``d`` (``on_dev``: the same on the device), and the ways to them, along links as the mind has to go"""
        g, (T, N) = repair.goals({k: np.asarray(v) for k, v in d.items()}, self.word.cpu().numpy()), d["row"].shape
        for lo in range(0, T, 256):
            far = linked(begin(heard(on_dev, torch.arange(lo, min(lo + 256, T), device=self.word.device)), self.space, 1))
            repair.along(g, far[:, :N, :N].cpu().numpy(), lo)
        return g

    def exchanged(self, dev):
        """As in ``Course``; where it is not known which words fill the sentences: every meaning that the practice says, exchanged with another in the same form."""
        if "filled" in self.pack:
            return super().exchanged(dev)
        s, at, rng = self.space, self.space.at.clone(), np.random.default_rng(0)
        some = np.nonzero((s.at[:, s.basic:] != 0).any(1).cpu().numpy())[0]
        _u, form = np.unique(s.at[torch.from_numpy(some).to(dev), :s.basic].cpu().numpy().round(3), axis=0, return_inverse=True)
        for f in np.unique(form):
            i = some[form.reshape(-1) == f]
            at[torch.from_numpy(i).to(dev)] = s.at[torch.from_numpy(rng.permutation(i)).to(dev)]
        return Meanings(at, s.basic, s.kinds, s.near)

    def point(self, word):
        """[n, K] where the words lie; somebody and a blank have no point"""
        k = torch.searchsorted(self.words, word).clamp(max=len(self.words) - 1)
        return self.lies[self.first[k]] * (self.words[k] == word)[:, None]


@torch.no_grad()
def called(g: Ground, c: Lessons, row) -> torch.Tensor:
    """[B, G] what the decoder calls each node; ``row``: the points of what was heard"""
    N, heard_ = row.shape[1], (g.layer >= 0) & ~g.piece
    out = torch.where(g.layer >= 0, repair.HOLE, -1)
    out = torch.where((g.layer >= 0) & (g.who >= 0), NOBODY + g.who, out)
    old = heard_ & (g.who < 0)
    out[:, :N] = torch.where(old[:, :N], c.word[row], out[:, :N])
    b, x = torch.nonzero(g.piece & (g.how == FULL) & (g.who < 0), as_tuple=True)
    if len(b):
        out[b, x] = c.space.near(g.point[b, x])[0]
    return out


def lesson(g, c, goal, row, ch):
    """What is right to do, for every piece of ``ch``"""
    n = (lambda x: x.cpu().numpy())
    got = repair.teach(n(ch[0]), n(ch[1]), n(called(g, c, row)), goal, n(g.up), n(g.rel), n(g.layer), n(g.at), n(g.how), n(linked(g)))
    return [torch.from_numpy(x).to(g.up.device) for x in got]


def right_one(b, c, goal) -> Ground:
    """The right workspace: the whole reply, every piece looking at what it rests on."""
    g, dev = begin(b, c.space, 1), b.row.device
    N, D = b.row.shape[1], goal["say"].shape[1]
    say, up, rel = (torch.from_numpy(goal[k]).long().to(dev) for k in ("say", "up", "rel"))
    way, long_ = torch.from_numpy(goal["way"]).long().to(dev), torch.from_numpy(goal["long"]).long().to(dev)
    some = say >= 0
    D = int(some.sum(1).max())
    say, up, rel, way, long_, some = say[:, :D], up[:, :D], rel[:, :D], way[:, :D], long_[:, :D], some[:, :D]
    g = wider(g, D - 1)
    P = slice(N, N + D)
    full = some & (say != repair.HOLE)
    g.point[:, P] = c.point(say.flatten()).view(*say.shape, -1)
    who = torch.where(say >= NOBODY, say - NOBODY, -1)
    who_point = torch.zeros_like(g.point[:, P])
    at = torch.where(some, way.gather(2, (long_ - 1).clamp(min=0)[..., None])[..., 0], -1)
    who_point = g.point.gather(1, at.clamp(min=0)[..., None].expand_as(who_point)) * (who >= 0)[..., None]
    g.point[:, P] += who_point
    g.heard[:, P] = g.point[:, P] * (who < 0)[..., None]
    g.who[:, P], g.up[:, P], g.rel[:, P] = who, torch.where(some & (up >= 0), up + N, -1), torch.where(some, rel, 0)
    g.layer[:, P], g.how[:, P], g.at[:, P] = torch.where(some, DRAFT, -1), torch.where(full, FULL, BLANK), at
    g.turn[:, P] = torch.where(some, g.turn[:, :N].amax(1, keepdim=True) + 1, -1)
    g.been[:, P] = False
    t, i = torch.nonzero(some, as_tuple=True)
    g.been[t, N + i, at[t, i]] = True
    return g


def damage(g: Ground, c, how_much) -> Ground:
    """``how_much`` [B]: how likely each piece is to do something senseless"""
    b, i = torch.nonzero(g.piece & ~g.ended[:, None], as_tuple=True)
    r = (lambda *x: torch.rand(*x, device=b.device))
    menu = torch.tensor([OPEN, OPEN, WRITE, WRITE, LOOK, LOOK, LOOK, DROP, ADD, TAKE], device=b.device)
    deed = menu[(r(len(b)) * len(menu)).long()]
    deed = torch.where(r(len(b)) < how_much[b], deed, NOTHING)
    deed = torch.where((deed == DROP) & (g.up[b, i] < 0), OPEN, deed)      # something has to be left that can begin
    some = torch.where(g.layer[b] >= 0, r(len(b), g.up.shape[1]), torch.zeros((), device=b.device)).argmax(1)
    to = torch.where(deed == LOOK, some, torch.where(deed == ADD, 1 + (r(len(b)) * len(RELATIONS)).long(), -1))
    return act(g, b, i, deed, to, c.said[(r(len(b)) * len(c.said)).long()])


def losses(out, good, look, news, point, known, ready, c, g):
    """(what to do, what to write, the judgement)"""
    can = out.deed.masked_fill(~good, -1e4)
    where = torch.where(good[:, LOOK], out.look.gather(1, look.clamp(min=0)[:, None])[:, 0], 0.0)
    what = out.rel.masked_fill(~news[:, :out.rel.shape[1]], -1e4).logsumexp(1)
    add = torch.zeros_like(can)
    add[:, LOOK], add[:, ADD] = where, torch.where(good[:, ADD], what, torch.zeros_like(what))
    can = (can + add).logsumexp(1)
    do = -(can * known).sum() / known.sum().clamp(min=1)
    w = torch.nonzero(known & good[:, WRITE])[:, 0]
    write = written(out.made[w].float(), c.point(point[w]), c.space, c.said).mean() if len(w) else do * 0
    judge = F.binary_cross_entropy_with_logits(out.end, ready.float(), reduction="none")
    on = ~g.ended
    # both sides count alike, however rare the one is
    judge = sum((judge * k).sum() / k.sum().clamp(min=1) for k in (on & ready, on & ~ready)) / 2
    return do, write, judge


def taught_deed(good, look, news, slip, draw=None):
    """One of the right things to do for each piece, now and then none"""
    best = torch.tensor([0, 2, 5, 4, 6, 3, 0, 7, 1, 0, 0], device=good.device)                     # of several that are right: what gets furthest
    deed = (good * (1 + best)).argmax(1)
    deed = torch.where(good.any(1) & (torch.rand(len(good), device=good.device) >= slip), deed, NOTHING)
    rel = (news * torch.rand(news.shape, device=good.device)).argmax(1)
    return deed, torch.where(deed == LOOK, look, torch.where(deed == ADD, rel, -1))


@torch.no_grad()
def score(net, d, talks, s, size=128, limit=60, most=0, right=None, notes=True):
    """By itself -> ({share right, both of a pair, ...}, right [n], rounds [n]). ``right``: the talks as they were, if ``d`` was tampered with"""
    net.eval()
    if most and most < len(talks):
        d, talks = {k: v[:most] for k, v in d.items()}, talks[:most]
    right = d if right is None else right
    rights, rounds = [], []
    for lo in range(0, len(talks), size):
        ids = slice(lo, lo + size)
        b = heard(d, ids)
        g, n, _s = net.go(begin(b, s), s, limit, notes=notes)
        rights.append((tree(draft(g), s.near) == goal_of(b_memory(heard(right, ids), s), s, right, ids)).all(1) & g.ended), rounds.append(torch.where(g.ended, n, -1))
    net.train()
    r, t = torch.cat(rights).cpu().numpy(), torch.cat(rounds).cpu().numpy()
    both, by, long_ = r[::2] & r[1::2], defaultdict(list), defaultdict(list)
    for x, i in zip(both, range(0, len(r), 2)):
        by[talks[i][0]].append(x)
    for i, k in enumerate(talks):
        if k[1] and t[i] >= 0:
            long_[f"rounds, {k[1]} steps"].append(t[i])
    return {"right": round(float(r.mean()), 3), "both": round(float(both.mean()), 3), "never ends": round(float((t < 0).mean()), 3), "rounds": round(float(t[t >= 0].mean()), 1) if (t >= 0).any() else 0,
            **{k: round(float(np.mean(v)), 1) for k, v in sorted(long_.items())}, **({k: round(float(np.mean(v)), 2) for k, v in sorted(by.items())} if len(by) > 1 else {})}, r, t


@torch.no_grad()
def finds(net, c, d, most, limit=60) -> dict:
    """Does it know where to look? It is led through the talks ``d``, new to it, by what is right, and asked at every place that it has to go on from: {share right, how many ways there are from there, how many places it was asked at}"""
    net.eval()
    d = {k: v[:most] for k, v in d.items()}
    goals, got = c.goals_of({k: v.cpu().numpy() for k, v in d.items()}, d), []
    ids = torch.from_numpy(np.nonzero(goals["fine"])[0]).to(c.word.device)
    for ids in ids.split(64):
        b, goal = heard(d, ids), {k: v[ids.cpu().numpy()] for k, v in goals.items()}
        g = begin(b, c.space)
        for _ in range(limit):
            if g.ended.all():
                break
            ch = net.look(g, c.space)
            good, look, news, point, known, ready = lesson(g, c, goal, b.row, (ch.b, ch.i))
            k = known & good[:, LOOK]
            got.append(torch.stack([(ch.look.argmax(1) == look)[k].float(), (ch.look > -1e3).sum(1)[k].float()], 1))
            deed, to = taught_deed(good, look, news, 0.0)
            g = act(g, ch.b, ch.i, deed, to, c.point(point), ready, ch.note)
    net.train()
    got = torch.cat(got)
    return {"right place": round(float(got[:, 0].mean()), 3), "ways to go": round(float(got[:, 1].mean()), 1), "asked": len(got)}


def b_memory(b, s):
    """As much of naomi.maker's memory as is needed to run the way that is shown"""
    from naomi.maker import Memory, hangs_below
    here, some = b.turn >= 0, b.who >= 0
    who = torch.where(here, b.who, -1)
    return Memory(b.up, b.turn, b.rel, who, hangs_below(b.up) & here[:, :, None] & here[:, None], s.at[b.mix] * (here & ~some)[..., None], s.at[b.row] * here[..., None], None, None, ((b.source == ASKED) & (b.up < 0) & here).float().argmax(1))


def load(path) -> Rethinker:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = Rethinker(**ck["config"])
    net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True), ap.add_argument("--out", default="runs/rethink"), ap.add_argument("--begin", default="", help="a mind to go on from"), ap.add_argument("--minutes", type=float, default=60), ap.add_argument("--updates", type=int, default=0, help="stop after so many")
    ap.add_argument("--width", type=int, default=160), ap.add_argument("--batch", type=int, default=64), ap.add_argument("--rounds", type=int, default=40, help="so many rounds are practised on the same talks at most"), ap.add_argument("--span", type=int, default=3, help="rounds that are learned from together: what is noted in one shows its worth in the next"), ap.add_argument("--groups", type=int, default=16, help="so many batches of talks are under way, and it goes from one to the next"), ap.add_argument("--few", type=int, default=0, help="only so many talks, to try it out")
    ap.add_argument("--share", type=float, default=0.35, help="how much of the practice is puzzles"), ap.add_argument("--damaged", type=float, default=0.5, help="how often it begins from a damaged reply, not from an empty page"), ap.add_argument("--blur", type=float, default=0.5), ap.add_argument("--points", type=float, default=0.5), ap.add_argument("--judge", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-3), ap.add_argument("--every", type=float, default=8.0), ap.add_argument("--exam", type=int, default=280), ap.add_argument("--patience", type=int, default=5, help="so many exams without a better one, and it stops"), ap.add_argument("--limit", type=int, default=60), ap.add_argument("--seed", type=int, default=0), ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev, t0 = a.device, time.time()
    with gzip.open(a.pack, "rb") as f:
        pack = pickle.load(f)
    beside = pack.pop("beside", None)
    courses = [Lessons(pack, dev, None, a.few)]
    if a.share and beside:
        courses.append(Lessons(beside, dev, courses[0].space.near, a.few))
    net = Rethinker(len(pack["plain"]["dims"]), pack["plain"]["basic"], a.width).to(dev)
    if a.begin:
        net.load_state_dict(load(a.begin).state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"rethinker: {sum(p.numel() for p in net.parameters())} weights; {[len(c.order) for c in courses]} talks and puzzles; ready after {time.time() - t0:.0f}s", flush=True)
    live = [p.data for p in net.parameters()]
    calm = [p.clone() for p in live]

    def swap():
        for p, q in zip(live, calm):
            was = p.clone()
            p.copy_(q), q.copy_(was)
    places = (lambda most: {f"looks, {k}": finds(net, c, d, most) for c in courses for k, (d, _t) in c.tests.items() if "nobody" not in k})
    exam = (lambda most: {k: score(net, d, talks, c.space, limit=a.limit, most=most)[0] for c in courses for k, (d, talks) in c.tests.items()})
    t0, last, n, since, tot, best = time.time(), time.time(), 0, 0, defaultdict(float), -1.0
    worse, chance, done = 0, torch.Generator().manual_seed(a.seed), 0.0

    def fresh():
        """A batch of talks, from an empty page or from a damaged reply: [the course, the talks, what is right, how things stand, who goes by what the mind does itself, rounds so far, how it stood in each]"""
        c = courses[int(len(courses) > 1 and float(torch.rand((), generator=chance)) < a.share)]
        ids = c.some(a.batch)
        b, goal = heard(c.train, ids), {k: v[ids.cpu().numpy()] for k, v in c.goals.items()}
        with torch.no_grad():
            g = begin(b, c.space)
            if float(torch.rand((), generator=chance)) < a.damaged:
                g, much = right_one(b, c, goal), torch.rand(len(ids), device=dev) ** 2
                for _ in range(1 + int(torch.randint(3, (), generator=chance))):
                    g = damage(g, c, much)
        return [c, b, goal, g, torch.rand(len(ids), device=dev) < 0.25 + 0.5 * done, 0, []]
    under_way, turn = [None] * a.groups, 0
    while done < 1:
        done = max((time.time() - t0) / 60 / a.minutes, n / a.updates if a.updates else 0)
        # never the same talks twice in a row: what one batch teaches is not driven in before the next has had its say
        turn = (turn + 1) % a.groups
        if under_way[turn] is None:
            under_way[turn] = fresh()
        c, b, goal, g, alone, rounds, stood = under_way[turn]
        for x in opt.param_groups:
            x["lr"] = a.lr * min(1.0, (n + 1) / 300) * max(0.03, 1 - done)
        total, parts = 0.0, 0
        for _ in range(a.span):
            if g.ended.float().mean() > 0.9:
                break
            ch = net.look(g, c.space)
            good, look, news, point, known, ready = lesson(g, c, goal, b.row, (ch.b, ch.i))
            do, write, judge = losses(ch, good, look, news, point, known, ready, c, g)
            for k, v in (("do", do), ("write", write), ("judge", judge)):
                tot[k] += v.detach()
            total, parts, since, rounds = total + do + a.points * write + a.judge * judge, parts + 1, since + 1, rounds + 1
            with torch.no_grad():
                deed, to = taught_deed(good, look, news, 0.1)
                made = c.point(point)
                e = torch.randn_like(made)
                made = made + e / e.norm(dim=-1, keepdim=True) * a.blur * torch.rand(len(made), 1, device=dev)
                now = looks(g)
                own, own_to, _end = net.choose(ch, None, back(now, stood))
                stood.append(now)
                mine = alone[ch.b]
                deed, to, made = torch.where(mine, own, deed), torch.where(mine, own_to, to), torch.where(mine[:, None], ch.made, made)
            g = act(g, ch.b, ch.i, deed, to, made, ready, ch.note)          # only through the notes does one round learn from the next
            much = outgrown(g, 260, 150_000) & ~g.ended
            if much.any():                                      # they only grow: these talks are left, nothing is forbidden
                tot["overgrown"] += int(much.sum())
                g = without(g, much)
                g = replace(g, ended=g.ended | much)
        if parts:
            opt.zero_grad(set_to_none=True)
            (total / parts).backward()
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
                opt.step()
            else:
                tot["left out"] += 1
            torch._foreach_lerp_(calm, live, max(1e-3, 1 / (n + 2)))
            n += 1
        g = replace(g, note=g.note.detach())
        under_way[turn] = None if rounds >= a.rounds or g.ended.float().mean() > 0.9 else [c, b, goal, g, alone, rounds, stood]
        if done >= 1 or (time.time() - last) / 60 >= a.every:
            swap()
            before = time.time()
            got = exam(a.exam)
            got.update(places(a.exam))
            t0 += time.time() - before
            mem = f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB " if dev != "cpu" else ""
            print(f"update {n} {(time.time() - t0) / 60:.1f} min {mem}" + " ".join(f"{k} {float(v) / max(1, since):.3f}" for k, v in tot.items()) + " " + json.dumps(got), flush=True)
            tot, since, last, first = defaultdict(float), 0, time.time(), next(iter(got.values()))["both"]
            worse = 0 if first > best else worse + (first > 0)      # as long as it can do nothing at all it has only begun
            if first >= best:
                best = first
                torch.save({"config": net.config, "state": {k: v.half().cpu() for k, v in net.state_dict().items()}, "score": got}, out / "best.pt")
            swap()
            if worse >= a.patience:
                break
    net = load(out / "best.pt").to(dev)
    end, c = {"without help": exam(0)}, courses[0]
    for name, x in zip(("talks", "puzzles"), courses):
        other = x.exchanged(dev)
        end[f"{name}, without its notes"] = {k: score(net, d, t, x.space, limit=a.limit, notes=False)[0] for k, (d, t) in x.tests.items()}
        end[f"{name}, words meaning something else"] = {k: score(net, d, t, other, limit=a.limit)[0] for k, (d, t) in x.tests.items()}
        end[f"{name}, links at random"] = {k: score(net, scrambled(d), t, x.space, limit=a.limit, right=d)[0] for k, (d, t) in x.tests.items()}
    few = slice(0, 1400)
    end["on talks it practised"] = score(net, {k: v[few] for k, v in c.train.items()}, [(c.kinds[k], 0) for k in c.pack["train kinds"][few]][:len(c.train["row"])], c.space, limit=a.limit)[0]
    print("end", json.dumps(end), flush=True)
    (out / "score.json").write_text(json.dumps(end, indent=1))


def scrambled(d):
    """The same words in the same sentences, each hanging on some earlier one at random."""
    rng, up, turn = np.random.default_rng(0), d["up"].cpu().numpy().copy(), d["turn"].cpu().numpy()
    for t in range(len(up)):
        for k in np.unique(turn[t][turn[t] >= 0]):
            i = np.nonzero(turn[t] == k)[0]
            i = np.concatenate([i[up[t, i] < 0], i[up[t, i] >= 0]])
            tops = int((d["up"][t].cpu().numpy()[i] < 0).sum())
            for x in range(tops, len(i)):
                up[t, i[x]] = i[rng.integers(x)]
    return {**d, "up": torch.from_numpy(up).to(d["up"].device)}


if __name__ == "__main__":
    main()
