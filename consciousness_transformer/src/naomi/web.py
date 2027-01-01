"""Memory as one web: trees that stay apart and meet in the things that they have in common.

Every sentence, read or thought, is kept as its own tree of points of USVS. Where two trees speak of the same thing they meet: that thing is a *knot*, and it knows every place where it stands, in which tree, and in which part: who does it, whom it is done to, what it is like. So from blue one comes to all that is blue and to all that is said of blue, and from there on to whatever else those trees speak of. There is no table of contents beside it: what one thing leads to is the way.

All layers are in the one web, and a way may lead from one into another: what is spoken of now, each conversation there was, people and oneself, and what is firmly believed. A tree carries what there is to tell of how much to trust it and how near at hand it is: who told it, how often it was told, when it was last used. What to make of that, and which layer a thing belongs in, is for the mind to learn; nothing is decided here.

A knot is a point and no word: two things are the same when they lie at the same place. Whoever tells something is a knot like any other: what is known of them hangs there, and from there one comes to all that they told. Nobody's name is in here either, only the point by which somebody is told apart."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

NOW, TALKS, OWN, FACTS = range(4)       # what is spoken of now; each conversation there was; people and oneself; what is firmly believed
SAME = 0.02                             # so near, squared, and it is the same thing
MEANS = 0.1                             # what lies nearer to nothing than this, squared, has no meaning of its own, and nothing meets there


@dataclass
class Kept:
    """One tree"""
    at: torch.Tensor                    # [n, K] each thing by itself
    up: torch.Tensor                    # [n] on which it hangs, -1 at the top
    rel: torch.Tensor                   # [n] how
    knots: list                         # [n] which knot it is, -1 for what has no meaning of its own
    layer: int
    talk: int                           # in which conversation
    told: list = field(default_factory=list)        # (who told it: the knot that is them, -1 if nobody knows; when), each time that it was told
    used: int = -1                      # when it was last gone to


class Web:
    def __init__(self, size: int, basic: int):
        """``size`` of a point; ``basic``: how many of its dimensions only tell in which form a thing is"""
        self.size, self.basic, self.trees = size, basic, []
        self.points, self.places = torch.zeros(0, size - basic), []       # of each knot where it lies, and [(tree, which of its things)]
        self.clock = self.talk = 0

    def __len__(self):
        return len(self.trees)

    # ---- what is kept
    def knots_of(self, at, parts=None) -> list:
        """Which knot each of the points ``at`` [n, K] is, -1 where there is none yet or nothing meant"""
        x = at[:, self.basic:].float()
        some = (x ** 2).sum(1) > MEANS
        if not len(self.places):
            return [-1] * len(x)
        far, k = (torch.cdist(x, self.points) ** 2).min(1)
        return torch.where(some & (far < SAME), k, -1).tolist()

    def somebody(self, point) -> int:
        """The knot that is whoever has this ``point`` [K], a new one if they were never met"""
        k = self.knots_of(point[None])[0]
        if k < 0:
            k = len(self.places)
            self.points, self.places = torch.cat([self.points, point[None, self.basic:].cpu().float()]), [*self.places, []]
        return k

    def from_(self, who: int, layers=None) -> list:
        """The trees that the knot ``who`` told, the last first"""
        return [t for _w, t in sorted(((max(w for k, w in o.told if k == who), t) for t, o in enumerate(self.trees) if any(k == who for k, _w in o.told) and (layers is None or o.layer in layers)), reverse=True)]

    def add(self, at, up, rel, layer: int = NOW, who: int = -1) -> int:
        """Keeps a tree (``Kept``). What is there already, thing for thing, is told once more and not kept twice -> which tree"""
        self.clock += 1
        at, up, rel = at.cpu().float(), up.cpu(), rel.cpu()
        whole = set(up[(rel == 0) & (up >= 0)].tolist())          # of a blue car the car and the blue are knots, and not their sum
        knots = [-1 if i in whole else k for i, k in enumerate(self.knots_of(at))]
        for t in set.intersection(*({p[0] for p in self.places[k]} for k in knots if k >= 0)) if any(k >= 0 for k in knots) else ():
            o = self.trees[t]
            if o.layer == layer and len(o.at) == len(at) and torch.equal(o.up, up) and torch.equal(o.rel, rel) and bool((((o.at - at) ** 2).sum(1) < SAME).all()):
                o.told.append((who, self.clock))
                return t
        x = at[:, self.basic:]
        t = len(self.trees)
        for i in range(len(at)):
            if i in whole or float((x[i] ** 2).sum()) <= MEANS:
                continue
            if knots[i] < 0:
                knots[i] = self.knots_of(at[i:i + 1])[0]        # it may have come up in this very tree
            if knots[i] < 0:
                knots[i] = len(self.places)
                self.points, self.places = torch.cat([self.points, x[i:i + 1]]), [*self.places, []]
            self.places[knots[i]].append((t, i))
        self.trees.append(Kept(at, up, rel, knots, layer, self.talk, [(who, self.clock)]))
        return t

    def over(self) -> None:
        """This conversation is at an end: it becomes one of those there were"""
        for t in self.trees:
            if t.layer == NOW:
                t.layer = TALKS
        self.talk += 1

    # ---- ways
    def meets(self, knot: int, layers=None) -> list:
        """[(tree, which of its things)] all places where the knot stands, in any of ``layers``: those last told or used come first"""
        return sorted((p for p in self.places[knot] if layers is None or self.trees[p[0]].layer in layers), key=lambda p: -max(self.trees[p[0]].used, self.trees[p[0]].told[-1][1]))

    def leads(self, tree: int) -> list:
        """The knots of a tree: where one can go on to from there"""
        return sorted({k for k in self.trees[tree].knots if k >= 0})

    def go(self, tree: int) -> Kept:
        """Goes to a tree: from now on it is near at hand"""
        self.clock += 1
        self.trees[tree].used = self.clock
        return self.trees[tree]

    def way(self, start, goal: int, layers=None) -> list | None:
        """The shortest way from the knots ``start`` to the tree ``goal`` -> [(knot, tree)], or none. To teach and to measure with; the mind finds its own"""
        before, edge, seen = {}, list(start), set(start)
        while edge:
            new = []
            for k in edge:
                for t, _i in self.meets(k, layers):
                    if t in before:
                        continue
                    before[t] = k
                    if t == goal:
                        out, origin = [], {}
                        for u, j in before.items():
                            for m in self.leads(u):
                                origin.setdefault(m, u)
                        while True:
                            out.append((before[t], t))
                            if before[t] in start:
                                return out[::-1]
                            t = origin[before[t]]
                    for m in self.leads(t):
                        if m not in seen:
                            seen.add(m), new.append(m)
            edge = new
        return None

    def whole(self, tree: int, turn) -> torch.Tensor:
        """[n, 2, K] the tree as objects (naomi.walk): each thing, and what hangs on it"""
        o = self.trees[tree]
        out = torch.stack([o.at, torch.zeros_like(o.at)], 1)
        deep = torch.zeros(len(o.at), dtype=torch.long)
        k = o.up
        while bool((k >= 0).any()):
            deep, k = deep + (k >= 0), torch.where(k >= 0, o.up[k.clamp(min=0)], -1)
        for d in range(int(deep.max()), 0, -1):                 # the deepest first
            i = torch.nonzero((deep == d) & (o.rel > 0))[:, 0]
            if len(i):
                out[:, 1].index_add_(0, o.up[i], torch.einsum("nk,nkj->nj", out[i].sum(1), turn[o.rel[i]].float()))
        return out

    # ---- files
    def save(self, path) -> None:
        cat = (lambda f, kind: np.concatenate([np.asarray(f(t), kind) for t in self.trees]) if self.trees else np.zeros(0, kind))
        told = [(i, *w) for i, t in enumerate(self.trees) for w in t.told]
        np.savez_compressed(path, np.array([self.size, self.basic, self.clock, self.talk]), self.points.numpy(), np.concatenate([t.at.numpy() for t in self.trees]) if self.trees else np.zeros((0, self.size), np.float32),
                            cat(lambda t: t.up, np.int32), cat(lambda t: t.rel, np.int32), cat(lambda t: t.knots, np.int32), np.array([len(t.at) for t in self.trees], np.int32),
                            np.array([(t.layer, t.talk, t.used) for t in self.trees], np.int64).reshape(-1, 3), np.array(told, np.int64).reshape(-1, 3))

    @classmethod
    def load(cls, path) -> "Web":
        z = np.load(path)
        (size, basic, clock, talk), points, at, up, rel, knots, many, of, told = (z[k] for k in z.files)
        w, lo = cls(int(size), int(basic)), 0
        w.clock, w.talk, w.points = int(clock), int(talk), torch.from_numpy(points)
        w.places = [[] for _ in range(len(points))]
        for t, n in enumerate(many.tolist()):
            s = slice(lo, lo + n)
            w.trees.append(Kept(torch.from_numpy(at[s]), torch.from_numpy(up[s]).long(), torch.from_numpy(rel[s]).long(), knots[s].tolist(), int(of[t, 0]), int(of[t, 1]), [], int(of[t, 2])))
            for i, k in enumerate(w.trees[-1].knots):
                if k >= 0:
                    w.places[k].append((t, i))
            lo += n
        for t, who, when in told.tolist():
            w.trees[t].told.append((who, when))
        return w
