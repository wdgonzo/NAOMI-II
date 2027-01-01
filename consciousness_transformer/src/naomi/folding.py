"""A whole phrase or clause in one vector of USVS, and out of it again, with who does what to whom kept.

What only describes a thing is added to it (``naomi.objects``). What has a part to play is first *bound* to that part: the whole space is turned, by a turn of its own for each relation, which can be undone. (To put its numbers in another order is not enough: a small word is one number or two, and one number in another place is some other small word.) So "the dog chased the cat" and "the cat chased the dog" are two vectors and not one.
A thing beside another in the same place ("A, B and C") is bound to the first as standing beside it. There is no limit to how deep or how long; the more is in one vector, the less blur it bears.

The turns are drawn once, from a fixed seed, and mean nothing. Every number can be traced: undo the turn, and it lies on its dimension again."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .mind import RELATIONS
from .objects import THERE, mixed

BESIDE = len(RELATIONS) + 1     # as what a thing hangs at another that it only stands beside
ROLES = BESIDE + 1              # 0: a word itself, as the slot of what the clause says


def turns(size: int) -> torch.Tensor:
    """[ROLES, size, size] how the space is turned for what plays each part"""
    g = torch.Generator().manual_seed(20261229)
    return torch.stack([torch.linalg.qr(torch.randn(size, size, generator=g))[0] for _ in range(ROLES)])


def bind(x: torch.Tensor, turn: torch.Tensor, paths: torch.Tensor) -> torch.Tensor:
    """``x`` [n, size], each bound to where it hangs. ``paths`` [n, deepest]: by which relations, from the top down, 0 after the last"""
    out = x.clone()
    for d in reversed(range(paths.shape[1])):
        for r in paths[:, d].unique().tolist():
            if r:
                k = paths[:, d] == r
                out[k] = out[k] @ turn[r]
    return out


def loose(x: torch.Tensor, turn: torch.Tensor, paths: torch.Tensor) -> torch.Tensor:
    """``bind`` undone"""
    out = x.clone()
    for d in range(paths.shape[1]):
        for r in paths[:, d].unique().tolist():
            if r:
                k = paths[:, d] == r
                out[k] = out[k] @ turn[r].T
    return out


@dataclass
class Sayable:
    """What the decoder knows words for: meanings, the forms they come in, small words, and who is spoken of"""
    big: torch.Tensor           # [V, Q]
    forms: torch.Tensor         # [F, basic], with one that says nothing
    small: torch.Tensor         # [S, basic]
    somebody: torch.Tensor      # [n, basic + Q] in this talk


@torch.no_grad()
def unfold(x: torch.Tensor, turn: torch.Tensor, s: Sayable, most: int = 24) -> list:
    """``x`` [size] -> [(path, what)], ``what``: (0, meaning), (1, form), (2, small word) or (3, somebody). What hangs at the top of ``x`` has a path of one relation.

    What is there with most of its weight is taken out, one after the other, and each is looked at again beside the others. Below what was found it is asked what hangs there; nowhere else."""
    K = s.small.shape[1]
    size = (s.big ** 2).sum(1)
    small2, form2, who2 = (s.small ** 2).sum(1), (s.forms ** 2).sum(1), (s.somebody ** 2).sum(1)
    found, ways = [], {(r,): turn[r].T for r in range(1, ROLES)}         # path -> how to undo its turns

    def point(what):
        kind, k = what
        out = torch.zeros(x.shape[-1], device=x.device)
        if kind == 0:
            out[K:] = s.big[k]
        elif kind == 1:
            out[:K] = s.forms[k]
        elif kind == 2:
            out[:K] = s.small[k]
        else:
            out = s.somebody[k].clone()
        return out

    def put(path, what):
        return ways[path] @ point(what)

    def best(rest, paths):
        """[len(paths)] how much is gained there by the best of each kind: how much nearer it brings"""
        y = torch.stack([rest @ ways[p] for p in paths])
        out = []
        for kind, (z, m, m2) in enumerate(((y[:, K:], s.big, size), (y[:, :K], s.forms, form2), (y[:, :K], s.small, small2), (y, s.somebody, who2))):
            if len(m):
                dot = z @ m.T
                gain = (2 * dot - m2).masked_fill((dot < THERE * m2) | (m2 < 1e-6), -1.0)
                v, k = (z.tolist() for z in gain.max(1))        # brought over at once: asking the GPU one by one takes longer than the work
                out += [(v[i], paths[i], (kind, k[i])) for i in range(len(paths)) if v[i] > 0]
        return sorted(out, key=lambda e: -e[0])
    rest = x.clone()
    while len(found) < most:
        taken = {(p, w) for p, w in found}
        some = {p for p, _w in found}
        single = {p for p, w in found if w[0] in (1, 2, 3)}     # one form, one small word or one somebody in a place
        got = [e for e in best(rest, list(ways)) if (e[1], e[2]) not in taken and e[0] > 0.12 and not (e[1] in single and e[2][0] in (1, 2, 3))]
        if not got:
            break
        _v, p, w = got[0]
        found.append((p, w))
        if p not in some:
            for r in range(1, ROLES):
                ways[p + (r,)] = ways[p] @ turn[r].T
        rest = x - sum(put(p, w) for p, w in found)
        for _ in range(3):
            was = list(found)
            for i, (p, w) in enumerate(found):
                r = rest + put(p, w)
                y = r @ ways[p]
                m, m2, z = ((s.big, size, y[K:]), (s.forms, form2, y[:K]), (s.small, small2, y[:K]), (s.somebody, who2, y))[w[0]]
                if w[0] in (1, 2):                              # a form and a small word lie on the same numbers: whichever is nearer
                    a, b = (form2 - 2 * s.forms @ z), (small2 - 2 * s.small @ z)
                    alone = not any(q == p and v[0] == 0 for j, (q, v) in enumerate(found) if j != i)
                    new = (2, int(b.argmin())) if alone else (1, int(a.argmin()))
                else:
                    new = (w[0], int((m2 - 2 * m @ z).argmin()))
                found[i] = (p, new)
                rest = r - put(p, new)
            if was == found:
                break
    return [(p, w) for p, w in found if not (w[0] == 1 and form2[w[1]] < 1e-6)]


def same(items) -> int:
    """One number for what ``unfold`` found, the same in whatever order the things that stand beside each other come"""
    places = {}
    for path, what in items:
        places.setdefault(path, []).append(what)
    total = 0
    for path, whats in places.items():
        n = torch.tensor([r for r in path if r != BESIDE] + [99] + [x for w in sorted(whats) for x in w], dtype=torch.long)
        h = torch.zeros((), dtype=torch.long)
        for v in n:
            h = mixed(h * 31 + v + 7)
        total = (total + int(h)) % (2 ** 63)
    return total
