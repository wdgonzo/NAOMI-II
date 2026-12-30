"""Objects: one free vector of USVS that holds a thing and all that describes it.

"The strange banana" may be one vector; who did what to whom stays in the branches (the owner's rule). The mind makes such vectors as it pleases, and none of them has to be a word.
The decoder takes them apart again: ``apart`` finds the meanings, among all that people have a word for, that a vector is the sum of. Which of them is the thing and which describe it is not in the vector, and is for the decoder to say.

``held``: in a tree where each has a node of its own, what only describes a thing and has nothing hanging on it belongs into the vector of that thing."""
from __future__ import annotations

import torch

from .maker import FILLED, NOBODY, TAKEN, Desk
from .mind import REL_ID

DESCRIBES = (REL_ID["MODIFICATION"], REL_ID["DESCRIPTION"], REL_ID["SPECIFICATION"])
THERE = 0.5                     # a meaning that is meant is there with most of its weight; blur, and what near meanings have in common, is not
CLEAR = 0.4                     # nearer to one word than this, and nothing can be left over that has a word


def held(up, rel, real, who, point, basic: int) -> torch.Tensor:
    """[B, G] what goes into the vector of what it hangs on: it says a meaning and nothing of how it is said, only describes, and bears nothing; and what it hangs on is a thing with a meaning of its own, and nobody"""
    means = (point[..., basic:] != 0).any(-1) & (who < 0) & real
    bare = means & ~(point[..., :basic] != 0).any(-1)
    head = up.clamp(min=0)
    bears = torch.zeros_like(up).scatter_add(1, head, (real & (up >= 0)).long()) > 0
    only = torch.stack([rel == r for r in DESCRIBES]).any(0)
    return bare & only & ~bears & (up >= 0) & means.gather(1, head)


def whole(point, up, into) -> torch.Tensor:
    """[B, G, K] each with what describes it"""
    return point.scatter_add(1, up.clamp(min=0)[..., None].expand_as(point), point * into[..., None])


@torch.no_grad()
def apart(x: torch.Tensor, near, most: int = 8) -> tuple:
    """``x`` [n, K + qualities] -> ([n, most] the meanings that it is made of, by their number among ``near.big``, in order, -1 for no more; [n] the number of the form it is said in, or, below that, of the small word that it is)

    One after the other: what is there with most of its weight. Then each is looked at again beside the others, until nothing changes."""
    F, V, K = len(near.forms), len(near.big), near.small.shape[1]
    x = x.float()
    word, far, _lies = near(x)
    small = word >= V * F
    got = torch.full((len(x), most), -1, dtype=torch.long, device=x.device)
    got[:, 0] = torch.where(small, -1, word // F)
    form = torch.where(small, -1 - (word - V * F), word % F)
    todo = torch.nonzero(far > CLEAR)[:, 0]
    big = near.big.float()
    size = (near.size + 1e-12).sqrt()
    for y in todo.split(256):
        v = x[y, K:]
        ids, n, on = torch.full((len(y), most), -1, dtype=torch.long, device=x.device), torch.zeros(len(y), dtype=torch.long, device=x.device), (v ** 2).sum(1) > 1e-6
        left = v.clone()
        for k in range(most):
            if not on.any():
                break
            s = (left @ big.T) / size
            best = s.argmax(1)
            on = on & (s.gather(1, best[:, None])[:, 0] / size[best] > THERE) & ~(ids == best[:, None]).any(1)
            ids[on, k] = best[on]
            n = n + on.long()
            left = v - (big[ids.clamp(min=0)] * (ids >= 0)[..., None]).sum(1)
        for _ in range(4):                                      # each again, beside all the others
            was = ids.clone()
            for k in range(int(n.max()) if len(n) else 0):
                there = ids[:, k] >= 0
                rest = v - (big[ids.clamp(min=0)] * (ids >= 0)[..., None]).sum(1) + big[ids[:, k].clamp(min=0)] * there[:, None]
                ids[:, k] = torch.where(there, (near.size - 2 * rest @ big.T).argmin(1), -1)
            if torch.equal(was, ids):
                break
        some = (n > 1) | ((n > 0) & small[y] & ((v ** 2).sum(1) > CLEAR ** 2))
        got[y[some]] = ids[some]
        form[y[some]] = torch.cdist(x[y[some], :K], near.forms).argmin(1)
    return got.sort(1, descending=True).values, form


def mixed(x: torch.Tensor) -> torch.Tensor:
    """Numbers of 64 bits, thrown about so that sums of them stand for sets"""
    for k in (0x9E3779B97F4A7C15 - 2 ** 64, 0xBF58476D1CE4E5B9 - 2 ** 64):
        x = (x ^ (x >> 29)) * k
    return x ^ (x >> 32)


def named(parts, form) -> torch.Tensor:
    """[n] one number for what ``apart`` found: the same for the same meanings in the same form"""
    return mixed((mixed(parts + 7) * (parts >= 0)).sum(-1) + mixed(form + 10 ** 6))


@torch.no_grad()
def meant(d: Desk, near, basic: int) -> torch.Tensor:
    """[B, 2] a number for a whole reply by what the decoder takes out of it: the same whether what describes a thing has a piece of its own or is in the vector of the thing, and in whatever order; each thing hanging on the same as the same."""
    real = d.how >= 0
    full = (d.how == TAKEN) | (d.how == FILLED)
    up = torch.where(real, d.up, -1)
    into = held(up, d.rel, full, d.who, _cleaned(d.point, near, full & (d.who < 0)), basic)
    b, x = torch.nonzero(full & (d.who < 0), as_tuple=True)
    parts, form = apart(d.point[b, x], near)
    says = torch.where(real, -2, -1)
    says = torch.where(full & (d.who >= 0), NOBODY + d.who, says)
    sets, forms = torch.zeros_like(says), torch.zeros_like(says)
    sets[b, x], forms[b, x] = (mixed(parts + 7) * (parts >= 0)).sum(-1), form
    sets = sets.scatter_add(1, up.clamp(min=0), sets * into)
    word = full & (d.who < 0)
    own = mixed(mixed(torch.where(word, mixed(sets + mixed(forms + 10 ** 6)), says + 3)) + d.rel.clamp(min=0))
    left = real & ~into
    below = torch.zeros_like(own)
    while True:                                                 # from the leaves up
        now = mixed(own + below)
        next_ = torch.zeros_like(below).scatter_add(1, up.clamp(min=0), torch.where(left & (up >= 0), now, 0))
        if torch.equal(next_, below):
            return torch.stack([torch.where(left & (up < 0), now, 0).sum(1), left.sum(1)], 1)
        below = next_


def _cleaned(point, near, those) -> torch.Tensor:
    """A slightly blurred vector is the decoder's to clean up: which numbers are nothing is asked of the form that it is nearest to"""
    out, K = point.float().clone(), near.small.shape[1]
    b, x = torch.nonzero(those, as_tuple=True)
    if len(b):
        word, _far, lies = near(out[b, x])
        out[b, x, :K] = lies[:, :K]
        small = word >= len(near.big) * len(near.forms)
        out[b, x, K:] = torch.where(small[:, None], 0.0, out[b, x, K:])
    return out
