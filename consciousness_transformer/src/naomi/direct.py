"""The builder that is given the meanings themselves: some hundred numbers a meaning, each of which can be read (a quality, a broad kind, or one of the basic dimensions of the small words), one to one.

What it does is as in ``naomi.builder``, but for three things:
  it reads       every node comes with its numbers. They go into its working state by one plain matrix (none at all if the state is as wide as a meaning);
  it compares    number by number. Which of them count for what is learned, and can be read (``count``): one row may tell sorts of things, another what is like what;
  it seeks       it makes a point of its own, out of the piece in hand and what it stands at, and every node of memory is held against it ("jump by meaning" in the definition).
No dimension is named in this file, and nothing here says what one means."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .builder import Builder, Desk, Memory
from .thinker import Batch, Space

WAYS = 8                    # of comparing, learned; beside them how hard two clash and how far they go together on the number that says it most


class Direct(Builder):
    def __init__(self, dims: int, width: int = 128, inner: int = 0):
        """``dims``: numbers a meaning. As wide as that, nothing is translated; ``inner`` then keeps it from growing with the square."""
        super().__init__([0], 0, WAYS + 2, width, inner)
        self.config = dict(dims=dims, width=width, inner=inner)
        del self.point, self.stands
        self.take_in = nn.Linear(dims, width, bias=False) if width != dims else nn.Identity()
        self.count = nn.Parameter(torch.randn(WAYS, dims) * 0.5)
        self.keep, self.add, self.sharp = nn.Linear(width, dims), nn.Linear(width, dims), nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.keep.weight), nn.init.zeros_(self.add.weight), nn.init.zeros_(self.add.bias)

    def meaning(self, b: Batch, s: Space) -> torch.Tensor:
        return self.take_in(s.place[b.mix].float())

    def points_of(self, b: Batch, s: Space) -> torch.Tensor:
        return s.near[b.mix].float() * ((b.mix > 0) & (b.who < 0) & (b.turn >= 0))[..., None]

    def alike(self, b: Batch, s: Space) -> torch.Tensor:
        x, w = s.near[b.mix].float(), F.softplus(self.count)
        w = w / w.mean(1, keepdim=True)
        each = [(x * w[k]) @ x.transpose(1, 2) for k in range(WAYS)]
        return torch.cat([torch.stack(each, -1), s.alike[b.mix[:, :, None], b.mix[:, None]].float()], -1)

    def sought(self, m: Memory, stand: torch.Tensor, d: Desk) -> torch.Tensor:
        i, piece = torch.arange(len(d.hand), device=d.hand.device), d.of.gather(1, d.hand.clamp(min=0)[:, None])[:, 0]
        have = m.point[i, piece.clamp(min=0)] * ((piece >= 0) & (d.hand >= 0))[:, None]
        other = m.point[i, d.at]
        # what it has in hand (or, where that is open, where it stands), more of one number and less of another, and what it adds
        q = torch.where((have != 0).any(1, keepdim=True), have, other) * (1 + self.keep(stand)) + self.add(stand)
        return (m.point @ F.normalize(q, dim=-1)[..., None])[..., 0] * self.sharp.exp() * (d.hand >= 0)[:, None]


def direct_space(space: Space, place: torch.Tensor, near: torch.Tensor, within: torch.Tensor) -> Space:
    """The space of a batch with the meanings number by number. ``place`` [P, D], ``near`` [P, D] of length 1 or 0, ``within`` [P, P] how much of what the column is the row is as well."""
    P, dev = len(place), space.close.device
    place, near = place.to(dev), near.to(dev)
    out = torch.zeros(P, P, 2, device=dev, dtype=torch.half)
    for a in range(0, P, 16):                       # the number on which two stand hardest against each other, and the one on which they go together most
        z = place[a:a + 16, None] * place[None]
        out[a:a + 16, :, 0], out[a:a + 16, :, 1] = torch.tanh(z.amin(-1)).half(), torch.tanh(z.amax(-1)).half()
    space.place, space.near, space.close, space.within, space.alike = place.half(), near.half(), near @ near.T, within.to(dev), out
    return space
