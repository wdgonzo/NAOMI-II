"""Whether a word of what it read was taken for the wrong word: a skill of its own, learned.

It has read all that it went to. It looks at every object in those trees once more, with the question and all that it read in mind, and points at one of them, or at none. The reader then gives every other way to take the words that
stand there (``Reader.otherwise``): all the rest of the sentence may hang otherwise with each. They are more sentences that it may go to. What makes a word doubtful is nowhere written down: it practises with sentences that were read wrongly."""
from __future__ import annotations

import torch
import torch.nn as nn

from .walk import PARTS, Objects, total


class Doubt(nn.Module):
    def __init__(self, wide: int, dims: int, look: int = 128, size: int = 128):
        super().__init__()
        self.config = dict(wide=wide, dims=dims, look=look, size=size)
        self.mind, self.seen = nn.Linear(wide, size), nn.Linear(look, size)
        self.eyes = nn.Linear(PARTS * dims, size, bias=False)   # the thing and what hangs on it, as they are: what a wrong word looks like is not what one walks by
        self.worth = nn.Sequential(nn.Linear(3 * size, size), nn.GELU(), nn.LayerNorm(size), nn.Linear(size, 1))
        self.none = nn.Sequential(nn.Linear(2 * size, size), nn.GELU(), nn.Linear(size, 1))

    def forward(self, o: Objects, nodes, mind, may) -> tuple:
        """``nodes`` [N, look] what each object looks like to it (Walk.look), ``mind`` [B, wide], ``may`` [N] which it may point at -> ([N], [B]) how much speaks for each of them, and for none"""
        m, x = self.mind(mind), self.seen(nodes.to(mind.dtype)) + self.eyes(o.at.flatten(1).to(mind.dtype))
        z = self.worth(torch.cat([x, m[o.of], x * m[o.of]], 1))[:, 0].float().masked_fill(~may, -1e4)
        most = torch.full((len(mind), x.shape[1]), -8.0, device=x.device, dtype=x.dtype).scatter_reduce(0, o.of[may][:, None].expand(-1, x.shape[1]), x[may], "amax")
        return z, self.none(torch.cat([m, most], 1))[:, 0].float()

    def loss(self, z, none, of, right) -> torch.Tensor:
        """[B] ``right`` [N]: the objects that will do; where a talk has none of them it is to point at none"""
        B = len(none)
        rows = torch.arange(B, device=none.device)
        every = total(torch.cat([z, none]), torch.cat([of, rows]), B)
        some = torch.zeros(B, dtype=torch.bool, device=none.device).index_put((of[right],), torch.ones((), dtype=torch.bool, device=none.device))
        good = total(torch.cat([z[right], none[~some]]), torch.cat([of[right], rows[~some]]), B)
        return every - good

    @torch.no_grad()
    def points(self, z, none, of) -> torch.Tensor:
        """[B] the object that it doubts, -1 for none"""
        best = torch.full_like(none, -torch.inf).scatter_reduce(0, of, z, "amax")
        out = torch.full((len(none),), -1, dtype=torch.long, device=none.device)
        i = torch.nonzero((z == best[of]) & (best > none)[of])[:, 0]
        return out.index_put((of[i],), i)
