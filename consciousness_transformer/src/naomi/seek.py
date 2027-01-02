"""Which of the things that were said to go to next, or to none any more: a skill of its own, learned.

It has read the question. Every sentence that it may go to is looked at by itself: how it goes with what was asked and with what it keeps by now, whether it speaks of the same things (or of what is a kind of them), and what the best of the sentences said before and after it have to offer. So "where is she" can go to the newest that says so without ever having all sentences before it at once: what goes from one to the next has always the same size. One is taken and read, and it looks again; or it stops.

The same for the few sentences of a talk and for thousands that are stored: of those only the ones that speak of something asked about, or of something in what it has read, are ever looked at."""
from __future__ import annotations

import torch
import torch.nn as nn

from .clause import PARTS, SLOTS, State

SAME, KIND = 1, 2               # what two sentences share: they speak of the same; what the one speaks of is a kind of what the other does


class Seek(nn.Module):
    def __init__(self, wide: int, narrow: int, places: int, size: int = 256, passed: int = 64):
        super().__init__()
        self.config = dict(wide=wide, narrow=narrow, places=places, size=size, passed=passed)
        self.clause = nn.Sequential(nn.Linear(SLOTS * PARTS * (narrow + 1) + 3 * PARTS * (SLOTS * SLOTS + SLOTS * places), size), nn.GELU(), nn.LayerNorm(size))
        self.mind = nn.Linear(wide, 128)
        self.sentence = nn.Sequential(nn.Linear(size + 128 + 8, size), nn.GELU(), nn.LayerNorm(size))
        self.on = nn.Sequential(nn.Linear(size, passed), nn.ReLU())                             # what it hands on to those before and after it
        self.worth = nn.Sequential(nn.Linear(size + 2 * passed, 128), nn.GELU(), nn.Linear(128, 1))
        self.stop = nn.Sequential(nn.Linear(128 + passed + 1, 128), nn.GELU(), nn.Linear(128, 1))

    @torch.no_grad()
    def looks(self, net, s: State, clauses, of, at_once: int = 2048) -> torch.Tensor:
        """[n, ...] how each clause [n, SLOTS, PARTS, K] looks from where the talk ``of`` [n] has got to"""
        def one(c, asked, kept):
            (a, x), (b, y) = net.against(c, asked), net.against(c, kept)
            return torch.cat([net.view(c), a, b, x, y], 1)
        out = [one(clauses[k], s.asked[of[k]], s.kept[of[k]]) for k in torch.arange(len(of), device=of.device).split(at_once)]
        return torch.cat(out) if out else clauses.new_zeros(0, self.clause[0].in_features)

    def forward(self, net, s: State, clauses, of, which, open_, shares, last) -> torch.Tensor:
        """[B, M + 1] how much speaks for each sentence, and for stopping. ``clauses`` [n, SLOTS, PARTS, K], each of the talk ``of`` [n] and there of the sentence ``which`` [n]; the M sentences are in the order in which they were said.
        ``open_`` [B, M] whether it may go there; ``shares`` [B, M, 2] what it shares with the question, and with what was read since (SAME | KIND); ``last`` [B] which it went to last, -1 for none"""
        B, M = open_.shape
        x = self.clause(self.looks(net, s, clauses, of).to(s.mind.dtype))
        h = torch.full((B * M, x.shape[1]), -8.0, device=x.device, dtype=x.dtype).scatter_reduce(0, (of * M + which)[:, None].expand_as(x), x, "amax")
        at, mind = torch.arange(M, device=last.device)[None], self.mind(s.mind)
        known = torch.stack([(shares[..., 0] & SAME) > 0, (shares[..., 0] & KIND) > 0, (shares[..., 1] & SAME) > 0, (shares[..., 1] & KIND) > 0,
                             (last[:, None] >= 0) & (at < last[:, None]), (last[:, None] >= 0) & (at > last[:, None]), (last[:, None] >= 0).expand(B, M), at == last[:, None] + 1], -1)
        h = self.sentence(torch.cat([h.view(B, M, -1), mind[:, None].expand(B, M, -1), known.to(x.dtype)], -1))
        gives = self.on(h) * open_[..., None]
        none = torch.zeros_like(gives[:, :1])
        before = torch.cat([none, gives[:, :-1]], 1).cummax(1).values
        after = torch.cat([gives[:, 1:], none], 1).flip(1).cummax(1).values.flip(1)
        z = self.worth(torch.cat([h, before, after], -1))[..., 0].masked_fill(~open_, -1e4)
        return torch.cat([z, self.stop(torch.cat([mind, gives.amax(1), (last >= 0).to(x.dtype)[:, None]], 1))], 1)


def loss(z, right) -> torch.Tensor:
    """``right`` [B, M + 1]: all that it may do now; it is asked to do one of these, whichever"""
    z = z.float()
    return (z.logsumexp(1) - z.masked_fill(~right, -1e4).logsumexp(1)).mean()
