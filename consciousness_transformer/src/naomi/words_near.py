"""The decoder's first step: which word a free point is nearest to. A point has two parts: what the word means (qualities and broad kinds), and the basic dimensions, on which the small words lie and on which the forms of all words are told
("walked": before). The nearest word is looked for among all that people have a word for, by how far apart they are: half a "not" is another place than a whole one, though it points the same way."""
from __future__ import annotations

import torch

EVEN = 16.0             # a usual word is about so long on the qualities, a small word about 1 on the basic dimensions: so that both count alike


def points(place: torch.Tensor, basic: int) -> torch.Tensor:
    """Places as they lie in storage, evened out."""
    return torch.cat([place[..., :basic], place[..., basic:] / EVEN], -1)


class Near:
    def __init__(self, big: torch.Tensor, forms: torch.Tensor, small: torch.Tensor):
        """``big`` [V, qualities]: words by what they mean; ``forms`` [F, basic]: forms they come in; ``small`` [S, basic]: words that lie on the basic dimensions alone"""
        self.big, self.forms, self.small = big, forms, small
        self.size = (big.float() ** 2).sum(1)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, at_once: int = 512) -> tuple:
        """``x`` [n, basic + qualities] -> (a number for the nearest word in its form [n], the same for the same; how far away it is [n]; the point where it lies [n, ...])"""
        K, V, out = self.small.shape[1], len(self.big), []
        for y in x.float().split(at_once):
            f, o = y[:, :K], y[:, K:]
            n = (o ** 2).sum(1)
            far, i = (n[:, None] + self.size - 2 * (o.to(self.big.dtype) @ self.big.T).float()).min(1)
            df, j = torch.cdist(f, self.forms).min(1)
            ds, k = torch.cdist(f, self.small).min(1)
            far, near = far.clamp(min=0) + df ** 2, n + ds ** 2
            is_small = near < far
            point = torch.cat([torch.where(is_small[:, None], self.small[k], self.forms[j]), torch.where(is_small[:, None], 0.0, self.big[i].float())], 1)
            out.append((torch.where(is_small, V * len(self.forms) + k, i * len(self.forms) + j), torch.where(is_small, near, far).sqrt(), point))
        return tuple(torch.cat(z) for z in zip(*out)) if out else (x.new_zeros(0).long(), x.new_zeros(0), x)
