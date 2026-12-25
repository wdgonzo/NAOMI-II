"""The mind: it walks the memory and writes thoughts until it can answer. See dev/design/NAOMI_MODEL.md.

What it is given is storage: words of statements as USVS points, how they hang together, what the lexicon has for yes, no, maybe
and not known. What it does with them is trained, and only by whether its answers are right. No dimension is named in this file,
and nothing here says what one means (tests/test_loop.py looks).

One step: every node looks at every node, by vector math (query times key) and by the links of the graph at once; then one thought
is written, a head and its parts, each a pointer into the graph, with values of its own on the function-word dimensions; then it
stops or goes on. The same weights serve every step, so more steps are only more time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .tree import walk
from .types import KIND_NAME, Node, Tree
from .words import is_open

LINKS = ("head", "dependent", "sibling", "same_statement", "same_name", "earlier", "later", "close", "within", "around")
PARTS = 5                       # a thought: a head and up to four parts
RELATIONS = ("ROOT", "SUBJECT", "OBJECT", "INDIRECT_OBJECT", "COMPLEMENT", "MODIFICATION", "DESCRIPTION", "SPECIFICATION", "PREPOSITION",
             "SUBORDINATION", "COORDINATION", "APPOSITION", "UNATTACHED")
REL_ID = {r: i + 1 for i, r in enumerate(RELATIONS)}


class Points:
    """USVS points by row, sparse; row 0 is no meaning (a name). How close two points are and how much of one lies within the
    other is worked out once per pair."""

    def __init__(self, usvs):
        self.usvs, self.at = usvs, {None: 0}
        self.idx, self.val = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.float32)]
        self.sense: List[Optional[str]] = [None]    # the meaning that a row is the point of, in whatever form
        self.compared = {0: 0}                      # row -> its place in ``pairs``, for the rows that whole words have
        self._pairs: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._there: Optional[tuple] = None         # the same on the device in use
        n = len(usvs.sense_ids)
        df = np.bincount(usvs.sense_axis_idx, minlength=len(usvs.axes)).astype(np.float64)
        self.weight = np.log((n + 1.0) / (df + 1.0)).astype(np.float32)         # an axis that few meanings lie on says more

    def row(self, sense: Optional[str]) -> int:
        if sense not in self.at:
            at = self.usvs.sparse(sense)
            if at is None:
                return 0
            self._new(sense, *at)
        return self.at[sense]

    def mix(self, rows: Sequence[int], share: Sequence[float]) -> int:
        """The point between several meanings, for comparing words whose meaning is open."""
        key = (tuple(rows), tuple(round(float(s), 3) for s in share))
        if key not in self.at:
            total: Dict[int, float] = {}
            for r, s in zip(rows, share):
                for a, v in zip(self.idx[r], self.val[r]):
                    total[int(a)] = total.get(int(a), 0.0) + s * float(v)
            axes = sorted(total)
            self._new(key, np.array(axes, dtype=np.int64), np.array([total[a] for a in axes], dtype=np.float32))
        return self.at[key]

    def also(self, row: int, dims: Dict[str, float]) -> int:
        """The point of a meaning in a form that says something more ("walked": walk, and before now)."""
        key = (row, tuple(sorted(dims.items())))
        if key not in self.at:
            total = {int(a): float(v) for a, v in zip(self.idx[row], self.val[row])}
            for d, v in dims.items():
                a = self.usvs._axis_index[d]
                total[a] = total.get(a, 0.0) + v
            axes = sorted(total)
            self._new(key, np.array(axes, dtype=np.int64), np.array([total[a] for a in axes], dtype=np.float32))
        return self.at[key]

    def lexicon(self, name: str, dims: Dict[str, float]) -> int:
        key = ("lexicon", name, tuple(sorted(dims.items())))
        if key not in self.at:
            axes = sorted((self.usvs._axis_index[a], v) for a, v in dims.items())
            self._new(key, np.array([a for a, _ in axes], dtype=np.int64), np.array([v for _, v in axes], dtype=np.float32))
        return self.at[key]

    def compare(self, row: int) -> int:
        self.compared.setdefault(row, len(self.compared))
        return row

    def _new(self, key, idx, val) -> None:
        self.at[key] = len(self.idx)
        self.sense.append(key if isinstance(key, str) else self.sense[key[0]] if isinstance(key[0], int) else None)
        self.idx.append(np.asarray(idx, dtype=np.int64))
        self.val.append(np.asarray(val, dtype=np.float32))

    def pairs(self) -> Tuple[np.ndarray, np.ndarray]:
        """(closeness [R, R], share of the column's point that lies within the row's [R, R]) for all words known by now."""
        n, old = len(self.compared), 0 if self._pairs is None else len(self._pairs[0])
        if old < n:
            from scipy import sparse
            rows = list(self.compared)
            ptr = np.concatenate([[0], np.cumsum([len(self.idx[r]) for r in rows])])
            m = sparse.csr_matrix((np.concatenate([self.val[r] for r in rows]), np.concatenate([self.idx[r] for r in rows]), ptr), shape=(n, len(self.weight)))
            w = m @ sparse.diags(self.weight)
            size = np.sqrt(np.asarray(w.multiply(w).sum(1)).ravel()) + 1e-9
            pos = w.maximum(0).tocsr()
            on, whole = (m > 0).astype(np.float32).tocsr(), (np.asarray(pos.sum(1)).ravel() + 1e-9).astype(np.float32)
            size, w, wt, pt = size.astype(np.float32), w.tocsr(), w.T.tocsr(), pos.T.tocsr()
            close, within = np.empty((n, n), dtype=np.float16), np.empty((n, n), dtype=np.float16)       # half the room: there are as many words as in the stories
            for lo in range(0, n, 1000):
                hi = min(n, lo + 1000)
                close[lo:hi] = (w[lo:hi] @ wt).toarray() / size[lo:hi, None] / size[None, :]
                within[lo:hi] = (on[lo:hi] @ pt).toarray() / whole[None, :]
            self._pairs = close, within
        return self._pairs


    def pairs_on(self, device) -> Tuple[torch.Tensor, torch.Tensor]:
        now = self.pairs()
        if self._there is None or self._there[0] is not now or self._there[1] != str(device):
            self._there = now, str(device), tuple(torch.from_numpy(x).to(device) for x in now)
        return self._there[2]


@dataclass
class Graph:
    """What the mind has in reach, as arrays. Node 0 is the thinker itself; then the lexicon's answers; then the words."""
    meanings: np.ndarray        # [all meanings of all words] rows of Points
    share: np.ndarray           # how common each is (those of a word sum to 1)
    whose: np.ndarray           # which word it is a meaning of
    mixed: np.ndarray           # [N] the row that stands for all of them together
    rel: np.ndarray
    name: np.ndarray            # [N] 1 for a name
    asked: np.ndarray           # [N] 1 for the words of the question
    parent: np.ndarray
    stmt: np.ndarray            # [N] which statement, -1 for none
    ident: np.ndarray           # [N] the same number for the same name, and for the same word that nobody has explained yet; -1 for all that means something
    words: List[str]
    nodes: List[Optional[Node]] = field(default_factory=list)       # [N] the word itself, as it stands in its tree: what is written about it goes by its spelling
    how: int = -1               # the right answer, while training
    what: Optional[np.ndarray] = None
    guess: bool = False         # asks for a word, so that a guess is possible
    # where every word may hang: [edges, 4] child, parent (-1 for none), relation, way; [ways] its word and its weight
    edges: Optional[np.ndarray] = None
    of: Optional[np.ndarray] = None
    weight: Optional[np.ndarray] = None
    meant: Optional[np.ndarray] = None      # [all meanings] the same for what a word means
    right: Optional[np.ndarray] = None      # [readings] while training, where people marked the right one: 1 for it


class Grapher:
    """Trees -> Graph. Only bookkeeping: nothing is left out, nothing is chosen. Where a word may hang on several others, or be several
    things, all of them are there with their weights (``Tree.open``, ``Node.also``)."""

    def __init__(self, usvs, answers: Sequence[Tuple[str, Dict[str, float]]]):
        self.points = Points(usvs)
        self.answers = [(w, self.points.compare(self.points.lexicon(w, d))) for w, d in answers]
        self._open: Dict[tuple, tuple] = {}

    def part(self, lemma: str, senses: tuple, form: tuple) -> Tuple[tuple, tuple]:
        """(what a word may mean as one part of speech, in its form; how common each is). Without a meaning, what the form says is all there is."""
        key = lemma, senses, form
        if key not in self._open:
            from .memory import usual
            rows = [self.points.row(s) for s in senses] or [0]
            self._open[key] = tuple(self.points.also(r, dict(form)) if form else r for r in rows), usual(lemma, senses) if senses else (1.0,)
        return self._open[key]

    def meaning(self, n: Node) -> Tuple[list, list, int]:
        """(everything the word may mean, how likely each is, the point between them all)"""
        name, form = n.kind == KIND_NAME, tuple(sorted(n.form.items()))
        if (name or not n.senses and not form) and not n.also:
            return [], [], 0
        parts = [(1.0 - sum(x[0] for x in n.also), self.part(n.lemma, () if name else tuple(n.senses), () if name else form)),
                 *((q, self.part(lemma, tuple(senses), tuple(sorted(said.items())))) for q, lemma, senses, said in n.also if senses)]
        total, called = sum(q for q, _p in parts), sum(x[0] for x in n.also if not x[2])
        rows, share = [r for _q, (rs, _s) in parts for r in rs], [q * p / (total + called) for q, (_r, ps) in parts for p in ps]
        if called:                      # perhaps a name: that it has no meaning is one of the choices
            rows, share = [*rows, 0], [*share, called / (total + called)]
        if name or not n.senses and not form:           # most likely a name: like nothing, for all we know
            return rows, share, 0
        # For how like two words are, the parts of speech count in quarters: exact shares would make every single word of a story a point
        # of its own, and all points are compared with all others.
        rough = [(round(4 * q / total), p) for q, p in parts]
        if not any(q for q, _p in rough):
            rough = [(1, max(parts, key=lambda x: x[0])[1])]
        near = [(r, q * x) for q, (rs, ps) in rough if q for r, x in zip(rs, ps)]
        return rows, share, self.points.compare(near[0][0] if len(near) == 1 else self.points.mix([r for r, _x in near], [x / sum(q for q, _p in rough) for _r, x in near]))

    def __call__(self, story: Sequence[Tree], question: Tree) -> Graph:
        rows, nodes = [((), (), 0, 0, 0, 0, -1, -1, -1, "")], [None] * (1 + len(self.answers))
        for w, r in self.answers:
            rows.append(((r,), (1.0,), r, 0, 0, 0, -1, -1, -1, w))
        names: Dict[tuple, int] = {}
        edges, of, weight = [], [], []
        for s, t in enumerate([*story, question]):
            pos: Dict[int, int] = {}
            place: Dict[int, int] = {}          # the word's number in the sentence -> its node
            up: Dict[int, tuple] = {}
            for n, _d, p in walk(t.root):
                k = pos[id(n)] = len(rows)
                nodes.append(n)
                if n.token_index is not None and n.implied is None:
                    place[n.token_index] = k
                m, share, mixed = self.meaning(n)
                up[k] = (pos[id(p)] if p is not None else -1, REL_ID.get(n.rel, 0))
                rows.append((m, share, mixed, up[k][1], int(n.kind == KIND_NAME), int(t is question), up[k][0], s,
                             names.setdefault((n.lemma, n.kind == KIND_NAME), len(names)) if n.kind == KIND_NAME or is_open(n.senses) else -1, n.lemma))
            may: Dict[int, List[tuple]] = {}
            for word, head, rel, p in t.open:
                if word in place:
                    may.setdefault(place[word], []).append((head, rel, p))
            for k, link in up.items():
                ways = {link: 1.0}
                if k in may:                    # the first is the link it has in the tree, as that was finished
                    (_h, _r, p), *others = may[k]
                    ways = {link: p}
                    for head, rel, p in others:
                        if head < 0 or head in place:
                            to = (place[head] if head >= 0 else -1, REL_ID.get(rel, 0))
                            if to[0] != k:
                                ways[to] = ways.get(to, 0.0) + p
                total = sum(ways.values())
                for (head, rel), p in ways.items():
                    edges.append((k, head, rel, len(of)))
                    of.append(k)
                    weight.append(p / total)
        c = list(zip(*rows))
        # kept small: a word has thirty places and relations, and there are tens of thousands of these in memory at once
        few = (lambda x: x.astype(np.int16 if x.size == 0 or x.max() < 2 ** 15 else np.int32))
        return Graph(np.array([r for m in c[0] for r in m], dtype=np.int32), np.array([p for m in c[1] for p in m], dtype=np.float16),
                     few(np.repeat(np.arange(len(rows)), [len(m) for m in c[0]])), *(np.array(x, dtype=np.int32) for x in c[2:9]), list(c[9]), nodes,
                     edges=few(np.array(edges, dtype=np.int32).reshape(-1, 4)), of=few(np.array(of, dtype=np.int32)), weight=np.array(weight, dtype=np.float16))


class Batch:
    def __init__(self, gs: Sequence[Graph], points: Points, device="cpu", dials: Optional[torch.Tensor] = None):
        """``dials`` [B, 2], from 0 to 1: how much a mistake costs, and how much time there is. In the middle where nothing is said."""
        B, N = len(gs), max(len(g.words) for g in gs)
        self.graphs, self.n = gs, N
        self.dials = torch.full((B, 2), 0.5, device=device) if dials is None else dials.to(device).float().expand(B, 2)
        size = np.array([len(g.words) for g in gs])
        here = np.arange(N)[None, :] < size[:, None]
        to = (lambda a: torch.from_numpy(a).to(device, non_blocking=True))

        def pad(name, fill=0, dtype=np.int64):
            out = np.full((B, N, *getattr(gs[0], name).shape[1:]), fill, dtype=dtype)
            out[here] = np.concatenate([getattr(g, name) for g in gs])
            return out
        meanings = np.concatenate([g.meanings for g in gs])
        used, inv = np.unique(meanings, return_inverse=True)
        self.axis, self.value = to(np.concatenate([points.idx[r] for r in used])), to(np.concatenate([points.val[r] for r in used]))
        self.start = to(np.concatenate([[0], np.cumsum([len(points.idx[r]) for r in used])[:-1]]).astype(np.int64))
        self.meanings, self.share = to(inv.reshape(-1).astype(np.int64)), to(np.concatenate([g.share for g in gs]).astype(np.float32))
        self.whose = to(np.concatenate([g.whose.astype(np.int64) + k * N for k, g in enumerate(gs)]).astype(np.int64))              # its word, numbered through the batch
        self.rel, self.name, self.asked = to(pad("rel")), to(pad("name")), to(pad("asked"))
        place = np.vectorize(points.compared.__getitem__, otypes=[np.int64])
        mixed, parent, stmt, ident = to(place(pad("mixed"))), to(pad("parent", -1)), to(pad("stmt", -1)), to(pad("ident", -1))
        # readings, numbered through the batch; edges with the place of their child and parent
        first = np.cumsum([0, *(len(g.of) for g in gs)])
        e = np.concatenate([np.concatenate([np.full((len(g.edges), 1), k), g.edges[:, :3], g.edges[:, 3:].astype(np.int64) + first[k]], 1) for k, g in enumerate(gs)]).astype(np.int64)
        self.e_batch, self.e_child, self.e_parent, self.e_rel, self.e_way = (to(x.copy()) for x in e.T)
        stmts = np.cumsum([0, *(len(g.words) for g in gs)])         # the ways of one word are one choice
        self.way_of, self.n_choices = to(np.concatenate([g.of.astype(np.int64) + stmts[k] for k, g in enumerate(gs)]).astype(np.int64)), int(stmts[-1])
        self.way_batch = to(np.concatenate([np.full(len(g.of), k) for k, g in enumerate(gs)]).astype(np.int64))
        self.way_weight = to(np.concatenate([g.weight for g in gs]).astype(np.float32))
        self.way_right = to(np.concatenate([g.right if g.right is not None else np.zeros(len(g.of), dtype=np.float32) for g in gs]).astype(np.float32))
        self.marked = torch.zeros(self.n_choices, device=device).index_add(0, self.way_of, self.way_right) > 0
        self.meant = to(np.concatenate([g.meant if g.meant is not None else np.zeros(len(g.share), dtype=np.float32) for g in gs]).astype(np.float32))
        self.told = torch.zeros(B * N, device=device).index_add(0, self.whose, self.meant) > 0
        self.asks_reading = bool(self.marked.any() or self.told.any())
        up = parent[:, :, None] == torch.arange(N, device=device)
        some = (stmt[:, :, None] >= 0) & (stmt[:, None, :] >= 0)
        same = (lambda x: (x[:, :, None] == x[:, None, :]) & (x[:, :, None] >= 0))
        close, within = points.pairs_on(device)
        real = (mixed[:, :, None] > 0) & (mixed[:, None, :] > 0)
        pick = (mixed[:, :, None], mixed[:, None, :])
        near, inside = close[pick].float() * real, within[pick].float() * real
        self.links = torch.stack([x.float() for x in (
            up, up.transpose(1, 2), same(parent), same(stmt), same(ident), (stmt[:, :, None] > stmt[:, None, :]) & some,
            (stmt[:, :, None] < stmt[:, None, :]) & some, near, inside, inside.transpose(1, 2))], 1)
        self.here = to(here)
        self.how = torch.tensor([g.how for g in gs], device=device)
        self.guess = torch.tensor([bool(g.guess) for g in gs], device=device)
        what = np.zeros((B, N), dtype=bool)
        for b, g in enumerate(gs):
            if g.what is not None:
                what[b, :len(g.words)] = g.what
        self.what = to(what)


def among(x: torch.Tensor, of: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax among those that belong to the same one of ``n``."""
    top = torch.full((n,), -1e9, device=x.device).scatter_reduce(0, of, x.detach(), "amax")
    y = (x - top[of]).exp()
    return y / torch.zeros(n, device=x.device).index_add(0, of, y)[of]


def NEVER(x: torch.Tensor) -> float:
    return torch.finfo(x.dtype).min / 2         # also where numbers are kept in 16 bits


class Look(nn.Module):
    """Every node looks at every node, in two ways at once: by vector math (whose point fits what I am after, with the links as a
    hint) and along the graph (what every kind of link brings me, which also tells that a link is missing)."""

    def __init__(self, width: int, heads: int, n_links: int, drop: float, along: int = 24):
        super().__init__()
        self.h, self.q, self.k, self.v = heads, nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.link = nn.Linear(n_links, heads, bias=False)
        self.out = nn.Linear(width, width)
        self.give, self.get = nn.Linear(width, n_links * along), nn.Linear(n_links * (along + 1), width)
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.drop = nn.Dropout(drop)

    def forward(self, x, links, here):
        """``links`` [B, kinds, N, N]"""
        B, N, W = x.shape
        y = self.n1(x)
        q, k, v = (f(y).view(B, N, self.h, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        s = q @ k.transpose(-1, -2) / (W // self.h) ** 0.5 + self.link(links.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        a = s.masked_fill(~here[:, None, None, :], NEVER(s)).softmax(-1)
        L = links.shape[1]
        n = links.sum(-1, keepdim=True)
        m = torch.cat([links @ self.give(y).view(B, N, L, -1).transpose(1, 2), n], -1) / (n + 1)
        x = x + self.drop(self.out((a @ v).transpose(1, 2).reshape(B, N, W)) + self.get(m.transpose(1, 2).reshape(B, N, -1)))
        return x + self.drop(self.ff(self.n2(x)))

    def keep(self, x):
        """What others need of these nodes to look at them: worked out once."""
        B, N, _W = x.shape
        y = self.n1(x)
        return (*(f(y).view(B, N, self.h, -1).transpose(1, 2) for f in (self.k, self.v)), self.give(y).view(B, N, self.link.in_features, -1).transpose(1, 2))

    def look(self, x, kept, links, here):
        """A few nodes ``x`` [B, R, W] look at all that is kept. ``links`` [B, kinds, R, N], ``here`` [B, N]"""
        B, R, W = x.shape
        k, v, give = kept
        y = self.n1(x)
        q = self.q(y).view(B, R, self.h, -1).transpose(1, 2)
        s = q @ k.transpose(-1, -2) / (W // self.h) ** 0.5 + self.link(links.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        a = s.masked_fill(~here[:, None, None, :], NEVER(s)).softmax(-1)
        n = links.sum(-1, keepdim=True)
        m = torch.cat([links @ give, n], -1) / (n + 1)
        x = x + self.drop(self.out((a @ v).transpose(1, 2).reshape(B, R, W)) + self.get(m.transpose(1, 2).reshape(B, R, -1)))
        return x + self.drop(self.ff(self.n2(x)))


@dataclass
class Out:
    how: torch.Tensor           # [T, B, answers] log-probability
    what: torch.Tensor          # [T, B, N] log-probability over the words
    stop: torch.Tensor          # [T, B] probability of stopping at each step (sums to 1)
    parts: torch.Tensor         # [T, B, thoughts, PARTS, N+T] what each thought points at
    tone: torch.Tensor          # [T, B, thoughts, function-word dimensions] each thought's own values
    ways: Sequence = ()         # after each time it read: how far it chose each reading [readings]
    means: Sequence = ()        # the same for what each word means [all meanings]
    redone: Sequence = ()       # how far it went back, each time that it could [B]
    says: Optional[torch.Tensor] = None     # [T, B, answers] what it thinks each answer is worth to say, given what it holds to be so and the dials


class Mind(nn.Module):
    def __init__(self, n_axes: int, own: Sequence[int], width: int = 160, heads: int = 8, layers: int = 2, drop: float = 0.1,
                 thoughts: int = 1, carry: bool = True, once: bool = False, back: int = 0, dials: bool = False):
        """``own``: the axes that function words lie on, all of them alike; a thought can have values there. ``thoughts``: how many
        are written in one step. ``carry``: whether what a node took in lasts to the next step. Without it only what was written
        lasts, so all reasoning stands in the graph. ``once``: the memory is read once, and a step works out only the thinker and
        its newest thoughts, which look at everything. A step then costs next to nothing, however long the story. It is not the same
        computation made faster: words no longer see the thoughts about them, unless it goes back.
        ``back``: after so many steps it may go back to what it read, with what it thinks by now, and choose again among the readings
        of every statement and the meanings of every word. How far it does is learned (``Mind.redo``).
        ``dials``: it is told how careful to be and how long it may think (``Batch.dials``), knows it from its first look on, and learns
        what to make of it (with ``once``)."""
        super().__init__()
        self.config = dict(width=width, heads=heads, layers=layers, drop=drop, thoughts=thoughts, carry=carry, once=once, back=back, dials=dials)
        self.register_buffer("own", torch.tensor(list(own)))
        self.point = nn.EmbeddingBag(n_axes, width, mode="sum")
        nn.init.normal_(self.point.weight, std=0.05)
        self.rel, self.name, self.asked = nn.Embedding(len(RELATIONS) + 1, width), nn.Embedding(2, width), nn.Embedding(2, width)
        self.thinker, self.thought = nn.Parameter(torch.randn(width) * 0.05), nn.Parameter(torch.randn(width) * 0.05)
        self.which_q, self.which_k = nn.Linear(width, width), nn.Linear(width, width)
        self.again = nn.Linear(width, width)
        self.layers = nn.ModuleList(Look(width, heads, len(LINKS) + 2 * PARTS, drop) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.part_q, self.part_k = nn.Linear(width, thoughts * PARTS * width), nn.Linear(width, width)
        self.part_v = nn.ModuleList(nn.Linear(width, width) for _ in range(PARTS))
        self.nothing = nn.Parameter(torch.zeros(PARTS))
        self.tone = nn.Linear(width, thoughts * len(self.own))
        self.how_q, self.how_k = nn.Linear(width, width), nn.Linear(width, width)
        self.sure = nn.Sequential(nn.Linear(2, width), nn.GELU(), nn.Linear(width, width))      # how sure it is of its word, for how it says it
        nn.init.zeros_(self.sure[2].weight), nn.init.zeros_(self.sure[2].bias)
        self.what_q, self.what_k = nn.Linear(width, width), nn.Linear(width, width)
        if back:
            self.way_c, self.way_p, self.way_r = nn.Linear(width, width), nn.Linear(width, width), nn.Embedding(len(RELATIONS) + 1, width)
            self.redo = nn.Linear(width, 1)
            nn.init.normal_(self.way_r.weight, std=0.02)
            nn.init.zeros_(self.way_c.weight), nn.init.zeros_(self.way_c.bias)          # it begins by trusting the encoder
            nn.init.constant_(self.redo.bias, 1.0)
        self.dial: Optional[nn.Linear] = None
        if dials:
            assert once                 # the other way of working through a story has none
            self.dial = nn.Linear(2, width)
            self.dare = nn.Sequential(nn.Linear(2 * width + 2, width), nn.GELU(), nn.Linear(width, width))      # from what it holds to be so to what it says
            nn.init.zeros_(self.dare[2].weight), nn.init.zeros_(self.dare[2].bias)      # it begins by saying what is likeliest
        self.stop = nn.Linear(width, 1)
        nn.init.constant_(self.stop.bias, -1.0)

    def forward(self, b: Batch, steps: int, answers: int, write: bool = True) -> Out:
        if self.config.get("once"):
            return self.read_once(b, steps, answers, write)
        B, N = b.rel.shape
        dev = b.rel.device
        K = self.config["thoughts"]
        T = N + steps * K
        each = self.point(b.axis, b.start, per_sample_weights=b.value)[b.meanings]          # [meanings, W]
        whole = (lambda share: torch.zeros(B * N, each.shape[1], device=dev).index_add(0, b.whose, each.float() * share[:, None]).view(B, N, -1))
        frame = self.rel(b.rel) + self.name(b.name) + self.asked(b.asked)
        first = frame + whole(b.share)
        x0 = torch.cat([first, self.thought.expand(B, steps * K, -1)], 1)
        x0 = torch.cat([self.thinker.expand(B, 1, -1), x0[:, 1:]], 1)
        links = torch.zeros(B, len(LINKS) + 2 * PARTS, T, T, device=dev)
        links[:, :len(LINKS), :N, :N] = b.links
        here = torch.cat([b.here, torch.zeros(B, steps * K, dtype=torch.bool, device=dev)], 1)
        x, going, outs = x0, torch.ones(B, device=dev), []
        words = b.here & (b.rel > 0)
        for t in range(steps):
            y = x + self.again(x0) if self.config["carry"] else x0
            for layer in self.layers:       # while training, worked out again on the way back instead of kept: a third of the memory
                y = checkpoint(layer, y, links, here, use_reentrant=False) if self.training else layer(y, links, here)
            x = y
            z = self.norm(x)
            me = z[:, 0]
            if t == 0:                          # which meaning of each word: seen in context, weighed with how common it is
                s = (self.which_q(z[:, :N]).reshape(B * N, -1)[b.whose] * self.which_k(each)).sum(-1).float() / z.shape[-1] ** 0.5 + torch.log(b.share + 1e-6)
                x0 = torch.cat([x0[:, :1], (frame + whole(among(s, b.whose, B * N)))[:, 1:], x0[:, N:]], 1)
            what = (self.what_q(me)[:, None] * self.what_k(z[:, :N])).sum(-1) / z.shape[-1] ** 0.5
            what = F.log_softmax(what.masked_fill(~words, NEVER(what)), -1)
            how = self.say(me, self.how_k(z[:, 1:1 + answers]), what)
            stop = torch.sigmoid(self.stop(me)[:, 0]) if t + 1 < steps else torch.ones(B, device=dev)
            # the thought
            q = self.part_q(me).view(B, K * PARTS, -1)
            s = torch.einsum("bpw,bnw->bpn", q, self.part_k(z)) / z.shape[-1] ** 0.5
            s = s.masked_fill(~here[:, None, :], NEVER(s))
            s = torch.cat([s[:, :, 1:], self.nothing.repeat(K)[None, :, None].expand(B, -1, 1)], -1).softmax(-1)
            at = torch.cat([torch.zeros(B, K * PARTS, 1, device=dev), s[:, :, :-1]], -1).view(B, K, PARTS, T)       # the thinker is no part of a thought
            tone = torch.sigmoid(self.tone(me) - 2.0).view(B, K, -1)
            outs.append((how, what, going * stop, at, tone))
            going = going * (1 - stop)
            if write and t + 1 < steps:
                i, j = N + t * K, N + (t + 1) * K
                v = self.thought + tone @ self.point.weight[self.own] + sum(f(at[:, :, p] @ x0) for p, f in enumerate(self.part_v))
                x0 = torch.cat([x0[:, :i], v, x0[:, j:]], 1)
                x = torch.cat([x[:, :i], v, x[:, j:]], 1)
                links, here = links.clone(), here.clone()
                here[:, i:j] = True
                links[:, len(LINKS):len(LINKS) + PARTS, i:j] = at.transpose(1, 2)
                links[:, len(LINKS) + PARTS:, :, i:j] = at.permute(0, 2, 3, 1)
        return Out(*(torch.stack(c) for c in zip(*outs)))

    def say(self, me, how_k, what) -> torch.Tensor:
        """How to say it, knowing how sure the word is."""
        top = what.max(-1, keepdim=True).values.detach()
        q = self.how_q(me) + self.sure(torch.cat([top.exp(), top], -1).to(me.dtype))
        return F.log_softmax((q[:, None] * how_k).sum(-1) / me.shape[-1] ** 0.5, -1)

    def dares(self, me, how_k, how, b: Batch) -> torch.Tensor:
        """What each answer would be worth to say, by what it holds to be so and the dials; it says the one worth most. It is learned beside
        the thinking and changes nothing of it: a mind paid for hedging while it still knows little learns to hedge and never leaves it (rounds 9, 10)."""
        now, me, how_k = how.detach().exp(), me.detach(), how_k.detach()
        q = self.dare(torch.cat([me, now.to(me.dtype).unsqueeze(1).bmm(how_k)[:, 0], b.dials.to(me.dtype)], -1))
        return now + (q[:, None] * how_k).sum(-1).float() / me.shape[-1] ** 0.5

    def ways(self, z, b: Batch) -> torch.Tensor:
        """How well each place that a word may have fits what is known by now [ways]."""
        c = self.way_c(z)
        fit = (c @ self.way_p(z).transpose(1, 2))[b.e_batch, b.e_child, b.e_parent.clamp(min=0)].float() * (b.e_parent >= 0)
        fit = (fit + (c @ self.way_r.weight.t().to(c.dtype))[b.e_batch, b.e_child, b.e_rel].float()) / z.shape[-1] ** 0.5
        return torch.zeros(len(b.way_of), device=z.device).index_add(0, b.e_way, fit)

    def tied(self, chosen, b: Batch, rel) -> Tuple[torch.Tensor, torch.Tensor]:
        """(links up, down and between siblings [B, 3, N, N], relation of every word [B, N, W]) with every reading as real as it is chosen."""
        B, N = b.rel.shape
        w = chosen[b.e_way]
        has = b.e_parent >= 0
        up = torch.zeros(B, N, N, device=w.device).index_put((b.e_batch[has], b.e_child[has], b.e_parent[has]), w[has], accumulate=True)
        r = torch.zeros(B, N, len(rel.weight), device=w.device).index_put((b.e_batch, b.e_child, b.e_rel), w, accumulate=True) @ rel.weight
        return torch.stack([up, up.transpose(1, 2), up @ up.transpose(1, 2)], 1), r + rel(torch.zeros_like(b.rel)) * (b.rel == 0)[..., None]

    def read_once(self, b: Batch, steps: int, answers: int, write: bool) -> Out:
        B, N = b.rel.shape
        dev, K, back = b.rel.device, self.config["thoughts"], self.config.get("back", 0)
        T, root = N + steps * K, self.norm.normalized_shape[0] ** 0.5
        each = self.point(b.axis, b.start, per_sample_weights=b.value)[b.meanings]
        plain, words = self.name(b.name) + self.asked(b.asked), b.here & (b.rel > 0)
        whole = (lambda share: torch.zeros(B * N, each.shape[1], device=dev).index_add(0, b.whose, each.float() * share[:, None]).view(B, N, -1))
        dials = self.dial is not None
        thinker = self.thinker.expand(B, 1, -1) + (self.dial(b.dials)[:, None] if self.dial is not None else 0.0)

        def read(way, share, thoughts, at, how_far):
            """Everything once more, thoughts included; after the first layer it chooses, by ``how_far`` of the way from what it had chosen."""
            R = thoughts.shape[1]
            here = torch.cat([b.here, b.here.new_ones(B, R)], 1)

            def lay(way, share):
                tied, rel = self.tied(way, b, self.rel)
                links = torch.cat([tied, b.links[:, 3:]], 1)
                links = F.pad(links, (0, R, 0, R, 0, 2 * PARTS))
                if R:
                    side = links.new_zeros(B, 2 * PARTS, N + R, N + R)
                    side[:, :PARTS, N:] = at[..., :N + R].transpose(1, 2)
                    side[:, PARTS:, :, N:] = at[..., :N + R].permute(0, 2, 3, 1)
                    links = torch.cat([links[:, :len(LINKS)], side], 1)
                x = plain + rel + whole(share)
                return links, torch.cat([thinker, x[:, 1:], thoughts], 1)
            links, x = lay(way, share)
            before, kept = x, []
            for i, layer in enumerate(self.layers):
                if i == 1:                      # which meaning of each word, which reading of each statement: seen in context, weighed with how common it is
                    z = self.norm(x)
                    s = (self.which_q(z[:, :N]).reshape(B * N, -1)[b.whose] * self.which_k(each)).sum(-1).float() / root + torch.log(b.share + 1e-6)
                    share = share + how_far[b.whose // N] * (among(s, b.whose, B * N) - share)
                    if back:
                        way = way + how_far[b.way_batch] * (among(torch.log(b.way_weight + 1e-6) + self.ways(z[:, :N], b), b.way_of, b.n_choices) - way)
                    links, now = lay(way, share)
                    x, before = x + now - before, now
                kept.append(layer.keep(x))
                x = checkpoint(layer.look, x, kept[-1], links, here, use_reentrant=False) if self.training and R else layer.look(x, kept[-1], links, here)
            return way, share, before, kept, self.norm(x), here
        nothing = self.thought.new_zeros(B, 0, self.thought.shape[0])
        way, share, x0, kept, z, here = read(b.way_weight, b.share, nothing, None, torch.ones(B, device=dev))
        going, outs, thoughts, pointed, ways, means, redone, says = torch.ones(B, device=dev), [], nothing, [], [way], [share], [], []
        me, part_k = z[:, 0], self.part_k(z)
        how_k, what_k = self.how_k(z[:, 1:1 + answers]), self.what_k(z[:, :N])
        for t in range(steps):
            what = (self.what_q(me)[:, None] * what_k).sum(-1) / root
            what = F.log_softmax(what.masked_fill(~words, NEVER(what)), -1)
            how = self.say(me, how_k, what)
            stop = torch.sigmoid(self.stop(me)[:, 0]) if t + 1 < steps else torch.ones(B, device=dev)
            if dials:
                says.append(self.dares(me, how_k, how, b))
                if not self.training:       # it stops when it has more likely stopped than not; there is no thinking after that
                    stop = torch.where(going * (1 - stop) < 0.5, torch.ones_like(stop), stop)
            q = self.part_q(me).view(B, K * PARTS, -1)
            s = q @ part_k.transpose(1, 2) / root
            s = s.masked_fill(~here[:, None, :], NEVER(s))
            s = torch.cat([s[:, :, 1:], self.nothing.repeat(K)[None, :, None].expand(B, -1, 1).to(s.dtype)], -1).softmax(-1)
            at = torch.cat([torch.zeros_like(s[:, :, :1]), s[:, :, :-1]], -1).view(B, K, PARTS, -1)
            tone = torch.sigmoid(self.tone(me) - 2.0).view(B, K, -1)
            full = F.pad(at, (0, T - at.shape[-1]))
            outs.append((how, what, going * stop, full, tone))
            going = going * (1 - stop)
            if t + 1 == steps or dials and not self.training and not bool(going.any()):
                break
            new = self.thought + tone @ self.point.weight[self.own] + sum(f(at[:, :, p] @ x0) for p, f in enumerate(self.part_v)) if write else nothing
            R = new.shape[1]
            thoughts = torch.cat([thoughts, new], 1)
            pointed.append(full[:, :R])
            if back and (t + 1) % back == 0:    # back to what it read, as far as it finds that worth it
                far = torch.sigmoid(self.redo(me)[:, 0]).float()
                redone.append(far)
                way, share, x0, kept, z, here = read(way, share, thoughts, torch.cat(pointed, 1), far)
                ways.append(way), means.append(share)
                me, part_k = z[:, 0], self.part_k(z)
                how_k, what_k = self.how_k(z[:, 1:1 + answers]), self.what_k(z[:, :N])
                continue
            y = torch.cat([thinker, new], 1)
            rows = torch.cat([y.new_zeros(B, 1, 2 * PARTS, at.shape[-1]), F.pad(at, (0, 0, 0, PARTS))[:, :R]], 1).transpose(1, 2)
            rows = F.pad(rows, (0, R, 0, 0, len(LINKS), 0))     # nothing links to the newest yet; they see each other by attention
            here = torch.cat([here, here.new_ones(B, R)], 1)
            for i, layer in enumerate(self.layers):
                kept[i] = tuple(torch.cat([a, c[:, :, 1:]], 2) for a, c in zip(kept[i], layer.keep(y)))
                y = layer.look(y, kept[i], rows, here)
            z = self.norm(y)
            me, x0, part_k = z[:, 0], torch.cat([x0, new], 1), torch.cat([part_k, self.part_k(z[:, 1:])], 1)
        return Out(*(torch.stack(c) for c in zip(*outs)), ways=ways, means=means, redone=redone, says=torch.stack(says) if says else None)

    def loss(self, o: Out, b: Batch, thrift: float = 0.01, usual_stop: float = 0.25, honest: Optional[Tuple[int, int]] = None,
             worth: Optional[torch.Tensor] = None, haste: float = 0.03, dialled: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """Right answers, wherever it stops; a small price for not stopping about where most puzzles need.
        ``honest`` (the answer that claims, the answer that does not): for questions that ask for a word (``b.guess``) it learns how likely the
        word it points at is right, whatever word that is. To be sure and wrong costs most. What to do with that chance is settled
        by what a mistake costs. ``worth`` [2, said, so]: with dials, what an answer is worth at either end of the first; it learns what
        each would have earned. A step costs ``haste`` at the one end of the second and nothing at the other.
        ``dialled``: how much the price of time counts by now. With a price on time from the first moment it learned never to think (round 9)."""
        how = -o.how.gather(2, b.how.clamp(min=0)[None, :, None].expand(len(o.how), -1, 1))[..., 0]
        asks = b.what.any(-1)
        what = -torch.logsumexp(o.what.masked_fill(~b.what[None], -1e9), -1).masked_fill(~asks[None], 0.0)
        if honest is not None:
            hit = b.what[None].expand_as(o.what).gather(2, o.what.argmax(-1, keepdim=True))[..., 0]
            how = torch.where(b.guess[None], -torch.where(hit, o.how[..., honest[0]], o.how[..., honest[1]]), how)
        if o.says is not None:
            so = b.how.clamp(min=0)[None].expand(len(o.how), -1)
            if honest is not None:
                so = torch.where(b.guess[None], torch.where(hit, honest[0], honest[1]), so)
            table = (worth[0] + b.dials[:, 0, None, None] * (worth[1] - worth[0])).transpose(1, 2)        # [B, so, said]
            gain = table[torch.arange(len(b.how), device=so.device)[None], so]
            pay = (F.smooth_l1_loss(o.says, gain.float(), reduction="none").mean(-1) * o.stop.detach()).sum(0)       # it has no say in how long to think
        t = torch.arange(len(o.stop), device=o.stop.device)
        prior = usual_stop * (1 - usual_stop) ** t
        prior = prior / prior.sum()
        kl = (o.stop * (torch.log(o.stop + 1e-9) - torch.log(prior)[:, None])).sum(0)
        extra = thrift * kl.mean() + sum(0.1 * thrift * r.mean() for r in o.redone)         # going back has a small price too
        if o.says is not None:
            extra = extra + pay[b.how >= 0].sum() / max(1, len(b.how))
            extra = extra + dialled * haste * ((1 - b.dials[:, 1]) * (o.stop * t[:, None]).sum(0)).mean()
        if b.asks_reading:              # where people marked how a statement is to be read
            for chosen, right, of, at in ((o.ways, b.way_right, b.way_of, b.marked), (o.means, b.meant, b.whose, b.told)):
                if at.any():
                    mass = [torch.zeros(len(at), device=w.device).index_add(0, of, w.float() * right)[at] for w in chosen]
                    extra = extra - 3.0 * sum(torch.log(m + 1e-6).mean() for m in mass) / max(1, len(mass))
        return ((how + what) * o.stop).sum(0)[b.how >= 0].sum() / max(1, len(b.how)) + extra, (how + what).mean(1).detach()

    @torch.no_grad()
    def answers(self, o: Out, worth: Optional[torch.Tensor] = None, believed: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(how [B], its probability, word [B], step it most likely stopped at). ``worth`` [said, so]: say what is worth most, given how
        likely each answer is, instead of the likeliest (``data/worth.json``). One that has dials has learned what to say, and is not asked again.
        ``believed``: what it holds to be so, whatever it would say."""
        how = (o.how.exp() * o.stop[..., None]).sum(0)
        what = (o.what.exp() * o.stop[..., None]).sum(0)
        i = ((o.says * o.stop[..., None]).sum(0) if o.says is not None and not believed else how if worth is None else how @ worth.t()).argmax(-1)
        return i, how.gather(1, i[:, None])[:, 0], what, o.stop.argmax(0)

    # ---- files: axes by name, so a rebuilt USVS keeps what was learned
    def save(self, path, usvs, meta: Optional[dict] = None) -> None:
        st = self.state_dict()
        w = st.pop("point.weight")
        used = torch.nonzero(w.abs().sum(1) > 0)[:, 0]
        st.pop("own")
        torch.save({"config": self.config, "state": {k: v.half() for k, v in st.items() if k != "tone.weight" and k != "tone.bias"},
                    "tone": (st["tone.weight"].half(), st["tone.bias"].half()), "own": [usvs.axes[i] for i in self.own.tolist()],
                    "axes": [usvs.axes[i] for i in used.tolist()], "point": w[used].half(), "meta": meta or {}}, path)

    @classmethod
    def load(cls, path, usvs) -> Tuple["Mind", dict]:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(len(usvs.axes), function_axes(usvs), **ck["config"])
        w = torch.zeros_like(m.point.weight)
        for a, v in zip(ck["axes"], ck["point"].float()):
            if a in usvs._axis_index:
                w[usvs._axis_index[a]] = v
        lacks = {k.split(".")[0] for k in m.state_dict()} - {k.split(".")[0] for k in ck["state"]} - {"point", "own", "tone"}
        assert lacks <= {"sure"}, f"{path} has no weights for {lacks}"        # "sure" begins at nothing: a model from before it says what it said
        st = {**m.state_dict(), **{k: v.float() for k, v in ck["state"].items()}, "point.weight": w}
        old = {a: i for i, a in enumerate(ck["own"])}
        for i, j in enumerate(m.own.tolist()):
            for k in range(m.config["thoughts"]):
                if usvs.axes[j] in old:
                    to, at = k * len(m.own) + i, k * len(old) + old[usvs.axes[j]]
                    st["tone.weight"][to], st["tone.bias"][to] = (x[at].float() for x in ck["tone"])
        m.load_state_dict(st)
        return m.eval(), ck["meta"]


def function_axes(usvs) -> List[int]:
    """The axes that are named after no dictionary relation: those that function words lie on."""
    return [i for i, a in enumerate(usvs.axes) if ":" not in a]


def worth_of(kind: str) -> torch.Tensor:
    import json
    return torch.tensor(json.loads((Path(__file__).resolve().parents[2] / "data" / "worth.json").read_text(encoding="utf-8"))[kind], dtype=torch.float32)


def answers_of(lang: str) -> List[Tuple[str, Dict[str, float]]]:
    """The words the language's lexicon file has for yes, no, maybe and not known, with their points."""
    import json
    path = Path(__file__).resolve().parents[3] / "quantum_parser" / "lexicons" / f"{lang}.json"
    with open(path, encoding="utf-8") as f:
        return [(w, d) for w, d in json.load(f)["answers"]]
