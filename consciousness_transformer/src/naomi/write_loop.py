"""The WRITE loop: each step reads the live statements, then writes one, answers, or abstains.

The web *is* the state. Nothing is carried between steps except what was written, so every intermediate thought
is a stored statement with its premises, open to inspection. A step is:

1. read    - a few rounds of attention over the nodes of all live statements, biased by the links between them
             (tree edges, same statement, same referent or variable, USVS closeness);
2. choose  - WRITE, ANSWER or ABSTAIN;
3. write   - point at the premises, then at a head concept, then at (relation, node) arguments. Every part is a
             pointer to something already in the web, so there is nothing to make up;
4. check   - naomi.statements labels the result verified or hypothesis and sets its confidence.

See dev/design/THOUGHT_LOOP_DESIGN.md.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .statements import (ASSERTABLE, STATUS_STATED, STATUS_HYPOTHESIS, Operators, Statement, ThoughtWeb, answer_nodes, identity,
                         is_operator, open_senses, sense_of, view)
from .senses import settle
from .tree import compact, walk
from .types import KIND_NAME, REL_ROOT, Answer, Node, Tree

WRITE, ANSWER, ABSTAIN = 0, 1, 2
MAX_PREMISES = 5            # including the stop slot
MAX_ARGS = 4                # including the stop slot
N_FLAGS = 7
N_LINKS = 8
LINK_START = 4.0
MAX_PAIR_TABLE = 4096       # concepts; above this, closeness is computed per batch instead of once
NEG = -1e9
VEC_REAL, VEC_RANDOM, VEC_NO_OPERATORS = "real", "random", "random_operators"


# ------------------------------------------------------------------ vectors
class SenseTable:
    """Meaning vectors by row, operator dimensions kept apart. Row 0 is empty (names, operators, unknown words).

    ``mode`` is the USVS control (design E0): ``random`` swaps every concept for a random point with as many
    nonzeros; ``random_operators`` swaps the named dimensions for a random code per word. Identity survives in
    both cases, meaning does not.
    """

    def __init__(self, usvs, mode: str = VEC_REAL, seed: int = 0):
        self.usvs, self.mode, self.seed = usvs, mode, seed
        self.ops = Operators(usvs)
        self.dim = len(usvs.axes)
        self.rows: Dict[str, int] = {}
        self.idx: List[np.ndarray] = [np.zeros(0, dtype=np.int64)]
        self.val: List[np.ndarray] = [np.zeros(0, dtype=np.float32)]
        self._op_rand: Dict[bytes, np.ndarray] = {}
        self._dense: Optional[torch.Tensor] = None
        self._used: Optional[torch.Tensor] = None
        self._pairs = None                      # (table it was computed from, closeness, containment)

    def __len__(self) -> int:
        return len(self.idx)

    def _rng(self, key: str) -> np.random.Generator:
        return np.random.default_rng([self.seed, *key.encode()])

    def row(self, n: Node) -> int:
        s = sense_of(n)
        if n.kind == KIND_NAME or s is None or is_operator(n):
            return 0
        if s not in self.rows:
            v = self.usvs.sense_dense(s)
            if v is None or not v.any():
                self.rows[s] = 0
            else:
                ix = np.flatnonzero(v)
                val = v[ix].astype(np.float32)
                if self.mode == VEC_RANDOM:
                    g = self._rng(s)
                    ix, val = np.sort(g.choice(self.dim, len(ix), replace=False)), g.standard_normal(len(ix)).astype(np.float32)
                self.rows[s] = len(self.idx)
                self.idx.append(ix)
                self.val.append(val / np.linalg.norm(val))
                self._dense = None
        return self.rows[s]

    def operator_dims(self, n: Node) -> np.ndarray:
        d = self.ops.dims(n)
        if self.mode != VEC_NO_OPERATORS or not d.any():
            return d
        key = sense_of(n)
        if key not in self._op_rand:
            self._op_rand[key] = (self._rng(key).random(len(d)) < 0.08).astype(np.float32)
        return self._op_rand[key]

    def dense(self, rows: torch.Tensor, device) -> torch.Tensor:
        """The requested rows as a dense matrix on ``device``. The whole table is kept there once built."""
        if self._dense is None or self._dense.device != torch.device(device):
            m = torch.zeros((len(self.idx), self.dim), dtype=torch.float32)
            for i, (ix, v) in enumerate(zip(self.idx, self.val)):
                m[i, torch.from_numpy(ix)] = torch.from_numpy(v)
            self._dense = m.to(device)
            self._used = torch.from_numpy(np.unique(np.concatenate(self.idx))).to(device)
        return self._dense[rows]

    def project(self, rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """rows @ weight.T, skipping axes that no concept in the table has."""
        v = self.dense(rows, weight.device)
        return v[:, self._used] @ weight[:, self._used].T

    def pairs(self, rows: torch.Tensor, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """[R, R] closeness of the requested rows, and how much of each row's meaning lies within each column's."""
        def both(v):
            return v @ v.T, (v * v) @ (v != 0).to(v.dtype).T

        v = self.dense(rows, device)
        if len(self) > MAX_PAIR_TABLE:
            return both(v)
        if self._pairs is None or self._pairs[0] is not self._dense:
            self._pairs = (self._dense, *both(self._dense))
        pick = (rows[:, None], rows[None, :])
        return self._pairs[1][pick], self._pairs[2][pick]


# ------------------------------------------------------------------ web -> arrays
@dataclass
class WebArrays:
    """One web plus its question, flattened. Node 0 is the thought token; it belongs to no statement."""
    vec: np.ndarray             # [N] row in the sense table
    ops: np.ndarray             # [N, A] operator dimensions of the node
    scope: np.ndarray           # [N, A] operator dimensions above it
    rel: np.ndarray             # [N]
    flags: np.ndarray           # [N, N_FLAGS]
    stmt: np.ndarray            # [N] index into sids; the question gets len(sids); node 0 gets -1
    parent: np.ndarray          # [N] node index or -1
    ident: np.ndarray           # [N] equal numbers mean the same referent, instance, variable or concept
    roots: np.ndarray           # [S] root node of each statement
    general: np.ndarray         # [S] conditional statement
    sids: List[int]
    nodes: List[Optional[Node]] = field(repr=False, default_factory=list)


class Featurizer:
    def __init__(self, table: SenseTable, relations: Sequence[str]):
        self.table, self.ops = table, table.ops
        self.rel_id = {r: i + 1 for i, r in enumerate(relations)}      # 0 = unknown

    def __call__(self, web: ThoughtWeb, question: Tree) -> WebArrays:
        ops, zero = self.ops, np.zeros(len(self.ops.axes), dtype=np.float32)
        items = web.live()
        vec, od, sc, rel, fl, st, par, idn = [0], [zero], [zero], [0], [[0.0] * N_FLAGS], [-1], [-1], [-1]
        nodes: List[Optional[Node]] = [None]
        roots, general, codes = [], [], {}
        for k, s in enumerate([*items, None]):
            tree = question if s is None else s.tree
            gen = s is not None and s.parts(ops) is not None
            sid = -1 if s is None else s.sid
            if s is not None:
                roots.append(len(nodes))
                general.append(gen)
            pos: Dict[int, int] = {}
            base = [float(s is None), float(gen), float(s is not None and s.status != STATUS_STATED),
                    float(s is not None and s.status == STATUS_HYPOTHESIS), 1.0 if s is None else s.confidence]
            for n, _d, p in walk(tree.root):
                i = len(nodes)
                pos[id(n)] = i
                pi = pos[id(p)] if p is not None else -1
                nodes.append(n)
                vec.append(self.table.row(n))
                d = self.table.operator_dims(n)
                od.append(d)
                sc.append(np.maximum(sc[pi], od[pi]) if pi >= 0 else zero)
                rel.append(self.rel_id.get(n.rel, 0))
                fl.append(base + [float(n.kind == KIND_NAME), float(n.instance is not None)])
                st.append(k)
                par.append(pi)
                idn.append(codes.setdefault(identity(n, sid, ops), len(codes)))
        return WebArrays(np.array(vec), np.stack(od), np.stack(sc), np.array(rel), np.array(fl, dtype=np.float32), np.array(st),
                         np.array(par), np.array(idn), np.array(roots, dtype=np.int64), np.array(general, dtype=bool),
                         [s.sid for s in items], nodes)


@dataclass
class Target:
    """The right move, in the coordinates of a WebArrays."""
    action: int
    premises: List[int] = field(default_factory=list)              # statement indices, general statement first
    head: Optional[np.ndarray] = None                              # [N] bool: any of these nodes is right
    args: List[Tuple[int, np.ndarray]] = field(default_factory=list)   # (relation id, [N] bool)
    answer: Optional[np.ndarray] = None                            # [N] bool


def write_target(a: WebArrays, tree: Tree, premises: Sequence[int], fz: Featurizer) -> Target:
    """Express a statement as pointers. Every node with the right identity counts, as they all mean the same."""
    codes = {}
    for i in range(1, len(a.nodes)):
        s = a.stmt[i]
        codes.setdefault(identity(a.nodes[i], a.sids[s] if s < len(a.sids) else -1, fz.ops), a.ident[i])

    def where(n: Node) -> np.ndarray:
        return a.ident == codes[identity(n, -1, fz.ops)]

    order = {sid: k for k, sid in enumerate(a.sids)}
    return Target(WRITE, [order[p] for p in premises], where(tree.root),
                  [(fz.rel_id[c.rel], where(c)) for c in tree.root.children])


def answer_target(a: WebArrays, spots: Sequence[Tuple[int, int]]) -> Target:
    want = {(a.sids.index(sid), t) for sid, t in spots}
    return Target(ANSWER, answer=np.array([n is not None and (a.stmt[i], n.token_index) in want for i, n in enumerate(a.nodes)]))


@dataclass
class Batch:
    vec: torch.Tensor
    ops: torch.Tensor
    scope: torch.Tensor
    rel: torch.Tensor
    flags: torch.Tensor
    stmt: torch.Tensor
    parent: torch.Tensor
    ident: torch.Tensor
    pad: torch.Tensor           # [B, N] True where there is a node
    roots: torch.Tensor         # [B, S]
    spad: torch.Tensor          # [B, S] True where there is a statement
    grounded: torch.Tensor      # [B, N] nodes an answer may come from
    action: Optional[torch.Tensor] = None
    prem: Optional[torch.Tensor] = None         # [B, P] statement index, S = stop, -1 = no loss
    head: Optional[torch.Tensor] = None         # [B, N]
    arel: Optional[torch.Tensor] = None         # [B, A] relation id, 0 = stop, -1 = no loss
    aptr: Optional[torch.Tensor] = None         # [B, A, N]
    answer: Optional[torch.Tensor] = None       # [B, N]

    def to(self, device) -> "Batch":
        return Batch(**{f.name: (v.to(device, non_blocking=True) if isinstance(v := getattr(self, f.name), torch.Tensor) else v)
                        for f in fields(self)})


def collate(items: Sequence[WebArrays], targets: Optional[Sequence[Target]] = None, anywhere: bool = False) -> Batch:
    """``anywhere`` lets the answer point into general statements too (used by the no-writes baseline)."""
    b, n, s = len(items), max(len(a.vec) for a in items), max(1, max(len(a.roots) for a in items))
    k = items[0].ops.shape[1]

    def grid(name, fill=0):
        out = np.full((b, n), fill, dtype=np.int64)
        for i, a in enumerate(items):
            x = getattr(a, name)
            out[i, :len(x)] = x
        return torch.from_numpy(out)

    ops, scope, flags = np.zeros((b, n, k), np.float32), np.zeros((b, n, k), np.float32), np.zeros((b, n, N_FLAGS), np.float32)
    pad, grounded = np.zeros((b, n), bool), np.zeros((b, n), bool)
    roots, spad = np.zeros((b, s), np.int64), np.zeros((b, s), bool)
    for i, a in enumerate(items):
        m = len(a.vec)
        ops[i, :m], scope[i, :m], flags[i, :m], pad[i, :m] = a.ops, a.scope, a.flags, True
        roots[i, :len(a.roots)], spad[i, :len(a.roots)] = a.roots, True
        ok = np.append(np.ones_like(a.general) if anywhere else ~a.general, [False, False])   # question, thought token
        grounded[i, :m] = ok[a.stmt]
    t = torch.from_numpy
    out = Batch(grid("vec"), t(ops), t(scope), grid("rel"), t(flags), grid("stmt", -2), grid("parent", -1), grid("ident", -2),
                t(pad), t(roots), t(spad), t(grounded))
    if targets is None:
        return out
    prem, arel = np.full((b, MAX_PREMISES), -1, np.int64), np.full((b, MAX_ARGS), -1, np.int64)
    head, answer, aptr = np.zeros((b, n), bool), np.zeros((b, n), bool), np.zeros((b, MAX_ARGS, n), bool)
    for i, g in enumerate(targets):
        if g.action == WRITE:
            if len(g.premises) >= MAX_PREMISES or len(g.args) >= MAX_ARGS:
                raise ValueError("Statement has more premises or arguments than the writer can express")
            prem[i, :len(g.premises)], prem[i, len(g.premises)] = g.premises, s
            arel[i, :len(g.args)], arel[i, len(g.args)] = [r for r, _ in g.args], 0
            head[i, :len(g.head)] = g.head
            for j, (_r, w) in enumerate(g.args):
                aptr[i, j, :len(w)] = w
        elif g.action == ANSWER:
            answer[i, :len(g.answer)] = g.answer
    out.action = torch.tensor([g.action for g in targets])
    out.prem, out.head, out.arel, out.aptr, out.answer = t(prem), t(head), t(arel), t(aptr), t(answer)
    return out


# ------------------------------------------------------------------ the network
class LinkedAttention(nn.Module):
    """Self-attention over the web whose scores also depend on how two nodes are linked."""

    def __init__(self, width: int, heads: int, drop: float, attn_drop: float):
        super().__init__()
        self.h, self.drop = heads, attn_drop
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.link = nn.Linear(N_LINKS, heads)
        # Start each head on one kind of link. To stand out among N nodes a link needs a score near log N; from a
        # near-zero start that takes thousands of steps, and names, which have no meaning point, can only be told
        # apart through their links. All of it stays trainable.
        with torch.no_grad():
            self.link.weight.zero_()
            self.link.bias.zero_()
            for k in range(max(heads, N_LINKS)):
                self.link.weight[k % heads, k % N_LINKS] = LINK_START
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * width, width))

    def forward(self, x, links, pad):
        b, n, w = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.h, w // self.h).permute(2, 0, 3, 1, 4)
        bias = self.link(links).permute(0, 3, 1, 2).masked_fill(~pad[:, None, None, :], NEG)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype), dropout_p=self.drop if self.training else 0.0)
        x = x + self.out(y.transpose(1, 2).reshape(b, n, w))
        return x + self.ff(self.n2(x))


class WriteLoop(nn.Module):
    def __init__(self, d_axes: int, n_ops: int, relations: Sequence[str], width: int = 128, layers: int = 4, heads: int = 4,
                 drop: float = 0.1, attn_drop: float = 0.1):
        super().__init__()
        self.config = dict(d_axes=d_axes, n_ops=n_ops, relations=list(relations), width=width, layers=layers, heads=heads, drop=drop, attn_drop=attn_drop)
        self.relations = list(relations)
        self.concept = nn.Linear(d_axes, width, bias=False)
        nn.init.normal_(self.concept.weight, std=1.0 / width ** 0.5)
        self.op_in, self.scope_in = nn.Linear(n_ops, width, bias=False), nn.Linear(n_ops, width, bias=False)
        self.rel_in, self.flag_in = nn.Embedding(len(self.relations) + 1, width), nn.Linear(N_FLAGS, width)
        self.thought = nn.Parameter(torch.randn(width) * 0.02)
        self.n_in = nn.LayerNorm(width)
        self.layers = nn.ModuleList([LinkedAttention(width, heads, drop, attn_drop) for _ in range(layers)])
        self.n_out = nn.LayerNorm(width)
        self.act = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 3))
        self.cell = nn.GRUCell(width, width)
        self.start = nn.Embedding(2, width)                                 # begin premises, begin content
        self.stop = nn.Parameter(torch.randn(width) * 0.02)
        self.cited = nn.Parameter(torch.randn(width) * 0.02)                # marks nodes of the chosen premises
        self.reread = LinkedAttention(width, heads, drop, attn_drop)                   # look again with the chosen general statement in mind
        self.q_prem, self.k_prem = nn.Linear(width, width), nn.Linear(width, width)
        self.q_head, self.q_arg, self.k_node = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.q_ans, self.k_ans = nn.Linear(width, width), nn.Linear(width, width)
        self.rel_out = nn.Linear(width, len(self.relations) + 1)            # 0 = stop

    # -- reading
    def read(self, b: Batch, table: SenseTable) -> Tuple[torch.Tensor, torch.Tensor]:
        """Node states [B, N, W] and the links they were read with."""
        uniq, inv = torch.unique(b.vec, return_inverse=True)
        x = table.project(uniq, self.concept.weight)[inv] + self.op_in(b.ops) + self.scope_in(b.scope) + self.rel_in(b.rel) + self.flag_in(b.flags)
        x = self.n_in(torch.cat([self.thought.expand(len(x), 1, -1), x[:, 1:]], dim=1))
        links = self.links(b, *table.pairs(uniq, b.vec.device), inv)
        for layer in self.layers:
            x = layer(x, links, b.pad)
        return self.n_out(x), links

    @staticmethod
    def links(b: Batch, close: torch.Tensor, inside: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
        """[B, N, N, N_LINKS]: how each node (row) is linked to each other node (column)."""
        n = b.vec.shape[1]
        at = torch.arange(n, device=b.vec.device)
        up = b.parent[:, :, None] == at[None, None, :]
        same_stmt = b.stmt[:, :, None] == b.stmt[:, None, :]
        same_id = (b.ident[:, :, None] == b.ident[:, None, :]) & (b.ident[:, :, None] >= 0)
        sibling = (b.parent[:, :, None] == b.parent[:, None, :]) & (b.parent[:, :, None] >= 0)
        pick = (inv[:, :, None], inv[:, None, :])
        return torch.stack([up.float(), up.transpose(1, 2).float(), sibling.float(), same_stmt.float(), same_id.float(),
                            (same_id & ~same_stmt).float(), close[pick].float(), inside[pick].float()], dim=-1)

    # -- writing
    @staticmethod
    def _score(q, keys, ok):
        return (torch.einsum("bw,bnw->bn", q, keys) / keys.shape[-1] ** 0.5).float().masked_fill(~ok, NEG)

    def _premise_keys(self, h, b):
        roots = torch.gather(h, 1, b.roots[..., None].expand(-1, -1, h.shape[-1]))
        rep = torch.cat([roots, self.stop.expand(len(h), 1, -1)], dim=1)
        return rep, self.k_prem(rep), torch.cat([b.spad, torch.ones_like(b.spad[:, :1])], dim=1)

    def _cite(self, h, b, chosen):
        """Mark the nodes of the chosen premises. ``chosen`` is [B, S] bool."""
        in_prem = torch.gather(torch.cat([chosen, torch.zeros_like(chosen[:, :2])], 1), 1,
                               torch.where(b.stmt < 0, torch.full_like(b.stmt, chosen.shape[1]), b.stmt.clamp(max=chosen.shape[1])))
        return h + in_prem[..., None].to(h.dtype) * self.cited, in_prem

    @staticmethod
    def _example(hc, right, cited):
        """State of one of several equal nodes: the first within the cited premises, else the first. Training and running
        must continue from the same copy, or a right choice leads to a state the writer never saw."""
        return hc[torch.arange(len(hc), device=hc.device), (right.float() + (right & cited).float()).argmax(-1)]

    def _look_again(self, h, links, b, first):
        one = F.one_hot(first, b.spad.shape[1] + 1)[:, :-1].bool()
        return self.n_out(self.reread(self._cite(h, b, one)[0], links, b.pad))

    def loss(self, b: Batch, table: SenseTable) -> Tuple[torch.Tensor, Dict[str, float]]:
        h, links = self.read(b, table)
        t = h[:, 0]
        act = self.act(t).float()
        parts = {"ACTION": F.cross_entropy(act, b.action)}
        good = {"ACTION": (act.argmax(-1) == b.action)}
        is_w, is_a = b.action == WRITE, b.action == ANSWER

        def pointer(logits, right, on):
            lp = torch.log_softmax(logits, -1)
            nll = -torch.logsumexp(lp.masked_fill(~right, NEG), -1)
            hit = right.gather(1, logits.argmax(-1, keepdim=True)).squeeze(1)
            return (nll * on).sum() / on.sum().clamp_min(1), hit | ~on

        if is_a.any():
            parts["ANSWER"], good["ANSWER"] = pointer(self._score(self.q_ans(t), self.k_ans(h), b.grounded & b.pad), b.answer, is_a)
        if is_w.any():
            rep, keys, ok = self._premise_keys(h, b)
            s = self.cell(self.start.weight[0].expand_as(t), t)
            tot, right_p = 0.0, torch.ones_like(is_w)
            for j in range(MAX_PREMISES):
                on = b.prem[:, j] >= 0
                want = b.prem[:, j].clamp_min(0)
                l, hit = pointer(self._score(self.q_prem(s), keys, ok), F.one_hot(want, keys.shape[1]).bool(), on)
                tot, right_p = tot + l, right_p & hit
                s = torch.where(on[:, None], self.cell(rep[torch.arange(len(s), device=s.device), want], s), s)
                if j == 0:
                    h = self._look_again(h, links, b, want)
                    rep, keys, ok = self._premise_keys(h, b)
            parts["PREMISES"], good["PREMISES"] = tot, right_p
            chosen = torch.zeros((len(t), keys.shape[1] + 1), dtype=torch.bool, device=t.device)
            chosen.scatter_(1, torch.where(b.prem < 0, torch.full_like(b.prem, keys.shape[1]), b.prem), True)
            hc, cited = self._cite(h, b, chosen[:, :keys.shape[1] - 1])
            nk = self.k_node(hc)

            s = self.cell(self.start.weight[1].expand_as(t), s)
            parts["HEAD"], good["HEAD"] = pointer(self._score(self.q_head(s), nk, b.pad), b.head, is_w)
            s = self.cell(self._example(hc, b.head, cited), s)
            tot, right_a = 0.0, torch.ones_like(is_w)
            for j in range(MAX_ARGS):
                on = b.arel[:, j] >= 0
                want = b.arel[:, j].clamp_min(0)
                rl = self.rel_out(s).float()
                tot = tot + (F.cross_entropy(rl, want, reduction="none") * on).sum() / on.sum().clamp_min(1)
                right_a &= (rl.argmax(-1) == want) | ~on
                s = torch.where(on[:, None], self.cell(self.rel_in(want), s), s)
                l, hit = pointer(self._score(self.q_arg(s), nk, b.pad), b.aptr[:, j], on & (want > 0))
                tot, right_a = tot + l, right_a & hit
                s = torch.where((on & (want > 0))[:, None], self.cell(self._example(hc, b.aptr[:, j], cited), s), s)
            parts["ARGS"], good["ARGS"] = tot, right_a
        total = sum(parts.values())
        stats = {k.lower(): float(v.float().mean()) for k, v in good.items()} if not self.training else {}
        return total, stats

    @torch.no_grad()
    def act_greedy(self, b: Batch, table: SenseTable, loose: Optional[torch.Tensor] = None):
        """Best move per web: action [B], premises [B, P], head [B], args [B, A, 2], answer [B].

        ``loose`` [B] bool: draw this web's premises, head and arguments from the model's own distribution instead."""
        def best(x):
            if loose is None or not loose.any():
                return x.argmax(-1)
            u = torch.rand_like(x.float()).clamp(1e-9, 1 - 1e-9)
            return (x.float() + torch.where(loose[:, None], -torch.log(-torch.log(u)), torch.zeros_like(u))).argmax(-1)

        h, links = self.read(b, table)
        t = h[:, 0]
        rows = torch.arange(len(t), device=t.device)
        action = self.act(t).argmax(-1)
        ans = self._score(self.q_ans(t), self.k_ans(h), b.grounded & b.pad).argmax(-1)
        rep, keys, ok = self._premise_keys(h, b)
        ok, stop = ok.clone(), keys.shape[1] - 1
        s = self.cell(self.start.weight[0].expand_as(t), t)
        prem, done = [], torch.zeros_like(action, dtype=torch.bool)
        chosen = torch.zeros_like(ok)
        for _ in range(MAX_PREMISES):
            live = ~done
            c = torch.where(done, torch.full_like(action, stop), best(self._score(self.q_prem(s), keys, ok)))
            done = done | (c == stop)
            chosen[rows, c] = True
            ok[rows, c] = c == stop                 # a premise is cited once
            prem.append(c)
            s = torch.where(live[:, None], self.cell(rep[rows, c], s), s)
            if len(prem) == 1:
                h = self._look_again(h, links, b, c)
                rep, keys, _ = self._premise_keys(h, b)
        hc, cited = self._cite(h, b, chosen[:, :stop])

        def follow(node):
            return self._example(hc, (b.ident == b.ident[rows, node][:, None]) & b.pad, cited)

        nk = self.k_node(hc)
        s = self.cell(self.start.weight[1].expand_as(t), s)
        head = best(self._score(self.q_head(s), nk, b.pad))
        s = self.cell(follow(head), s)
        args, done = [], torch.zeros_like(action, dtype=torch.bool)
        for _ in range(MAX_ARGS):
            r = torch.where(done, torch.zeros_like(action), best(self.rel_out(s)))
            done = done | (r == 0)
            s = torch.where(~done[:, None], self.cell(self.rel_in(r), s), s)
            a = best(self._score(self.q_arg(s), nk, b.pad))
            s = torch.where(~done[:, None], self.cell(follow(a), s), s)
            args.append(torch.stack([r, a], -1))
        return action, torch.stack(prem, 1), head, torch.stack(args, 1), ans

    # -- saving: columns are matched by axis name, because two builds of USVS can order their axes differently
    def save(self, path, usvs, **extra) -> None:
        torch.save({"CONFIG": self.config, "STATE": self.state_dict(), "AXES": list(usvs.axes), "FINGERPRINT": usvs.fingerprint, **extra}, path)

    @classmethod
    def load(cls, path, usvs, device="cpu") -> Tuple["WriteLoop", dict]:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        state, old, new = blob["STATE"], blob["AXES"], list(usvs.axes)
        if old != new:
            at = {a: i for i, a in enumerate(old)}
            w = torch.zeros((state["concept.weight"].shape[0], len(new)))
            hit = [(i, at[a]) for i, a in enumerate(new) if a in at]
            w[:, [i for i, _ in hit]] = state["concept.weight"][:, [j for _, j in hit]]
            state["concept.weight"] = w
            named_old, named = [a for a in old if ":" not in a], [a for a in new if ":" not in a]
            for k in ("op_in.weight", "scope_in.weight"):         # the named dimensions, also by name; one it never met says nothing
                if k in state:
                    v = torch.zeros((state[k].shape[0], len(named)))
                    for i, a in enumerate(named):
                        if a in named_old:
                            v[:, i] = state[k][:, named_old.index(a)]
                    state[k] = v
            warnings.warn(f"USVS build differs from the checkpoint's; matched {len(hit)} of {len(new)} axes by name", RuntimeWarning, stacklevel=2)
        m = cls(**{**blob["CONFIG"], "d_axes": len(new), "n_ops": sum(":" not in a for a in new)})
        m.load_state_dict(state)
        return m.to(device).eval(), blob


# ------------------------------------------------------------------ thinking
@dataclass
class Thought:
    """How one question was answered."""
    answer: Optional[Node]              # None = abstained
    statement: Optional[Statement]      # where the answer was read from
    steps: int
    written: List[int]
    guess: bool = False                 # the check held the answer back: it rested on a hypothesis, or did not fit the question
    stalled: bool = False               # ran out of steps or kept repeating itself


def _copy(n: Node, rel: str, idx: int) -> Node:
    return Node(rel, n.token, idx, n.lemma, n.pos, n.kind, list(n.senses), n.sense, instance=n.instance)


@torch.no_grad()
def think(model: WriteLoop, webs: Sequence[ThoughtWeb], questions: Sequence[Tree], fz: Featurizer, max_steps: int = 12,
          allow_guess: bool = False, anywhere: bool = False, batch_size: int = 128, retries: int = 0) -> List[Thought]:
    """Run the loop on many webs at once. Each web is extended in place with what the loop wrote.

    ``retries``: how often in a row a thought that fails the check is withdrawn and another one drawn from the model.
    After that the failed thought stays, marked as a hypothesis, as it does with 0. Retries do not count as steps."""
    model.eval()
    device = next(model.parameters()).device
    out: List[Optional[Thought]] = [None] * len(webs)
    written: List[List[int]] = [[] for _ in webs]
    steps, tries = [0] * len(webs), [0] * len(webs)
    while True:
        todo = [i for i, r in enumerate(out) if r is None and steps[i] < max_steps]
        if not todo:
            break
        for lo in range(0, len(todo), batch_size):
            part = todo[lo:lo + batch_size]
            arr = [fz(webs[i], questions[i]) for i in part]
            redraw = (torch.tensor([tries[i] > 0 for i in part], device=device),) if retries else ()
            act, prem, head, args, ans = (x.tolist() for x in model.act_greedy(collate(arr, anywhere=anywhere).to(device), fz.table, *redraw))
            for k, (i, a) in enumerate(zip(part, arr)):
                web, step = webs[i], steps[i] + 1
                steps[i] = step
                if act[k] == ABSTAIN or (act[k] == ANSWER and (ans[k] >= len(a.nodes) or a.nodes[ans[k]] is None)):
                    out[i] = Thought(None, None, step, written[i])
                elif act[k] == ANSWER:
                    st = web.items[a.sids[a.stmt[ans[k]]]]
                    sure = st.status in ASSERTABLE and (st.sid, a.nodes[ans[k]].token_index) in answer_nodes(web, questions[i])
                    out[i] = Thought(a.nodes[ans[k]] if sure or allow_guess else None, st, step, written[i], guess=not sure)
                else:
                    root = _copy(a.nodes[head[k]] or a.nodes[1], REL_ROOT, 0)
                    for r, j in args[k]:
                        if r == 0:
                            break
                        if j and j < len(a.nodes):
                            root.children.append(_copy(a.nodes[j], model.relations[r - 1], len(root.children) + 1))
                    tree = Tree("", root)
                    again = tries[i] < retries
                    if web.find(tree) is not None:
                        if tries[i] and again:              # a redraw that repeats something known: draw once more
                            tries[i], steps[i] = tries[i] + 1, step - 1
                            continue
                        out[i] = Thought(None, None, step, written[i], stalled=True)
                        continue
                    cites = [a.sids[p] for p in prem[k] if p < len(a.sids)]
                    st = web.write(tree, cites)
                    if st.status == STATUS_HYPOTHESIS and again:
                        web.retract(st.sid)
                        tries[i], steps[i] = tries[i] + 1, step - 1
                        continue
                    tries[i] = 0
                    written[i].append(st.sid)
    return [r if r is not None else Thought(None, None, max_steps, written[i], stalled=True) for i, r in enumerate(out)]


READ_FIRST = (8, 16)        # look up this many statements, and more only if there is no answer yet
OTHER_READINGS = 4          # how many other readings are tried when the likeliest ones give no answer
READ_LIMIT = 32             # training webs hold about as many


def answer_from_memory(model: WriteLoop, memory, question: Tree, fz: Featurizer, max_steps: int = 12, keep: bool = True,
                       retries: int = 0, limit: Optional[int] = READ_LIMIT, others: Sequence[Tuple[Tree, float]] = ()) -> Answer:
    """Look up what bears on the question, think, and leave the verified thoughts, with their trace, in the working layer.

    ``limit=None`` reads the whole memory, as before lookup existed. The trace goes back to what was read from a source,
    also through thoughts kept from earlier questions.

    If the likeliest reading of what was looked up gives no answer, its other readings are tried, one sentence at a time (they
    exclude each other), then those of the question (``others``). Such an answer is as unsure as the reading it rests on, says
    so in its trace, and is not kept."""
    question, _rules = memory.ground(question)
    question, _sure, _links = memory.fill(question, memory.discourse().copy().read(question))
    if limit is None:
        return _answer(model, ThoughtWeb.from_memory(memory), memory, question, fz, max_steps, keep, retries)
    before, out = None, Answer(None, False)
    for size in sorted({min(limit, s) for s in (*READ_FIRST, limit)}):
        found = memory.index.find(question, size)
        if found.nids == before:            # a wider look brings nothing new
            break
        before = found.nids
        out = _answer(model, ThoughtWeb.from_memory(memory, only=found.nids), memory, question, fz, max_steps, keep, retries)
        out.looked_up, out.left_out = found.why, found.left_out
        if out.text is not None:
            return out
    for nid, k, ratio in memory.other_readings(before or ())[:OTHER_READINGS]:
        with memory.reading(nid, k):
            new = _answer(model, ThoughtWeb.from_memory(memory, only=before), memory, question, fz, max_steps, False, retries)
            if new.text is not None:
                new.trace.append(f"    with #{nid} read another way: {compact(memory.read_as(nid)[0])}")
                new.looked_up, new.left_out = out.looked_up, out.left_out
                return new
    for tree, p in others[:OTHER_READINGS]:
        new = answer_from_memory(model, memory, tree, fz, max_steps, False, retries, limit)
        if new.text is not None:
            new.score *= p
            new.trace.append(f"    with the question read another way ({p:.2f}): {compact(tree)}")
            return new
    return out


def _answer(model: WriteLoop, web: ThoughtWeb, memory, question: Tree, fz: Featurizer, max_steps: int, keep: bool, retries: int) -> Answer:
    if not web.items:
        return Answer(None, False)
    question = view(open_senses(question), web.ops)
    settle(web, question)
    (r,) = think(model, [web], [question], fz, max_steps, retries=retries)
    if keep:
        web.commit(memory)
    if r.answer is None:
        return Answer(None, False)
    sure, trace = r.statement.confidence, trace_lines(web, r.statement.sid, memory)
    for s in web.against(r.statement.sid):          # memory also says the opposite: say so, and be less sure
        sure *= 1.0 - s.confidence / (s.confidence + r.statement.confidence)
        trace.append(f"opposed by [{s.sid}] {s.confidence:.2f}: " + " ".join(n.token for n, _d, _p in walk(s.tree.root)))
    return Answer(r.answer.token, True, support=r.statement.tree, score=sure, trace=trace)


def trace_lines(web: ThoughtWeb, sid: int, memory=None) -> List[str]:
    def line(k, status, confidence, premises, tree):
        return f"[{k}] {status} {confidence:.2f} <- {list(premises)}: " + " ".join(n.token for n, _d, _p in walk(tree.root))

    out, older = [], []
    for s in web.trace(sid):
        out.append(line(s.sid, s.status, s.confidence, s.premises, s.tree))
        for x in s.refers.values():
            others = ", ".join(f"or {w} {p:.2f}" for w, p in x["instead"].items())
            out.append(f"    '{x['said']}' is {x['word']} ({x['sure']:.2f})" + (f", {others}" if others else ""))
        for m in web.meanings_used(s.bindings, [web.items[p] for p in s.premises]):
            if m in web.sure:
                out.append(f"    read as {m} ({web.sure[m]:.2f})")
        if memory is not None and s.memory_id is not None and not s.premises:
            older += [p for p in memory.trust_of(s.memory_id).premises if p not in older]
    for nid in older:                   # kept thoughts whose own premises were not looked up again
        for rec in memory.trace(nid):
            t = memory.trust_of(rec.nid)
            out.append(line(f"#{rec.nid}", t.status, t.confidence, (f"#{p}" for p in t.premises), rec.tree))
    return out
