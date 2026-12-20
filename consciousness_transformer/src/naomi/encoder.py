"""Learned encoder (stage A): text -> tree, as "for every word, its head and its relation".

The encoder's whole output is, for every non-punctuation token, one head (another token or ROOT)
and one structural relation label. Every token is a node by contract, so it cannot drop or invent
content. It never picks a word sense and never answers anything. Input features are language-neutral:
the tagger's part of speech, the tagger's structural subtypes (multi-hot), the USVS vector of the
token's candidate senses (mean of the top 3), a name flag; an optional hashed word identity
(off by default). No word list or pattern lives here.

Training signal is "unknown, not wrong": only tokens the parser really attached are supervised
(``supervision_from_tree``); tops of unconnected pieces and loose tokens carry no loss.

Index convention: positions are indices into the FULL token sequence (punctuation included). In score
matrices column 0 is the ROOT slot and column j+1 is token j.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .reader import _PUNCT_POS, FN_PREFIX, Reader, _wn_lemmas, _wn_senses, make_node, normalize
from .tree import walk
from .types import KIND_NAME, KIND_WORD, REL_ROOT, REL_UNATTACHED, Node, Tree

NEG = -1.0e9
TOP_SENSES = 3
SOURCE_ENCODER = "encoder"
BEFORE = "before"
AFTER = "after"

_GRAMMAR_UNLOADED = object()
_GRAMMAR_CACHE = _GRAMMAR_UNLOADED


def default_grammar_table():
    """Load and cache the grammar OrderTable from ``naomi.grammar`` (or None if unavailable)."""
    global _GRAMMAR_CACHE
    if _GRAMMAR_CACHE is _GRAMMAR_UNLOADED:
        try:
            from .grammar import derive_order_table, load_grammar
            _GRAMMAR_CACHE = derive_order_table(load_grammar())
        except Exception:
            _GRAMMAR_CACHE = None
    return _GRAMMAR_CACHE


# ----------------------------------------------------------------------------- token info and features
@dataclass
class TokenInfo:
    token: str
    pos: str
    subtypes: List[str] = field(default_factory=list)
    kind: str = "word"
    senses: List[str] = field(default_factory=list)
    lemma: str = ""

    @property
    def is_node(self) -> bool:
        return self.pos != _PUNCT_POS


def infos_from_sentence(reader: Reader, sentence: str) -> List[TokenInfo]:
    """Tag a raw sentence and look up lemmas / candidate senses exactly like the parser path does."""
    toks, pos, subs = reader.tag_full(normalize(sentence))
    out = []
    for i, t in enumerate(toks):
        if pos[i] == _PUNCT_POS:
            out.append(TokenInfo(t, pos[i], list(subs[i]), "word", [], t))
        else:
            n = make_node(REL_UNATTACHED, t, i, pos[i], None, subs[i], reader.lang)
            out.append(TokenInfo(t, pos[i], list(subs[i]), n.kind, list(n.senses), n.lemma))
    return out


def infos_from_record(reader: Reader, rec: dict) -> Optional[List[TokenInfo]]:
    """TokenInfo from a gold record (senses / lemma / kind from its tree, subtypes from the tagger)."""
    toks, pos, subs = reader.tag_full(normalize(rec["text"]))
    if [t for t, _ in rec["tokens"]] != toks:
        return None
    by_idx = {n.token_index: n for n, _, _ in walk(_tree(rec).root) if n.token_index is not None}
    out = []
    for i, t in enumerate(toks):
        n = by_idx.get(i)
        if n is None:
            out.append(TokenInfo(t, pos[i], list(subs[i]), "word", [], t))
        else:
            out.append(TokenInfo(t, pos[i], list(subs[i]), n.kind, list(n.senses), n.lemma))
    return out


def _tree(rec: dict) -> Tree:
    from .tree import tree_from_dict
    return tree_from_dict(rec["tree"])


@dataclass
class Feats:
    pos: np.ndarray        # [T] int
    subs: List[List[int]]  # per token, subtype ids
    meaning: np.ndarray    # [T] int row into the builder's table (row 0 = zeros)
    name: np.ndarray       # [T] float 0/1
    node: np.ndarray       # [T] bool (non-punctuation)
    hashed: np.ndarray     # [T] int word-identity bucket (used only if the model has hashing on)


def hash_bucket(tok: str, buckets: int) -> int:
    return zlib.crc32(tok.encode("utf-8")) % buckets if buckets else 0


class FeatureBuilder:
    """Turns TokenInfo lists into Feats. Holds the vocabularies and the meaning-vector table."""

    def __init__(self, usvs, pos_vocab: Dict[str, int], sub_vocab: Dict[str, int], hash_buckets: int = 0):
        self.usvs, self.pos_vocab, self.sub_vocab, self.hash_buckets = usvs, pos_vocab, sub_vocab, hash_buckets
        self.d_axes = len(usvs.axes)
        try:
            self._vec_fn = usvs.form_dense
            self._uses_form = True
        except AttributeError:
            self._vec_fn = usvs.sense_dense
            self._uses_form = False
        self._rows: Dict[tuple, int] = {(): 0}
        self._vecs: List[np.ndarray] = [np.zeros(self.d_axes, dtype=np.float32)]
        self._table: Optional[np.ndarray] = None

    def meaning_row(self, senses: Sequence[str], subtypes: Sequence[str] = ()) -> int:
        s_key = tuple(senses[:TOP_SENSES])
        if not s_key:
            return 0
        st_key = tuple(sorted(set(subtypes))) if (self._uses_form and subtypes) else ()
        key = (s_key, st_key) if st_key else s_key
        r = self._rows.get(key)
        if r is None:
            if self._uses_form:
                vs = [v for v in (self._vec_fn(s, st_key) for s in s_key) if v is not None]
            else:
                vs = [v for v in (self._vec_fn(s) for s in s_key) if v is not None]
            if not vs:
                r = 0
            else:
                self._vecs.append(np.mean(vs, axis=0).astype(np.float32))
                r = len(self._vecs) - 1
            self._rows[key] = r
            self._table = None
        return r

    @property
    def table(self) -> np.ndarray:
        if self._table is None or len(self._table) != len(self._vecs):
            self._table = np.stack(self._vecs)
        return self._table

    def vectors(self, row_ids: Sequence[int]) -> np.ndarray:
        """Dense meaning vectors for the given row indices without forcing a full-table stack."""
        if self._table is not None and len(self._table) == len(self._vecs):
            return self._table[row_ids]
        return np.stack([self._vecs[int(i)] for i in row_ids])

    def build(self, infos: Sequence[TokenInfo]) -> Feats:
        unk_p = self.pos_vocab.get(None, 0)
        return Feats(
            pos=np.array([self.pos_vocab.get(t.pos, unk_p) for t in infos], dtype=np.int64),
            subs=[[self.sub_vocab[s] for s in t.subtypes if s in self.sub_vocab] for t in infos],
            meaning=np.array(
                [self.meaning_row(t.senses, t.subtypes) if t.is_node and t.kind != KIND_NAME else 0 for t in infos],
                dtype=np.int64),
            name=np.array([float(t.kind == KIND_NAME) for t in infos], dtype=np.float32),
            node=np.array([t.is_node for t in infos], dtype=bool),
            hashed=np.array([hash_bucket(t.token, self.hash_buckets) for t in infos], dtype=np.int64))


# ----------------------------------------------------------------------------- supervision ("unknown, not wrong")
@dataclass
class Supervision:
    head: List[int]       # per token: 0 = ROOT, j+1 = token j, -1 = no target
    rel: List[Optional[str]]
    sup: List[bool]       # True where the token is supervised (head and relation)
    unknown: List[bool]   # True for node tokens the parser did not attach (tops of pieces, loose tokens)
    connected: bool       # the parser produced one fully connected tree


def supervision_from_tree(tree: Tree, n_tokens: int) -> Supervision:
    head = [-1] * n_tokens
    rel: List[Optional[str]] = [None] * n_tokens
    sup = [False] * n_tokens
    unknown = [False] * n_tokens
    connected = tree.root.token_index is not None
    for n, _d, parent in walk(tree.root):
        i = n.token_index
        if i is None:
            continue
        if n.rel == REL_UNATTACHED:
            unknown[i] = True
            connected = False
        elif n.rel == REL_ROOT:                     # the main component's root (synthetic root's child or the root)
            head[i], rel[i], sup[i] = 0, REL_ROOT, True
        elif parent is not None and parent.token_index is not None:
            head[i], rel[i], sup[i] = parent.token_index + 1, n.rel, True
        else:                                       # no usable head: treat as unknown, never as a target
            unknown[i] = True
    if tree.root.token_index is None:
        connected = False
    return Supervision(head, rel, sup, unknown, connected)


# ----------------------------------------------------------------------------- the network
class EncoderNet(nn.Module):
    def __init__(self, n_pos: int, n_sub: int, n_rel: int, d_axes: int, d_in: int = 192, hidden: int = 128,
                 layers: int = 2, hash_buckets: int = 0, d_arc: int = 128, d_rel: int = 64, dropout: float = 0.3):
        super().__init__()
        self.hash_buckets = hash_buckets
        self.emb_pos = nn.Embedding(n_pos, 32)
        self.sub = nn.Linear(max(n_sub, 1), 32, bias=False)
        self.mean = nn.Linear(d_axes, 96)
        self.emb_hash = nn.Embedding(hash_buckets, 32) if hash_buckets else None
        d_cat = 32 + 32 + 96 + 1 + (32 if hash_buckets else 0)
        self.inp = nn.Linear(d_cat, d_in)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(d_in, hidden, layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        h2 = 2 * hidden
        self.arc_dep = nn.Sequential(nn.Linear(h2, d_arc), nn.ReLU(), nn.Dropout(dropout))
        self.arc_head = nn.Sequential(nn.Linear(h2, d_arc), nn.ReLU(), nn.Dropout(dropout))
        self.root_arc = nn.Parameter(torch.zeros(d_arc))
        self.U = nn.Parameter(torch.empty(d_arc, d_arc))
        nn.init.xavier_uniform_(self.U)
        self.head_bias = nn.Linear(d_arc, 1)
        self.rel_dep = nn.Sequential(nn.Linear(h2, d_rel), nn.ReLU(), nn.Dropout(dropout))
        self.rel_head = nn.Sequential(nn.Linear(h2, d_rel), nn.ReLU(), nn.Dropout(dropout))
        self.root_rel = nn.Parameter(torch.zeros(d_rel))
        self.rel_out = nn.Sequential(nn.Linear(3 * d_rel, d_rel), nn.ReLU(), nn.Linear(d_rel, n_rel))

    def encode(self, pos, subs, meaning, name, hashed, lengths):
        x = [self.emb_pos(pos), self.sub(subs), self.mean(meaning), name.unsqueeze(-1)]
        if self.emb_hash is not None:
            x.append(self.emb_hash(hashed))
        x = self.drop(torch.relu(self.inp(torch.cat(x, -1))))
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return out

    def arc_scores(self, H):
        """[B, T, T+1]: score of token i taking slot j (0 = ROOT, j+1 = token j) as its head."""
        d = self.arc_dep(H)
        h = self.arc_head(H)
        h = torch.cat([self.root_arc.expand(h.shape[0], 1, -1), h], 1)
        return torch.einsum("bid,de,bje->bij", d, self.U, h) + self.head_bias(h).transpose(1, 2)

    def rel_logits(self, H, b, dep, head):
        """Relation logits for (batch b, dependent position dep, head slot head) triples (1-D index tensors)."""
        d = self.rel_dep(H)[b, dep]
        hs = torch.cat([self.root_rel.expand(H.shape[0], 1, -1), self.rel_head(H)], 1)[b, head]
        return self.rel_out(torch.cat([d, hs, d * hs], -1))


def collate(items: Sequence[Feats], table, n_sub: int):
    B, T = len(items), max(len(f.pos) for f in items)
    d_axes = table.d_axes if isinstance(table, FeatureBuilder) else table.shape[1]
    pos = np.zeros((B, T), dtype=np.int64)
    subs = np.zeros((B, T, max(n_sub, 1)), dtype=np.float32)
    mean = np.zeros((B, T, d_axes), dtype=np.float32)
    name = np.zeros((B, T), dtype=np.float32)
    node = np.zeros((B, T), dtype=bool)
    hashed = np.zeros((B, T), dtype=np.int64)
    lens = np.zeros(B, dtype=np.int64)
    for b, f in enumerate(items):
        n = len(f.pos)
        pos[b, :n], name[b, :n], node[b, :n], hashed[b, :n], lens[b] = f.pos, f.name, f.node, f.hashed, n
        mean[b, :n] = table.vectors(f.meaning) if isinstance(table, FeatureBuilder) else table[f.meaning]
        for t, ids in enumerate(f.subs):
            subs[b, t, ids] = 1.0
    return {"pos": torch.from_numpy(pos), "subs": torch.from_numpy(subs), "meaning": torch.from_numpy(mean),
            "name": torch.from_numpy(name), "hashed": torch.from_numpy(hashed), "lengths": torch.from_numpy(lens),
            "node": torch.from_numpy(node)}


def head_mask(node: torch.Tensor) -> torch.Tensor:
    """[B, T, T+1] bool: True where slot j is an allowed head of token i (ROOT, or another node token)."""
    B, T = node.shape
    m = torch.zeros(B, T, T + 1, dtype=torch.bool)
    m[:, :, 0] = True
    m[:, :, 1:] = node.unsqueeze(1)
    m[:, torch.arange(T), torch.arange(T) + 1] = False
    return m


# ----------------------------------------------------------------------------- decoding (Chu-Liu/Edmonds)
def _find_cycle(heads: np.ndarray) -> Optional[List[int]]:
    n = len(heads)
    state = np.zeros(n, dtype=np.int8)
    for s in range(1, n):
        if state[s]:
            continue
        path, v = [], s
        while v != 0 and state[v] == 0:
            state[v] = 1
            path.append(v)
            v = int(heads[v])
        if v != 0 and state[v] == 1:
            return path[path.index(v):]
        for p in path:
            state[p] = 2
    return None


def edmonds(W: np.ndarray) -> np.ndarray:
    """Maximum spanning arborescence rooted at node 0. W[h, d] = score of head h for dependent d.
    Returns heads[d] (heads[0] = 0). Deterministic: ties resolve to the lowest index."""
    n = W.shape[0]
    W = W.copy()
    W[:, 0] = NEG
    np.fill_diagonal(W, NEG)
    best = W.argmax(0)
    best[0] = 0
    cyc = _find_cycle(best)
    if cyc is None:
        return best
    in_c = np.zeros(n, dtype=bool)
    in_c[cyc] = True
    others = [v for v in range(n) if not in_c[v]]
    m = len(others)
    c = m                                           # index of the contracted node
    W2 = np.full((m + 1, m + 1), NEG)
    W2[:m, :m] = W[np.ix_(others, others)]
    enter = np.zeros(m, dtype=np.int64)
    leave = np.zeros(m, dtype=np.int64)
    cyc_arr = np.array(cyc)
    base = W[best[cyc_arr], cyc_arr]
    for k, o in enumerate(others):
        gain = W[o, cyc_arr] - base
        a = int(gain.argmax())
        W2[k, c], enter[k] = gain[a], cyc_arr[a]
        lv = W[cyc_arr, o]
        a = int(lv.argmax())
        W2[c, k], leave[k] = lv[a], cyc_arr[a]
    sub = edmonds(W2)
    heads = best.copy()
    for k, o in enumerate(others):
        if k == 0:
            continue
        h2 = int(sub[k])
        heads[o] = leave[k] if h2 == c else others[h2]
    ho = int(sub[c])
    heads[enter[ho]] = others[ho]
    return heads


def tree_score(W: np.ndarray, heads: np.ndarray) -> float:
    return float(sum(W[heads[d], d] for d in range(1, len(heads))))


def decode_heads(W: np.ndarray) -> np.ndarray:
    """Single-root maximum arborescence. W is (n+1)x(n+1), node 0 = ROOT. Returns heads (heads[0] = 0).
    If the unconstrained solution has several ROOT children, each is tried as the only root."""
    n = W.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int64)
    heads = edmonds(W)
    roots = [d for d in range(1, n) if heads[d] == 0]
    if len(roots) <= 1:
        return heads
    best, best_s = None, None
    for r in roots:
        W2 = W.copy()
        W2[0, :] = NEG
        W2[0, r] = W[0, r]
        h = edmonds(W2)
        s = tree_score(W2, h)
        if best is None or s > best_s:
            best, best_s = h, s
    return best


# ----------------------------------------------------------------------------- tree construction
def build_tree(sentence: str, infos: Sequence[TokenInfo], heads: Dict[int, int], rels: Dict[int, str],
               source: str = SOURCE_ENCODER) -> Tree:
    """heads/rels keyed by token position; head 0 = ROOT else token position + 1. Exactly one root."""
    nodes = {i: Node(rel=rels[i], token=infos[i].token, token_index=i, lemma=infos[i].lemma or infos[i].token,
                     pos=infos[i].pos, kind=infos[i].kind, senses=list(infos[i].senses),
                     subtypes=list(infos[i].subtypes)) for i in heads}
    root = None
    for i, h in heads.items():
        if h == 0:
            nodes[i].rel = REL_ROOT
            root = nodes[i]
        else:
            nodes[h - 1].children.append(nodes[i])
    for n in nodes.values():
        n.children.sort(key=lambda c: c.token_index)
    if root is None:
        raise ValueError("no root")
    return Tree(sentence=sentence, root=root, source=source, diagnostics=[])


@dataclass
class Proposal:
    tree: Tree
    score: float
    heads: Dict[int, int]
    rels: Dict[int, str]


@dataclass(frozen=True)
class USVSNode:
    """Pure USVS node exposed to the Loop: meaning coordinates, referent ID, and role only."""
    id: int
    coords: Tuple[Tuple[int, float], ...]
    referent: Optional[int]
    role: str


@dataclass(frozen=True)
class USVSGraph:
    """Pure USVS graph representation of one reading (no tokens, lemmas, or scores)."""
    nodes: Tuple[USVSNode, ...]
    edges: Tuple[Tuple[int, str, int], ...]
    root: int


@dataclass(frozen=True)
class USVSReading:
    """One coherent syntactic + POS + USVS sense reading."""
    tree: Tree
    canonical_key: Tuple[tuple, ...]

    def to_usvs_graph(self, usvs=None) -> USVSGraph:
        if usvs is None:
            from .reader import _sense_space
            usvs = _sense_space()
        axes = getattr(usvs, "_axis_index", None)
        if axes is None:
            axes = {a: idx for idx, a in enumerate(usvs.axes)}
        raw_nodes = []
        edges = []
        root_id = -1
        for node, _d, parent in walk(self.tree.root):
            if node.token_index is None:
                continue
            sid = node.sense or (node.senses[0] if node.senses else None)
            coords: Tuple[Tuple[int, float], ...] = ()
            if sid:
                try:
                    sig = usvs.sense_signature(sid)
                except AttributeError:
                    sig = None
                if sig is not None:
                    coords = tuple(sorted((axes[a], float(v)) for a, v in sig.items() if v))
                else:
                    vec = usvs.sense_dense(sid)
                    if vec is not None:
                        coords = tuple((int(i), float(vec[i])) for i in np.flatnonzero(vec))
            referent = node.token_index if node.kind == KIND_NAME or node.pos == "PRON" else None
            raw_nodes.append(USVSNode(id=node.token_index, coords=coords, referent=referent, role=node.rel))
            if parent is not None and parent.token_index is not None:
                edges.append((parent.token_index, node.rel, node.token_index))
            elif node.rel == REL_ROOT:
                root_id = node.token_index
        raw_nodes.sort(key=lambda x: x.id)
        edges.sort()
        return USVSGraph(nodes=tuple(raw_nodes), edges=tuple(edges), root=root_id)


@dataclass
class ReadingBundle:
    """Unranked set of valid USVS readings emitted for a sentence."""
    sentence: str
    readings: List[USVSReading]


def checkpoint_d_axes(ck: dict) -> Optional[int]:
    """Return the USVS axis count expected by a saved EncoderNet checkpoint, if present."""
    w = ck.get("state", {}).get("mean.weight")
    return int(w.shape[1]) if isinstance(w, torch.Tensor) and w.ndim == 2 else None


def checkpoint_is_compatible(path: str, usvs=None) -> bool:
    """True iff checkpoint at ``path`` matches ``len(usvs.axes)`` and can be loaded."""
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        d = checkpoint_d_axes(ck)
        if d is None:
            return False
        if usvs is None:
            from .reader import _sense_space
            usvs = _sense_space()
        return d == len(usvs.axes)
    except Exception:
        return False


def _compile_grammar(table, rel_labels: Sequence[str], use_projection: bool = True) -> Optional[Dict[Tuple[str, str, str], np.ndarray]]:
    """Precompute licensed (head_pos, dep_pos, side) -> bool mask [n_rel] from an OrderTable."""
    if table is None:
        return None
    proj: Dict[str, set] = {c: {c} | set(vs) for c, vs in table.lift.items()}
    if use_projection:
        for e in table.entries:
            proj.setdefault(e.head, {e.head})
            if e.head != e.dep and e.rel != "COORDINATION":
                proj[e.head].add(e.result)
            proj.setdefault(e.result, {e.result})
        changed = True
        while changed:
            changed = False
            for c, rs in list(proj.items()):
                for r in list(rs):
                    for w in proj.get(r, ()):
                        if w not in rs:
                            rs.add(w)
                            changed = True
    rel_idx = {r: i for i, r in enumerate(rel_labels)}
    n_rel = len(rel_labels)
    masks: Dict[Tuple[str, str, str], np.ndarray] = {}
    by_pos = {pos: proj.get(cat, {cat}) for pos, cat in table.tag_to_cat.items()}
    for hp, hcats in by_pos.items():
        for dp, dcats in by_pos.items():
            for side in (BEFORE, AFTER):
                m = np.zeros(n_rel, dtype=bool)
                for e in table.entries:
                    if e.side == side and e.head in hcats and e.dep in dcats:
                        ri = rel_idx.get(e.rel)
                        if ri is not None:
                            m[ri] = True
                if m.any():
                    masks[(hp, dp, side)] = m
    return masks


# ----------------------------------------------------------------------------- the encoder
class NaomiEncoder:
    """Checkpoint-backed encoder. ``usvs`` is the active USVS space (``naomi.reader._sense_space()``)."""

    def __init__(self, net: EncoderNet, rel_labels: List[str], builder: FeatureBuilder, config: dict,
                 grammar=None, grammar_weight: float = 0.0):
        self.net, self.rel_labels, self.builder, self.config = net.eval(), rel_labels, builder, config
        self.n_sub = len(builder.sub_vocab)
        self._root_rel = rel_labels.index(REL_ROOT)
        self._reader: Optional[Reader] = None
        self.grammar = default_grammar_table() if grammar is None else (None if grammar is False else grammar)
        self.grammar_weight = float(grammar_weight)
        self._grammar_masks = _compile_grammar(self.grammar, rel_labels)
        self._grammar_validator = None

    @classmethod
    def load(cls, path: str, usvs=None, grammar=None, grammar_weight: float = 0.0) -> "NaomiEncoder":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        if usvs is None:
            from .reader import _sense_space
            usvs = _sense_space()
        d_ck = checkpoint_d_axes(ck)
        if d_ck is not None and d_ck != len(usvs.axes):
            raise ValueError(f"checkpoint d_axes={d_ck} != usvs axes={len(usvs.axes)}")
        net = EncoderNet(len(ck["pos_vocab"]), len(ck["sub_vocab"]), len(ck["rel_labels"]), len(usvs.axes), **cfg)
        net.load_state_dict(ck["state"])
        return cls(net, ck["rel_labels"], FeatureBuilder(usvs, ck["pos_vocab"], ck["sub_vocab"],
                                                         cfg.get("hash_buckets", 0)),
                   cfg, grammar=grammar, grammar_weight=grammar_weight)

    # -- scores ---------------------------------------------------------------
    @torch.no_grad()
    def arc_logprobs(self, infos: Sequence[TokenInfo]):
        """-> (H, logp [T, T+1] numpy with disallowed slots at NEG, feats). Rows of punctuation are meaningless."""
        f = self.builder.build(infos)
        b = collate([f], self.builder, self.n_sub)
        H = self.net.encode(b["pos"], b["subs"], b["meaning"], b["name"], b["hashed"], b["lengths"])
        s = self.net.arc_scores(H)
        s = s.masked_fill(~head_mask(b["node"]), NEG)
        return H, F.log_softmax(s, -1)[0].numpy(), f

    @torch.no_grad()
    def _rels(self, H, pairs: List[Tuple[int, int]], infos: Optional[Sequence[TokenInfo]] = None):
        """pairs (dep position, head slot) -> (best non-ROOT label ids or ROOT for slot 0, log-prob of that)."""
        if not pairs:
            return [], []
        dep = torch.tensor([p[0] for p in pairs])
        hd = torch.tensor([p[1] for p in pairs])
        lg = self.net.rel_logits(H, torch.zeros_like(dep), dep, hd)
        lp = F.log_softmax(lg, -1)
        roots = hd == 0
        lg2 = lg.clone()
        if infos is not None and self._grammar_masks and self.grammar_weight:
            for k, (di, hs) in enumerate(pairs):
                if hs > 0:
                    hi = hs - 1
                    side = BEFORE if di < hi else AFTER
                    m = self._grammar_masks.get((infos[hi].pos, infos[di].pos, side))
                    if m is not None:
                        lg2[k, torch.from_numpy(m)] += self.grammar_weight
        lg2[:, self._root_rel] = NEG
        lg2[roots] = NEG
        lg2[roots, self._root_rel] = 0.0
        ids = lg2.argmax(-1)
        return ids.tolist(), lp[torch.arange(len(pairs)), ids].tolist()

    # -- decoding -------------------------------------------------------------
    def _decode(self, infos, H, logp, forced: Optional[Dict[int, int]] = None, root_only: Optional[int] = None):
        nodes = [i for i, t in enumerate(infos) if t.is_node]
        W = np.full((len(nodes) + 1, len(nodes) + 1), NEG)
        slot = {i: k + 1 for k, i in enumerate(nodes)}
        use_g = bool(self._grammar_masks and self.grammar_weight)
        for d_i, i in enumerate(nodes):
            W[0, d_i + 1] = logp[i, 0]
            for j in nodes:
                s = logp[i, j + 1]
                if use_g and i != j and s > NEG / 2:
                    side = BEFORE if i < j else AFTER
                    if (infos[j].pos, infos[i].pos, side) in self._grammar_masks:
                        s += self.grammar_weight
                W[slot[j], d_i + 1] = s
        for i, col in (forced or {}).items():     # col in head convention: 0 = ROOT, j+1 = token j
            k, hslot = slot[i], (0 if col == 0 else slot[col - 1])
            keep = W[hslot, k]
            W[:, k] = NEG
            W[hslot, k] = keep
        if root_only is not None:
            r = slot[root_only]
            W[0, :] = NEG
            W[0, r] = logp[root_only, 0]
        h = decode_heads(W)
        heads = {i: (0 if h[slot[i]] == 0 else nodes[h[slot[i]] - 1] + 1) for i in nodes}
        return nodes, W, h, heads

    def _finish(self, sentence, infos, H, heads, headscore) -> Proposal:
        order = sorted(heads)
        ids, lps = self._rels(H, [(i, heads[i]) for i in order], infos)
        rels = {i: self.rel_labels[k] for i, k in zip(order, ids)}
        return Proposal(build_tree(sentence, infos, heads, rels), headscore + float(sum(lps)), heads, rels)

    def decode_infos(self, sentence: str, infos: Sequence[TokenInfo]) -> Tuple[Proposal, np.ndarray]:
        H, logp, _ = self.arc_logprobs(infos)
        nodes, W, h, heads = self._decode(infos, H, logp)
        return self._finish(sentence, infos, H, heads, tree_score(W, h)), logp

    def propose_infos(self, sentence: str, infos: Sequence[TokenInfo], k: int = 4) -> List[Proposal]:
        """Up to k distinct complete single-root trees, best first: the best tree plus variants that
        force the next-best head for the least confident tokens, or re-root at the next-best roots."""
        H, logp, _ = self.arc_logprobs(infos)
        nodes, W, h, heads = self._decode(infos, H, logp)
        seen = {tuple(sorted(heads.items())): self._finish(sentence, infos, H, heads, tree_score(W, h))}
        if k > 1 and len(nodes) > 1:
            margin = []
            for i in nodes:
                row = np.sort(logp[i][logp[i] > NEG / 2])[::-1]
                margin.append((row[0] - row[1] if len(row) > 1 else np.inf, i))
            margin.sort()
            variants: List[Tuple[Optional[Dict[int, int]], Optional[int]]] = []
            for _m, i in margin[:2 * k + 2]:
                order = np.argsort(-logp[i], kind="stable")
                cur = heads[i]
                alt = next((int(j) for j in order if j != cur and logp[i, j] > NEG / 2), None)
                if alt is not None:
                    variants.append(({i: alt}, None))
            roots = sorted((i for i in nodes if heads[i] != 0), key=lambda i: -logp[i, 0])
            variants += [(None, i) for i in roots[:k]]
            for forced, ro in variants:
                _n, W2, h2, hd2 = self._decode(infos, H, logp, forced, ro)
                key = tuple(sorted(hd2.items()))
                if key not in seen:
                    seen[key] = self._finish(sentence, infos, H, hd2, tree_score(W2, h2))
        return sorted(seen.values(), key=lambda p: -p.score)[:k]

    # -- public ---------------------------------------------------------------
    def _infos(self, sentence: str) -> List[TokenInfo]:
        if self._reader is None:
            self._reader = Reader(use_encoder=False, cache_path=None)
        return infos_from_sentence(self._reader, sentence)

    def encode(self, sentence: str) -> Tree:
        return self.decode_infos(sentence, self._infos(sentence))[0].tree

    def perception_readings(self, sentence: str):
        """All branches licensed by the controlled English perception grammar."""
        from .perception_readings import perception_readings
        return perception_readings(sentence, self.builder.usvs)

    def propose(self, sentence: str, k: int = 4) -> List[Proposal]:
        return self.propose_infos(sentence, self._infos(sentence), k)

    def _get_grammar_validator(self):
        if self._grammar_validator is None:
            from .grammar import build_grammar_validator
            self._grammar_validator = build_grammar_validator()
        return self._grammar_validator

    def _reading_violations(self, heads: Dict[int, int], rels: Dict[int, str], infos: Sequence[TokenInfo]) -> List[int]:
        val = self._get_grammar_validator()
        bad = []
        for i, h in heads.items():
            if h == 0:
                continue
            hi = h - 1
            side = BEFORE if i < hi else AFTER
            if not val.allows(infos[hi].pos, infos[hi].subtypes, infos[i].pos, infos[i].subtypes, side, rels[i]):
                bad.append(i)
        return bad

    def _reading_is_valid(self, heads: Dict[int, int], rels: Dict[int, str], infos: Sequence[TokenInfo]) -> bool:
        return not self._reading_violations(heads, rels, infos)

    def _pos_variants(self, sentence: str, max_pos_variants: int = 24) -> Tuple[List[str], List[List[str]], List[List[TokenInfo]]]:
        if self._reader is None:
            self._reader = Reader(use_encoder=False, cache_path=None)
        norm = normalize(sentence)
        words = self._reader._get_parser()._tag(norm)
        from src.parser.pos_tagger import get_possible_tags
        toks = [w.text.lower() for w in words]
        def_pos = [w.pos.name for w in words]
        subs = [[getattr(st, "name", str(st)) for st in (w.subtypes or [])] for w in words]

        usvs = self.builder.usvs
        lang = self._reader.lang
        from .reader import _wn_senses
        _wn_map = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}
        node_cache: Dict[Tuple[int, str], Optional[TokenInfo]] = {}

        def _has_vec(sid: str) -> bool:
            v = usvs.sense_dense(sid)
            return v is not None and bool(np.any(v))

        def make_info(i: int, p: str) -> Optional[TokenInfo]:
            key = (i, p)
            if key in node_cache:
                return node_cache[key]
            t = toks[i]
            if p == _PUNCT_POS:
                inf = TokenInfo(t, p, list(subs[i]), KIND_WORD, [], t)
                node_cache[key] = inf
                return inf
            n = make_node(REL_UNATTACHED, t, i, p, None, subs[i], lang, strict_pos=(p != def_pos[i]))
            n_strict = n if p != def_pos[i] else make_node(REL_UNATTACHED, t, i, p, None, subs[i], lang, strict_pos=True)
            valid_senses = [sid for sid in n_strict.senses if _has_vec(sid)]
            # Hyphenated / clitic compound WordNet fallback (e.g. "wood-cutter" -> "woodcutter" / "cutter")
            if not valid_senses and n.kind != KIND_NAME and p in _wn_map and ("-" in t or "'" in t):
                wp = _wn_map[p]
                trials = [t.replace("-", "_"), t.replace("-", ""), t.replace("'", "")]
                parts = [pt for pt in t.replace("'", "-").split("-") if len(pt) > 1]
                if parts:
                    trials.extend([parts[-1], parts[0]])
                for cand_w in trials:
                    got = [sid for sid in _wn_senses(cand_w, wp, strict_pos=True) if _has_vec(sid)]
                    if got:
                        valid_senses = got
                        break
            if n.kind != KIND_NAME and p in ("NOUN", "VERB", "ADJ", "ADV") and not valid_senses:
                if p != def_pos[i]:
                    node_cache[key] = None
                    return None
            strict_out = list(valid_senses) or list(n_strict.senses) or list(n.senses)
            # Preserve closed-class output USVS senses on subtype flips (e.g. FRONT_LINKER PRON -> DET)
            # without perturbing EncoderNet's POS-aligned input `n.senses`.
            if p != def_pos[i] and p in ("DET", "PRON") and not strict_out:
                n_def = make_node(REL_UNATTACHED, t, i, def_pos[i], None, subs[i], lang, strict_pos=True)
                def_closed = [sid for sid in n_def.senses if _has_vec(sid)]
                if def_closed:
                    strict_out = def_closed
            # Keep EncoderNet input features aligned with default training distribution while storing strict output senses.
            inf = TokenInfo(t, p, list(subs[i]), n.kind, list(n.senses), n.lemma)
            setattr(inf, "_strict_senses", strict_out)
            node_cache[key] = inf
            return inf

        choices: List[List[str]] = []
        for i, w in enumerate(words):
            p0 = def_pos[i]
            if p0 == _PUNCT_POS:
                choices.append([p0])
                continue
            cand = [p0]
            for tg in get_possible_tags(w):
                if tg.name not in cand:
                    cand.append(tg.name)
            if "PROMOTABLE_BARE" in subs[i] and "PRON" not in cand:
                cand.append("PRON")
            if "FRONT_LINKER" in subs[i] and p0 == "PRON" and "DET" not in cand:
                cand.append("DET")
            if p0 == "ADJ" and i > 0 and def_pos[i - 1] in ("DET", "ADJ") and "NOUN" not in cand:
                cand.append("NOUN")
            kept = [p for p in cand if p == p0 or make_info(i, p) is not None]
            choices.append(kept[:4] if kept else [p0])

        # Probe default tagger parse once; greedily resolve non-local grammar conflicts if present.
        viol_idxs: set = set()
        repaired_pos: Optional[List[str]] = None
        base_infos = [make_info(i, p) for i, p in enumerate(def_pos)]
        if all(x is not None for x in base_infos):
            bp = self.propose_infos(sentence, base_infos, k=1)  # type: ignore[arg-type]
            if bp:
                cur_viols = self._reading_violations(bp[0].heads, bp[0].rels, base_infos)  # type: ignore[arg-type]
                for vi in cur_viols:
                    viol_idxs.add(vi)
                    if bp[0].heads.get(vi, 0) != 0:
                        viol_idxs.add(bp[0].heads[vi] - 1)
                if cur_viols:
                    cur_seq = list(def_pos)
                    cur_cnt = len(cur_viols)
                    for i in sorted(viol_idxs):
                        if len(choices[i]) <= 1:
                            continue
                        best_alt = None
                        best_cnt = cur_cnt
                        for alt in choices[i][1:]:
                            trial_seq = list(cur_seq)
                            trial_seq[i] = alt
                            trial_infs = [make_info(k, p) for k, p in enumerate(trial_seq)]
                            if any(x is None for x in trial_infs):
                                continue
                            tp = self.propose_infos(sentence, trial_infs, k=1)  # type: ignore[arg-type]
                            if tp:
                                nc = len(self._reading_violations(tp[0].heads, tp[0].rels, trial_infs))  # type: ignore[arg-type]
                                if nc < best_cnt:
                                    best_cnt = nc
                                    best_alt = alt
                        if best_alt is not None:
                            cur_seq[i] = best_alt
                            cur_cnt = best_cnt
                    if cur_cnt < len(cur_viols):
                        repaired_pos = cur_seq

        closed_tags = frozenset(("DET", "PRON", "ADP", "PART", "SCONJ", "CCONJ", "AUX"))
        amb_idxs = sorted(
            (i for i, ch in enumerate(choices) if len(ch) > 1),
            key=lambda i: (0 if any(p in closed_tags for p in choices[i]) else 1, 0 if i in viol_idxs else 1, i),
        )

        # Build coherent POS combinations: default, repaired sequence, single-token flips, then local pairs.
        combos: List[Tuple[str, ...]] = [tuple(def_pos)]
        seen_combos = {tuple(def_pos)}

        def add_combo(seq: List[str]):
            tup = tuple(seq)
            if tup not in seen_combos:
                seen_combos.add(tup)
                combos.append(tup)

        if repaired_pos is not None:
            add_combo(repaired_pos)

        for i in amb_idxs:
            if len(combos) >= max_pos_variants:
                break
            for alt in choices[i][1:]:
                seq = list(def_pos)
                seq[i] = alt
                add_combo(seq)

        # Pair flips for nearby tokens (closed-class/open-class or local multi-POS co-disambiguation)
        pair_candidates = []
        for idx_a, i in enumerate(amb_idxs):
            for j in amb_idxs[idx_a + 1:]:
                if abs(i - j) <= 3:
                    closed_pair = int(any(p in closed_tags for p in choices[i] + choices[j]))
                    viol_pair = int(i in viol_idxs or j in viol_idxs)
                    pair_candidates.append((-closed_pair, -viol_pair, abs(i - j), i, j))
        pair_candidates.sort()
        for _, _, _, i, j in pair_candidates:
            if len(combos) >= max_pos_variants:
                break
            for ai in choices[i][1:]:
                for aj in choices[j][1:]:
                    if len(combos) >= max_pos_variants:
                        break
                    seq = list(def_pos)
                    seq[i] = ai
                    seq[j] = aj
                    add_combo(seq)

        variants: List[List[TokenInfo]] = []
        for tup in combos[:max_pos_variants]:
            infs = [make_info(i, p) for i, p in enumerate(tup)]
            if all(x is not None for x in infs):
                variants.append(infs)  # type: ignore[arg-type]
        return toks, subs, variants

    def propose_readings(
        self,
        sentence: str,
        k_trees: int = 4,
        max_pos_variants: int = 24,
        beam_margin: float = 9.0,
        grammar_filter: bool = True,
        expand_senses: bool = True,
        max_sense_combos_per_struct: int = 12,
        max_readings: int = 24,
    ) -> ReadingBundle:
        """Emit an unranked bundle of structurally valid, POS- and sense-coherent USVS trees."""
        import copy
        import itertools
        usvs = self.builder.usvs
        _toks, _subs, variants = self._pos_variants(sentence, max_pos_variants=max_pos_variants)
        if not variants:
            return ReadingBundle(sentence=sentence, readings=[])

        candidates: List[Tuple[int, float, Tree, List[TokenInfo]]] = []
        for infos_v in variants:
            props = self.propose_infos(sentence, infos_v, k=k_trees)
            for p in props:
                n_viol = len(self._reading_violations(p.heads, p.rels, infos_v)) if grammar_filter else 0
                candidates.append((n_viol, p.score, p.tree, infos_v))

        if not candidates:
            return ReadingBundle(sentence=sentence, readings=[])

        min_viol = min(nv for nv, _s, _t, _inf in candidates)
        scored_structs = [(s, t, infs) for nv, s, t, infs in candidates if nv == min_viol]

        # When any reading has a predicate root (VERB/AUX), filter non-verbal fragment roots.
        clause_roots = [(s, t, infs) for s, t, infs in scored_structs if t.root.pos in ("VERB", "AUX")]
        if clause_roots:
            scored_structs = clause_roots

        best_score = max(s for s, _t, _inf in scored_structs)
        kept_structs: List[Tuple[Tree, List[TokenInfo]]] = []
        seen_struct_keys = set()
        for s, t, infs in sorted(scored_structs, key=lambda x: -x[0]):
            if s < best_score - beam_margin and kept_structs:
                continue
            nodes = {n.token_index: (n.pos, n.rel) for n, _, _ in walk(t.root) if n.token_index is not None}
            arcs = tuple(sorted((n.token_index, p.token_index if p else None, n.rel, n.pos)
                                for n, _, p in walk(t.root) if n.token_index is not None))
            if arcs not in seen_struct_keys and len(nodes) == sum(1 for x in infs if x.is_node):
                seen_struct_keys.add(arcs)
                kept_structs.append((t, infs))

        def _vec_sig(sid: str) -> Tuple[tuple, ...]:
            v = usvs.sense_dense(sid)
            if v is None:
                return ()
            nz = np.flatnonzero(v)
            return tuple((int(ix), round(float(v[ix]), 5)) for ix in nz)

        readings_by_key: Dict[Tuple[tuple, ...], USVSReading] = {}

        def _emit_committed_tree(base_tree: Tree, sense_map: Dict[int, str]):
            t_copy = copy.deepcopy(base_tree)
            ckey_parts = []
            for n, _, p in walk(t_copy.root):
                if n.token_index is None:
                    continue
                sid = sense_map.get(n.token_index)
                n.sense = sid
                if sid is not None:
                    n.senses = [sid]
                p_idx = p.token_index if p is not None else -1
                vsig = _vec_sig(sid) if sid else ()
                ckey_parts.append((n.token_index, p_idx, n.rel, n.pos, n.kind, vsig))
            ckey = tuple(sorted(ckey_parts))
            if ckey not in readings_by_key:
                readings_by_key[ckey] = USVSReading(tree=t_copy, canonical_key=ckey)

        # Pass 1: guarantee at least one reading per distinct valid syntactic/POS structure
        struct_senses: List[Tuple[Tree, Dict[int, List[str]], Dict[int, str]]] = []
        for struct_tree, infs in kept_structs:
            per_node_senses: Dict[int, List[str]] = {}
            for i, inf in enumerate(infs):
                strict_s = getattr(inf, "_strict_senses", inf.senses)
                if not inf.is_node or inf.kind == KIND_NAME or not strict_s:
                    continue
                unique_sids = []
                seen_vecs = set()
                for sid in strict_s:
                    vsig = _vec_sig(sid)
                    if vsig and vsig not in seen_vecs:
                        seen_vecs.add(vsig)
                        unique_sids.append(sid)
                if unique_sids:
                    per_node_senses[i] = unique_sids[:4]
            base_map = {i: sids[0] for i, sids in per_node_senses.items()}
            struct_senses.append((struct_tree, per_node_senses, base_map))
            _emit_committed_tree(struct_tree, base_map)

        # Pass 2: expand remaining valid USVS sense combinations round-robin across structures
        if expand_senses and struct_senses:
            def _iter_combos(per_node_senses: Dict[int, List[str]], base_map: Dict[int, str]):
                amb_nodes = [(i, sids) for i, sids in per_node_senses.items() if len(sids) > 1]
                if not amb_nodes:
                    return
                total_prod = 1
                for _i, sids in amb_nodes:
                    total_prod *= len(sids)
                    if total_prod > max_sense_combos_per_struct:
                        break
                # Interleave 1-node flips across all ambiguous nodes first so no single word monopolizes the cap
                for alt_rank in range(1, max(len(sids) for _, sids in amb_nodes)):
                    for idx, sids in amb_nodes:
                        if alt_rank < len(sids):
                            smap = dict(base_map)
                            smap[idx] = sids[alt_rank]
                            yield smap
                if total_prod <= max_sense_combos_per_struct:
                    for combo in itertools.product(*(sids for _i, sids in amb_nodes)):
                        smap = dict(base_map)
                        for (idx, _), sid in zip(amb_nodes, combo):
                            smap[idx] = sid
                        yield smap

            iters = [(st, _iter_combos(pns, bm)) for st, pns, bm in struct_senses]
            while iters and len(readings_by_key) < max_readings:
                next_iters = []
                for st, it in iters:
                    if len(readings_by_key) >= max_readings:
                        break
                    try:
                        while True:
                            smap = next(it)
                            before_n = len(readings_by_key)
                            _emit_committed_tree(st, smap)
                            if len(readings_by_key) > before_n:
                                break
                        next_iters.append((st, it))
                    except StopIteration:
                        pass
                iters = next_iters

        # Deterministic canonical order (unranked: never sorted by encoder confidence)
        unranked = [readings_by_key[k] for k in sorted(readings_by_key)]
        return ReadingBundle(sentence=sentence, readings=unranked)
