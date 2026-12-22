"""Phase-1 learned workspace editor. No lexical inference rules or vector synthesis."""
from __future__ import annotations
from dataclasses import dataclass, field
import copy
import torch
from torch import nn
from .types import Node, Tree, KIND_NAME, REL_ROOT

OPS = ('IMPORT', 'LINK', 'BIND', 'REVISE', 'RETRACT', 'SELECT_ANSWER', 'HALT', 'ABSTAIN')

@dataclass(frozen=True)
class Edit:
    op: str
    a: int = 0
    b: int = 0
    rel: int = 0

@dataclass
class Source:
    node: Node
    provenance: str
    referent: str | None = None
    evidence: bool = True
    # Explicit source-graph links: (target source index, grammar relation).
    links: list[tuple[int, str]] = field(default_factory=list)

@dataclass
class Workspace:
    sources: list[Source]
    relations: list[str]
    capacity: int = 32
    nodes: list[Node] = field(default_factory=list)
    source_ids: list[int] = field(default_factory=list)
    active: list[bool] = field(default_factory=list)
    parents: dict = field(default_factory=dict)
    bindings: dict = field(default_factory=dict)
    dependencies: dict = field(default_factory=dict)
    audit: list = field(default_factory=list)
    root: int | None = None
    stopped: bool = False
    abstained: bool = False

    def live(self, i):
        return 0 <= i < len(self.nodes) and self.active[i]

    def invalidate(self, i):
        pending = [i]
        while pending:
            j = pending.pop()
            if not self.live(j):
                continue
            self.active[j] = False
            pending.extend(k for k, deps in self.dependencies.items() if j in deps)
            if self.root == j:
                self.root = None

    def apply(self, e: Edit):
        if self.stopped:
            raise ValueError('workspace terminated')
        if e.op == 'IMPORT':
            if len(self.nodes) >= self.capacity or not 0 <= e.a < len(self.sources):
                raise ValueError('invalid import')
            n = copy.deepcopy(self.sources[e.a].node); n.children = []
            self.nodes.append(n); self.source_ids.append(e.a); self.active.append(True)
        elif e.op == 'LINK':
            if not self.live(e.a) or not self.live(e.b) or e.a == e.b or not 0 <= e.rel < len(self.relations):
                raise ValueError('invalid link')
            cur = e.a
            while cur in self.parents:
                cur = self.parents[cur][0]
                if cur == e.b:
                    raise ValueError('cycle')
            self.parents[e.b] = (e.a, e.rel)
        elif e.op in ('BIND', 'REVISE'):
            if not self.live(e.a) or not self.live(e.b):
                raise ValueError('invalid replacement')
            if e.a == e.b:
                raise ValueError('self binding')
            current = e.b
            visited = {e.a}
            while current in self.bindings:
                if current in visited:
                    raise ValueError('binding cycle')
                visited.add(current); current = self.bindings[current]
            if current == e.a:
                raise ValueError('binding cycle')
            if e.op == 'BIND' and self.sources[self.source_ids[e.b]].referent is None:
                raise ValueError('binding requires exact referent')
            for k, deps in list(self.dependencies.items()):
                if e.a in deps:
                    self.invalidate(k)
            self.bindings[e.a] = e.b
            self.dependencies[e.a] = {e.b}
        elif e.op == 'RETRACT':
            if not self.live(e.a):
                raise ValueError('invalid retraction')
            self.invalidate(e.a)
        elif e.op == 'SELECT_ANSWER':
            if not self.live(e.a):
                raise ValueError('invalid answer root')
            self.root = e.a
        elif e.op == 'HALT':
            if self.answer_tree() is None:
                raise ValueError('no grounded answer')
            self.stopped = True
        elif e.op == 'ABSTAIN':
            self.root = None; self.stopped = True; self.abstained = True
        else:
            raise ValueError(e.op)
        self.audit.append({'edit': e.__dict__.copy(), 'sources': list(self.source_ids), 'active': list(self.active)})

    def answer_tree(self):
        if self.root is None or not self.live(self.root) or self.abstained:
            return None
        used = []
        def build(i, seen):
            if i in seen:
                raise ValueError('binding cycle')
            seen = seen | {i}
            j = self.bindings.get(i, i)
            if not self.live(j):
                raise ValueError('inactive binding')
            used.append(self.source_ids[j])
            n = copy.deepcopy(self.nodes[j]); n.children = []; n.token_index = len(used)-1
            for c, (parent, rel) in self.parents.items():
                if parent == i and self.live(c):
                    child = build(c, seen); child.rel = self.relations[rel]; n.children.append(child)
            return n
        try:
            root = build(self.root, set())
        except ValueError:
            return None
        if not any(self.sources[i].evidence for i in used):
            return None
        root.rel = REL_ROOT
        # Words copied from one sentence keep that sentence's own order; only answers composed from
        # several sentences need the learned orderer (they keep the visit-order indices set above).
        origin = [(self.sources[i].provenance, self.sources[i].node.token_index) for i in used]
        in_order = (len({p for p, _ in origin}) == 1 and all(t is not None for _, t in origin)
                    and len(set(origin)) == len(origin))
        if in_order:
            stack = [root]
            while stack:
                n = stack.pop()
                n.token_index = origin[n.token_index][1]
                stack.extend(n.children)
        return Tree('', root, source='thought_loop', diagnostics=[{'source_ids': used, 'source_order': in_order}])

class ThoughtLoop(nn.Module):
    """Learned edit policy with exact source pointers and explicit workspace feedback."""
    def __init__(self, d_axes, relations, width=64, capacity=32, anchor_alignment=False):
        super().__init__()
        self.config = dict(d_axes=d_axes, relations=list(relations), width=width, capacity=capacity, anchor_alignment=anchor_alignment)
        self.relations = list(relations); self.capacity = capacity
        self.project = nn.Linear(d_axes, width, bias=False)
        self.anchor_alignment = anchor_alignment
        if anchor_alignment:
            self.alignment = nn.Linear(1, width, bias=False)
        self.query = nn.Linear(width, width)
        self.source_up = nn.Linear(width, width, bias=False)
        self.source_down = nn.Linear(width, width, bias=False)
        self.source_norm = nn.LayerNorm(width)
        self.question_encoder = nn.GRU(width, width, batch_first=True)
        self.cell = nn.GRUCell(width * 3, width)
        self.op = nn.Linear(width, len(OPS))
        self.arg_a = nn.Linear(width, width); self.arg_b = nn.Linear(width, width)
        self.rel = nn.Linear(width, len(relations))
        self.edit_embed = nn.Embedding(len(OPS)+1, width)
        self.edge_embed = nn.Embedding(len(relations), width)

    def initial(self, vectors, question, sources=None, source_graph=True):
        keys = self.project(vectors)
        if self.anchor_alignment:
            # Language-neutral USVS similarity preserves query anchoring for new concepts.
            sim = nn.functional.normalize(vectors, dim=-1) @ nn.functional.normalize(question, dim=-1).T
            keys = keys + self.alignment(sim.max(dim=1).values.unsqueeze(-1))
        if sources and source_graph:
            edges = [(i, j, self.relations.index(r)) for i, source in enumerate(sources)
                     for j, r in source.links if r in self.relations]
            if edges:
                src = torch.tensor([e[0] for e in edges], device=keys.device)
                dst = torch.tensor([e[1] for e in edges], device=keys.device)
                rel = torch.tensor([e[2] for e in edges], device=keys.device)
                degree = keys.new_ones(len(keys), 1)
                degree.index_add_(0, src, keys.new_ones(len(src), 1))
                degree.index_add_(0, dst, keys.new_ones(len(dst), 1))
                for _ in range(2):
                    messages = torch.zeros_like(keys)
                    messages.index_add_(0, src, self.source_up(keys[dst]) + self.edge_embed(rel))
                    messages.index_add_(0, dst, self.source_down(keys[src]) + self.edge_embed(rel))
                    keys = self.source_norm(keys + messages / degree)
        _, hidden = self.question_encoder(self.project(question).unsqueeze(0))
        q = hidden[0, 0]
        return keys, q, q.new_zeros(q.shape), self.edit_embed.weight[-1]

    def step(self, keys, q, state, previous, workspace, workspace_feedback=True):
        context = torch.softmax(keys @ self.query(state + q), 0) @ keys
        slots = keys[workspace.source_ids] if workspace.source_ids else keys[:0]
        if len(slots):
            slots = slots.clone()
            for child, (parent, rel) in workspace.parents.items():
                if workspace.live(child) and workspace.live(parent):
                    slots[parent] = slots[parent] + slots[child] + self.edge_embed.weight[rel]
            for target, replacement in workspace.bindings.items():
                if workspace.live(target) and workspace.live(replacement):
                    slots[target] = slots[replacement]
            mask = torch.tensor(workspace.active, device=keys.device, dtype=torch.bool)
            summary = slots[mask].mean(0) if mask.any() else q * 0
        else:
            summary = q * 0
        state = self.cell(torch.cat([q + context, summary if workspace_feedback else summary * 0, previous]), state)
        return state, self.op(state), keys @ self.arg_a(state), slots @ self.arg_a(state), slots @ self.arg_b(state), self.rel(state)

    def loss(self, sources, vectors, question, edits):
        ws = Workspace(sources, self.relations, self.capacity)
        keys, q, state, previous = self.initial(vectors, question, sources)
        terms = []
        def ce(logits, target):
            return nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([target], device=logits.device))
        for edit in edits:
            state, op, source, a, b, rel = self.step(keys,q,state,previous,ws)
            terms.append(ce(op, OPS.index(edit.op)))
            if edit.op == 'IMPORT': terms.append(ce(source, edit.a))
            if edit.op in ('LINK','BIND','REVISE','RETRACT','SELECT_ANSWER'): terms.append(ce(a,edit.a))
            if edit.op in ('LINK','BIND','REVISE'): terms.append(ce(b,edit.b))
            if edit.op == 'LINK': terms.append(ce(rel,edit.rel))
            ws.apply(edit)
            previous = self.edit_embed.weight[OPS.index(edit.op)]
        return torch.stack(terms).mean()

    @torch.no_grad()
    def rollout(self, sources, vectors, question, max_edits=24, source_graph=True, workspace_feedback=True, workspace_intervention=None):
        ws=Workspace(sources,self.relations,self.capacity)
        keys,q,state,previous=self.initial(vectors,question,sources,source_graph)
        for _ in range(max_edits):
            state,ops,src,a,b,rel=self.step(keys,q,state,previous,ws,workspace_feedback)
            candidates=[]
            for oi in torch.argsort(ops,descending=True).tolist():
                op=OPS[oi]
                if op=='IMPORT': candidates=[Edit(op,i) for i in torch.argsort(src,descending=True).tolist()]
                elif op in ('LINK','BIND','REVISE'):
                    candidates=[Edit(op,i,j,int(rel.argmax())) for i in torch.argsort(a,descending=True).tolist() for j in torch.argsort(b,descending=True).tolist()]
                elif op in ('SELECT_ANSWER','RETRACT'): candidates=[Edit(op,i) for i in torch.argsort(a,descending=True).tolist()]
                else: candidates=[Edit(op)]
                applied=False
                for e in candidates:
                    trial=copy.deepcopy(ws)
                    try: trial.apply(e)
                    except ValueError: continue
                    ws=trial; applied=True; break
                if applied: break
            if workspace_intervention is not None:
                workspace_intervention(ws, len(ws.audit))
            previous=self.edit_embed.weight[OPS.index(e.op)]
            if ws.stopped: break
        if not ws.stopped:
            ws.apply(Edit('ABSTAIN'))
        return ws

    def save(self,path):
        torch.save({'config':self.config,'model_state':self.state_dict()},path)

    @classmethod
    def load(cls,path):
        blob=torch.load(path,map_location='cpu'); model=cls(**blob['config']); model.load_state_dict(blob['model_state']); return model


REL_REF_BRIDGE = "REFERENT_BRIDGE"
REL_CONCEPT_BRIDGE = "CONCEPT_BRIDGE"
BRIDGE_RELS = (REL_REF_BRIDGE, REL_CONCEPT_BRIDGE)


def _node_usvs_vector(node: Node, usvs, sw=None, node_opt_idxs=None) -> "np.ndarray":
    import numpy as np
    width = len(usvs.axes)
    sids: List[str] = []
    if node.sense:
        sids = [node.sense]
    elif node.senses:
        if node_opt_idxs:
            picked = [node.senses[i] for i in node_opt_idxs if 0 <= i < len(node.senses)]
            sids = picked or list(node.senses[:3])
        else:
            sids = list(node.senses[:3])
    vecs = []
    for sid in sids:
        v = usvs.sense_dense(sid)
        if v is not None:
            vv = v.astype(np.float32)
            if sw is not None:
                vv = vv * sw
            n = float(np.linalg.norm(vv))
            if n > 1e-8:
                vecs.append(vv / n)
    if not vecs:
        return np.zeros(width, dtype=np.float32)
    m = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
    mn = float(np.linalg.norm(m))
    return (m / mn).astype(np.float32) if mn > 1e-8 else np.zeros(width, dtype=np.float32)


def _default_goal_and_anchor(vectors: torch.Tensor, q_vectors: torch.Tensor, unk_ax: Optional[int], sources: Sequence[Source], n_ev: int):
    """Derive language-neutral goal and anchor similarity signals directly from USVS question vectors."""
    n_src = len(sources)
    ev_mask = torch.tensor([1.0 if s.evidence else 0.0 for s in sources], device=vectors.device, dtype=torch.float32)
    if q_vectors.numel() == 0 or vectors.numel() == 0:
        z = vectors.new_zeros(n_src)
        return z, z, z, ev_mask

    v_norm = nn.functional.normalize(vectors, dim=-1)
    q_norm = nn.functional.normalize(q_vectors, dim=-1)
    q_sim = v_norm @ q_norm.T

    # Identify WH (UNKNOWN) nodes vs non-WH content question nodes purely by USVS axis
    q_is_unk = torch.zeros(len(q_vectors), device=vectors.device, dtype=torch.bool)
    if unk_ax is not None and 0 <= unk_ax < q_vectors.shape[1]:
        q_is_unk = q_vectors[:, unk_ax] > 0.0
    q_gt4 = (q_vectors != 0).sum(dim=-1) > 4
    q_is_content = (~q_is_unk) & q_gt4
    q_cnt_l = q_is_content.tolist()
    q_unk_l = q_is_unk.tolist()
    if any(q_cnt_l):
        max_q = q_sim[:, q_is_content].max(dim=1).values
    else:
        max_q = q_sim.max(dim=1).values

    # Check if a WH node has a direct nominal restriction child/head in question links (e.g. "which room")
    goal_cos = vectors.new_zeros(n_src)
    q_start = n_ev
    q_sources = sources[q_start:]
    q_child_of: Dict[int, int] = {}
    for qi_rel, qs in enumerate(q_sources):
        for dst, rel in qs.links:
            if q_start <= dst < n_src and rel == "DESCRIPTION":
                q_child_of[dst - q_start] = qi_rel
    restrict_idxs: List[int] = []
    for qi_rel in range(len(q_sources)):
        if q_unk_l[qi_rel] and qi_rel in q_child_of:
            p_qi = q_child_of[qi_rel]
            if not q_unk_l[p_qi] and q_cnt_l[p_qi]:
                restrict_idxs.append(p_qi)
    if restrict_idxs:
        r_vec = q_norm[restrict_idxs].mean(dim=0)
        goal_cos = v_norm @ nn.functional.normalize(r_vec, dim=0)

    # Anchor signal targets content entities in the question (excluding restriction noun & WH)
    anchor_idxs = [i for i in range(len(q_vectors)) if q_cnt_l[i] and i not in restrict_idxs]
    if anchor_idxs:
        anchor_cos = q_sim[:, anchor_idxs].max(dim=1).values
    else:
        anchor_cos = max_q
    return max_q, goal_cos, anchor_cos, ev_mask


def _has_referent(sources: Sequence[Source], device) -> torch.Tensor:
    """Names have no meaning point (zero vector) but are still valid answers."""
    return torch.tensor([s.referent is not None for s in sources], dtype=torch.bool, device=device)


def _descendants(sources: Sequence[Source], root_idx: int) -> List[int]:
    """Indices below ``root_idx`` in its own sentence tree, parents before children."""
    prov = sources[root_idx].provenance
    out: List[int] = []
    seen = {root_idx}
    queue = [root_idx]
    while queue:
        cur = queue.pop(0)
        for j, rel in sources[cur].links:
            if rel not in BRIDGE_RELS and 0 <= j < len(sources) and j not in seen and sources[j].provenance == prov:
                seen.add(j)
                out.append(j)
                queue.append(j)
    return out


class UnifiedThoughtLoop(nn.Module):
    """Goal-conditioned compositional ThoughtLoop trained solely on final-answer + support targets."""

    def __init__(self, d_axes: int, relations: Sequence[str], width: int = 64, max_steps: int = 6, unk_ax: Optional[int] = None, k_reg: int = 4):
        super().__init__()
        all_rels = list(relations)
        for br in BRIDGE_RELS:
            if br not in all_rels:
                all_rels.append(br)
        self.config = dict(
            d_axes=d_axes,
            relations=all_rels,
            width=width,
            max_steps=max_steps,
            unk_ax=unk_ax,
            k_reg=k_reg,
        )
        self.relations = all_rels
        self.width = width
        self.max_steps = max_steps
        self.unk_ax = unk_ax
        self.k_reg = k_reg
        n_pairs = (k_reg * (k_reg - 1)) // 2
        self.n_bind = k_reg + 2 * n_pairs

        self.concept = nn.Linear(d_axes, width, bias=False)
        nn.init.normal_(self.concept.weight, mean=0.0, std=1.0 / (width ** 0.5))
        self.align_proj = nn.Linear(4, width)
        self.bind_proj = nn.Linear(self.n_bind, width)
        self.norm_in = nn.LayerNorm(width)
        self.rel_embed = nn.Embedding(len(all_rels) + 1, width)
        self.q_edge = nn.Linear(width * 2, width)
        self.q_pool = nn.Linear(width, 1)
        self.msg_down = nn.Linear(width * 3, width)
        self.msg_up = nn.Linear(width * 3, width)
        self.route_dn = nn.Linear(width * 3, k_reg * k_reg)
        self.route_up = nn.Linear(width * 3, k_reg * k_reg)
        self.wm_retain = nn.Linear(width, k_reg)
        self.node_update = nn.GRUCell(width * 5, width)
        self.node_norm = nn.LayerNorm(width)
        self.ctx_attn = nn.Linear(width * 2, 1)
        self.root_head = nn.Sequential(nn.Linear(width * 3 + 3 + self.n_bind, width), nn.Tanh(), nn.Linear(width, 1))
        self.abstain_head = nn.Sequential(nn.Linear(width * 3 + self.n_bind * 2, width), nn.Tanh(), nn.Linear(width, 1))
        self.child_head = nn.Sequential(nn.Linear(width * 3, width), nn.Tanh(), nn.Linear(width, 1))
        self.halt_head = nn.Linear(width * 3, 1)
        nn.init.constant_(self.halt_head.bias, -1.5)

    def _edge_tensors(self, sources: Sequence[Source], device):
        rel_map = {r: idx for idx, r in enumerate(self.relations)}
        unk_r = len(self.relations)
        src_l, dst_l, rel_l = [], [], []
        for i, s in enumerate(sources):
            for j, r in s.links:
                if 0 <= j < len(sources) and i != j:
                    src_l.append(i)
                    dst_l.append(j)
                    rel_l.append(rel_map.get(r, unk_r))
        if not src_l:
            e = torch.empty((0,), dtype=torch.long, device=device)
            return e, e, e
        return (
            torch.tensor(src_l, dtype=torch.long, device=device),
            torch.tensor(dst_l, dtype=torch.long, device=device),
            torch.tensor(rel_l, dtype=torch.long, device=device),
        )

    def _build_wm_clusters(self, sources: Sequence[Source], device) -> Tuple[torch.Tensor, List[List[int]]]:
        n_src = len(sources)
        ref_adj: List[List[int]] = [[] for _ in range(n_src)]
        for s_idx, src_node in enumerate(sources):
            for j_idx, r_name in src_node.links:
                if r_name in (REL_REF_BRIDGE, REL_CONCEPT_BRIDGE) and 0 <= j_idx < n_src and j_idx != s_idx:
                    ref_adj[s_idx].append(j_idx)
        ref_groups: List[List[int]] = []
        seen_ref: Set[int] = set()
        cluster_of = [-1] * n_src
        n_clusters = 0
        for i in range(n_src):
            if i in seen_ref:
                continue
            if not ref_adj[i] and sources[i].referent is None:
                continue
            comp, stack = [], [i]
            seen_ref.add(i)
            while stack:
                u = stack.pop()
                comp.append(u)
                cluster_of[u] = n_clusters
                for v in ref_adj[u]:
                    if v not in seen_ref:
                        seen_ref.add(v)
                        stack.append(v)
            n_clusters += 1
            if len(comp) > 1:
                ref_groups.append(comp)
        r_dim = max(1, n_clusters)
        wm_reg = torch.zeros((self.k_reg, n_src, r_dim), dtype=torch.float32, device=device)
        for i, cid in enumerate(cluster_of):
            if cid >= 0:
                wm_reg[0, i, cid] = 1.0
        return wm_reg, ref_groups

    @staticmethod
    def _prep_group_sync(ref_groups: Sequence[Sequence[int]], device):
        if not ref_groups:
            return None
        grp_nodes, grp_ids, grp_cnt = [], [], []
        for gi, g in enumerate(ref_groups):
            grp_cnt.append(float(len(g)))
            for u in g:
                grp_nodes.append(u)
                grp_ids.append(gi)
        return (
            torch.tensor(grp_nodes, dtype=torch.long, device=device),
            torch.tensor(grp_ids, dtype=torch.long, device=device),
            torch.tensor(grp_cnt, dtype=torch.float32, device=device).unsqueeze(-1),
            len(ref_groups),
        )

    @staticmethod
    def _sync_wm(wm_reg: torch.Tensor, sync_meta) -> torch.Tensor:
        if sync_meta is None:
            return wm_reg
        grp_nodes_t, grp_ids_t, _cnt, n_g = sync_meta
        k_reg, _n_src, r_dim = wm_reg.shape
        g_max = wm_reg.new_zeros((k_reg, n_g, r_dim)).scatter_reduce(
            1, grp_ids_t.view(1, -1, 1).expand(k_reg, -1, r_dim), wm_reg[:, grp_nodes_t, :], reduce="amax", include_self=False
        )
        return wm_reg.index_copy(1, grp_nodes_t, g_max[:, grp_ids_t, :])

    @staticmethod
    def _sync_state(state: torch.Tensor, sync_meta) -> torch.Tensor:
        if sync_meta is None:
            return state
        grp_nodes_t, grp_ids_t, grp_cnt_t, n_g = sync_meta
        g_sum = state.new_zeros((n_g, state.shape[1])).index_add(0, grp_ids_t, state[grp_nodes_t])
        g_mean = g_sum / grp_cnt_t.to(g_sum.dtype)
        return state.index_copy(0, grp_nodes_t, (0.5 * state[grp_nodes_t] + 0.5 * g_mean[grp_ids_t]).to(state.dtype))

    @staticmethod
    def _bind_features(wm: torch.Tensor) -> torch.Tensor:
        k_reg = wm.shape[0]
        mag = wm.max(dim=-1).values.clamp(0.0, 1.0)
        wn = wm / wm.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        parts = [mag[k] for k in range(k_reg)]
        for a in range(k_reg):
            for b in range(a + 1, k_reg):
                cos_ab = (wn[a] * wn[b]).sum(dim=-1) * mag[a] * mag[b]
                mis_ab = (1.0 - (wn[a] * wn[b]).sum(dim=-1)) * mag[a] * mag[b]
                parts.append(cos_ab)
                parts.append(mis_ab)
        return torch.stack(parts, dim=-1)

    def _run_loop(
        self,
        sources: Sequence[Source],
        vectors: torch.Tensor,
        q_vectors: torch.Tensor,
        *,
        goal_vec: Optional[torch.Tensor] = None,
        start_idx: Optional[int] = None,
        steps: Optional[int] = None,
        state_intervention=None,
    ):
        budget = self.max_steps if steps is None else steps
        if budget < 1:
            raise ValueError("steps must be positive")
        n_src = len(sources)
        if n_src == 0:
            p = vectors.new_tensor([1.0])
            w = vectors.new_tensor([1.0])
            z = vectors.new_zeros((0, self.width))
            return p, w, p.unsqueeze(0), z, vectors.new_zeros(self.width)

        n_ev = sum(1 for s in sources if s.evidence)
        v_norm = nn.functional.normalize(vectors, dim=-1)
        q_norm = nn.functional.normalize(q_vectors, dim=-1) if q_vectors.numel() else q_vectors
        max_q, g_cos, a_cos, ev_mask = _default_goal_and_anchor(vectors, q_vectors, self.unk_ax, sources, n_ev)
        if goal_vec is not None and float(torch.linalg.norm(goal_vec)) > 1e-8:
            g_cos = v_norm @ nn.functional.normalize(goal_vec, dim=0)
        if start_idx is not None and 0 <= start_idx < n_src:
            a_cos = vectors.new_zeros(n_src)
            a_cos[start_idx] = 1.0

        align = torch.stack([max_q, g_cos, a_cos, ev_mask], dim=-1)
        v_in = nn.functional.dropout(v_norm, p=0.25, training=self.training)
        base = self.norm_in(self.concept(v_in) + self.align_proj(align))
        q_in = nn.functional.dropout(q_norm, p=0.25, training=self.training) if q_norm.numel() else q_norm
        q_base = self.concept(q_in) if q_norm.numel() else base[:1]
        if q_base.shape[0] > 1:
            qw = torch.softmax(self.q_pool(q_base).squeeze(-1), dim=0)
            q_vec = (qw.unsqueeze(-1) * q_base).sum(dim=0)
        else:
            q_vec = q_base[0]
        if goal_vec is not None and float(torch.linalg.norm(goal_vec)) > 1e-8:
            g_emb = self.concept(nn.functional.normalize(goal_vec, dim=0))
            q_vec = self.q_edge(torch.cat([q_vec, g_emb], dim=-1))

        src_i, dst_i, rel_i = self._edge_tensors(sources, vectors.device)
        e_vec = self.rel_embed(rel_i) if rel_i.numel() else vectors.new_zeros((0, self.width))
        deg = base.new_ones(n_src, 1)
        if src_i.numel():
            deg = deg.clone()
            deg.index_add_(0, dst_i, base.new_ones(len(dst_i), 1))
            deg.index_add_(0, src_i, base.new_ones(len(src_i), 1))

        wm_reg, ref_groups = self._build_wm_clusters(sources, vectors.device)
        sync_meta = self._prep_group_sync(ref_groups, vectors.device)
        ev_b = ev_mask > 0.5
        has_vec = (vectors.abs().sum(dim=-1) > 1e-6) | _has_referent(sources, vectors.device)
        cand_b = (ev_b & has_vec) if (ev_b & has_vec).any() else ev_b

        state = base
        probs_steps = []
        state_steps = []
        stops = []
        remaining = base.new_tensor(1.0)
        q_exp = q_vec.unsqueeze(0).expand(n_src, -1)

        for step in range(budget):
            msg = torch.zeros_like(state)
            wm_agg = torch.zeros_like(wm_reg)
            if src_i.numel():
                edge_in_dn = torch.cat([state[src_i], e_vec, q_vec.unsqueeze(0).expand(len(src_i), -1)], dim=-1)
                edge_in_up = torch.cat([state[dst_i], e_vec, q_vec.unsqueeze(0).expand(len(dst_i), -1)], dim=-1)
                msg.index_add_(0, dst_i, self.msg_down(edge_in_dn))
                msg.index_add_(0, src_i, self.msg_up(edge_in_up))

                w_dn = torch.sigmoid(self.route_dn(edge_in_dn)).view(len(src_i), self.k_reg, self.k_reg)
                w_up = torch.sigmoid(self.route_up(edge_in_up)).view(len(dst_i), self.k_reg, self.k_reg)
                p_dn = torch.einsum("edk,ker->der", w_dn, wm_reg[:, src_i, :])
                p_up = torch.einsum("edk,ker->der", w_up, wm_reg[:, dst_i, :])
                wm_agg.index_add_(1, dst_i, p_dn)
                wm_agg.index_add_(1, src_i, p_up)

            msg = msg / deg
            wm_max = wm_agg.max(dim=-1, keepdim=True).values.clamp_min(1.0)
            wm_in = wm_agg / wm_max
            ret = torch.sigmoid(self.wm_retain(state)).T.unsqueeze(-1)
            wm_reg = self._sync_wm(torch.clamp(ret * wm_reg + wm_in, 0.0, 1.0), sync_meta)

            bind_f = self._bind_features(wm_reg)
            bind_emb = self.bind_proj(bind_f)
            state = self._sync_state(
                self.node_norm(self.node_update(torch.cat([msg, state * msg, base, q_exp, bind_emb], dim=-1), state)),
                sync_meta,
            )
            if state_intervention is not None:
                state = state_intervention(step, state, sources)
            state_steps.append(state)

            if ev_b.any():
                ev_state = state[ev_b]
                ev_bind = bind_f[ev_b]
                ev_q = q_exp[:ev_state.shape[0]]
                att_l = self.ctx_attn(torch.cat([ev_state, ev_q], dim=-1)).squeeze(-1)
                att_w = torch.softmax(att_l, dim=0).unsqueeze(-1)
                ctx = (att_w * ev_state).sum(dim=0)
                ctx_bind = (att_w * ev_bind).sum(dim=0)
                mean_bind = ev_bind.mean(dim=0)
                pooled = ev_state.mean(dim=0)
            else:
                ctx = q_vec * 0.0
                pooled = q_vec * 0.0
                ctx_bind = bind_f.new_zeros(self.n_bind)
                mean_bind = bind_f.new_zeros(self.n_bind)

            ctx_exp = ctx.unsqueeze(0).expand(n_src, -1)
            feats = torch.cat([state, q_exp, ctx_exp, max_q.unsqueeze(-1), g_cos.unsqueeze(-1), a_cos.unsqueeze(-1), bind_f], dim=-1)
            r_log = self.root_head(feats).squeeze(-1).masked_fill(~cand_b, -1e9)
            a_log = self.abstain_head(torch.cat([pooled, ctx, q_vec, ctx_bind, mean_bind], dim=-1)).reshape(1)
            probs_steps.append(torch.softmax(torch.cat([r_log, a_log], dim=0), dim=0))

            stop_p = torch.sigmoid(self.halt_head(torch.cat([pooled, ctx, q_vec], dim=-1))).squeeze()
            w_t = remaining if step == budget - 1 else remaining * stop_p
            stops.append(w_t)
            remaining = remaining * (1.0 - stop_p)

        weights = torch.stack(stops)
        probs = torch.stack(probs_steps)
        mix_probs = (weights.unsqueeze(-1) * probs).sum(dim=0)
        state_mix = (weights.view(-1, 1, 1) * torch.stack(state_steps)).sum(dim=0)
        return mix_probs, weights, probs, state_mix, q_vec

    def _child_probs_for_root(self, state_mix: torch.Tensor, q_vec: torch.Tensor, root_idx: int) -> torch.Tensor:
        n_src = state_mix.shape[0]
        if n_src == 0 or not (0 <= root_idx < n_src):
            return state_mix.new_zeros(n_src)
        s_r = state_mix[root_idx].unsqueeze(0).expand(n_src, -1)
        q_r = q_vec.to(state_mix.dtype).unsqueeze(0).expand(n_src, -1)
        return torch.sigmoid(self.child_head(torch.cat([s_r, state_mix, q_r], dim=-1)).squeeze(-1).float())

    def forward(
        self,
        sources: Sequence[Source],
        vectors: torch.Tensor,
        q_vectors: torch.Tensor,
        *,
        goal_vec: Optional[torch.Tensor] = None,
        start_idx: Optional[int] = None,
        steps: Optional[int] = None,
        state_intervention=None,
    ):
        mix_probs, weights, probs, state_mix, q_vec = self._run_loop(
            sources, vectors, q_vectors,
            goal_vec=goal_vec, start_idx=start_idx, steps=steps, state_intervention=state_intervention,
        )
        n_src = len(sources)
        if n_src == 0:
            return mix_probs, weights, probs, vectors.new_zeros((0, 0))
        s_i = state_mix.unsqueeze(1).expand(n_src, n_src, -1)
        s_j = state_mix.unsqueeze(0).expand(n_src, n_src, -1)
        q_ij = q_vec.view(1, 1, -1).expand(n_src, n_src, -1)
        mix_children = torch.sigmoid(self.child_head(torch.cat([s_i, s_j, q_ij], dim=-1)).squeeze(-1))
        return mix_probs, weights, probs, mix_children

    def _loss_from_outputs(
        self,
        sources: Sequence[Source],
        device,
        probs: torch.Tensor,
        per_step: torch.Tensor,
        state_mix: torch.Tensor,
        q_vec: torch.Tensor,
        target_root: int | Sequence[int],
        target_children: Sequence[int] = (),
    ) -> torch.Tensor:
        targets = [target_root] if isinstance(target_root, int) else list(target_root)
        valid_t = [t for t in targets if 0 <= t < len(probs)]
        target_mass = sum(probs[t] for t in valid_t) if valid_t else probs[-1]
        root_loss = -torch.log(target_mass.clamp_min(1e-9))
        total = root_loss
        if per_step.shape[0] > 1:
            final_mass = sum(per_step[-1, t] for t in valid_t) if valid_t else per_step[-1, -1]
            total = total + 0.25 * (-torch.log(final_mass.clamp_min(1e-9)))
        n_src = len(sources)
        if valid_t and 0 <= valid_t[0] < n_src and state_mix.numel() > 0:
            main_root = valid_t[0]
            # Only the chosen node's own subtree may be kept, so only it is trained (same rule as predict).
            below = {j for j in _descendants(sources, main_root) if sources[j].evidence}
            wanted = below.intersection(target_children)
            tgt = torch.tensor([1.0 if i in wanted else 0.0 for i in range(n_src)], device=device, dtype=torch.float32)
            ev_other = torch.tensor([1.0 if i in below else 0.0 for i in range(n_src)], device=device, dtype=torch.float32)
            pos_m = (tgt > 0.5) & (ev_other > 0.5)
            neg_m = (tgt <= 0.5) & (ev_other > 0.5)
            cp = self._child_probs_for_root(state_mix, q_vec, main_root).clamp(1e-6, 1.0 - 1e-6)
            bce = -(tgt * torch.log(cp) + (1.0 - tgt) * torch.log(1.0 - cp))
            if below:
                n_neg = len(below) - len(wanted)
                pos_l = (bce * pos_m).sum() / max(1, len(wanted))
                neg_l = (bce * neg_m).sum() / max(1, n_neg)
                w_child = 0.35 if wanted else 0.15
                total = total + w_child * (pos_l + neg_l) / (int(bool(wanted)) + int(n_neg > 0))
        return total

    def loss(
        self,
        sources: Sequence[Source],
        vectors: torch.Tensor,
        q_vectors: torch.Tensor,
        target_root: int | Sequence[int],
        target_children: Sequence[int] = (),
        *,
        goal_vec: Optional[torch.Tensor] = None,
        start_idx: Optional[int] = None,
    ) -> torch.Tensor:
        probs, _weights, per_step, state_mix, q_vec = self._run_loop(
            sources, vectors, q_vectors, goal_vec=goal_vec, start_idx=start_idx
        )
        return self._loss_from_outputs(
            sources, vectors.device, probs, per_step, state_mix, q_vec, target_root, target_children
        )

    def loss_batch(
        self,
        items: Sequence[Tuple[Sequence[Source], torch.Tensor, torch.Tensor, int | Sequence[int], Sequence[int]]],
        *,
        steps: Optional[int] = None,
    ) -> torch.Tensor:
        """Packed multi-graph forward+loss with shared node/edge/GRU kernels on GPU or CPU."""
        if not items:
            return next(self.parameters()).new_tensor(0.0)
        if len(items) == 1:
            s, v, qv, tr, tc = items[0]
            return self.loss(s, v, qv, tr, tc)

        budget = self.max_steps if steps is None else steps
        device = items[0][1].device
        g_meta = []
        v_list, qv_list, align_list = [], [], []
        src_edges, dst_edges, rel_edges = [], [], []
        g_id_list: List[int] = []
        ev_all_list: List[bool] = []
        has_vec_raw: List[torch.Tensor] = []
        node_offset = 0
        max_r = 1
        graph_clusters: List[Tuple[torch.Tensor, List[List[int]], int, int]] = []

        for b_idx, (sources, vectors, q_vectors, _tr, _tc) in enumerate(items):
            n_s = len(sources)
            if n_s == 0:
                continue
            gi = len(g_meta)
            n_ev = sum(1 for s in sources if s.evidence)
            v_norm = nn.functional.normalize(vectors, dim=-1)
            q_norm = nn.functional.normalize(q_vectors, dim=-1) if q_vectors.numel() else q_vectors
            max_q, g_cos, a_cos, ev_mask = _default_goal_and_anchor(vectors, q_vectors, self.unk_ax, sources, n_ev)
            align = torch.stack([max_q, g_cos, a_cos, ev_mask], dim=-1)
            v_list.append(v_norm)
            align_list.append(align)
            qv_list.append(q_norm)
            si, di, ri = self._edge_tensors(sources, device)
            if si.numel():
                src_edges.append(si + node_offset)
                dst_edges.append(di + node_offset)
                rel_edges.append(ri)
            wm_g, rgrps = self._build_wm_clusters(sources, device)
            max_r = max(max_r, wm_g.shape[2])
            shifted_grps = [[node_offset + u for u in g] for g in rgrps]
            graph_clusters.append((wm_g, shifted_grps, node_offset, node_offset + n_s))
            g_id_list.extend([gi] * n_s)
            ev_all_list.extend(s.evidence for s in sources)
            has_vec_raw.append((vectors.abs().sum(dim=-1) > 1e-6) | _has_referent(sources, device))
            g_meta.append((b_idx, node_offset, node_offset + n_s, len(q_norm)))
            node_offset += n_s

        if not g_meta:
            return next(self.parameters()).new_tensor(0.0)

        n_graphs = len(g_meta)
        g_id_nodes = torch.tensor(g_id_list, dtype=torch.long, device=device)
        ev_all = torch.tensor(ev_all_list, dtype=torch.bool, device=device)
        has_vec_all = torch.cat(has_vec_raw, dim=0)
        # Per-graph fallback: only fall back to ev_all if a graph has zero evidence nodes with non-zero vectors
        cand_raw = ev_all & has_vec_all
        has_cand_g = torch.zeros(n_graphs, dtype=torch.long, device=device).index_add(0, g_id_nodes, cand_raw.long()) > 0
        cand_all = torch.where(has_cand_g[g_id_nodes], cand_raw, ev_all)

        v_all = nn.functional.dropout(torch.cat(v_list, dim=0), p=0.25, training=self.training)
        align_all = torch.cat(align_list, dim=0)
        base_all = self.norm_in(self.concept(v_all) + self.align_proj(align_all))

        q_nonempty = [q for q in qv_list if q.numel()]
        if q_nonempty:
            q_cat = nn.functional.dropout(torch.cat(q_nonempty, dim=0), p=0.25, training=self.training)
            q_emb_cat = self.concept(q_cat)
            q_attn_cat = self.q_pool(q_emb_cat).squeeze(-1)
        else:
            q_emb_cat = base_all[:0]
            q_attn_cat = base_all[:0, 0]

        q_vecs = []
        q_off = 0
        for _b_idx, n0, _n1, q_len in g_meta:
            if q_len > 1:
                qb = q_emb_cat[q_off:q_off + q_len]
                qw = torch.softmax(q_attn_cat[q_off:q_off + q_len].float(), dim=0).to(qb.dtype)
                q_vecs.append((qw.unsqueeze(-1) * qb).sum(dim=0))
            elif q_len == 1:
                q_vecs.append(q_emb_cat[q_off])
            else:
                q_vecs.append(base_all[n0])
            q_off += q_len
        q_mat = torch.stack(q_vecs, dim=0)  # [B, W]
        q_exp_all = q_mat[g_id_nodes]

        src_i = torch.cat(src_edges) if src_edges else torch.empty((0,), dtype=torch.long, device=device)
        dst_i = torch.cat(dst_edges) if dst_edges else torch.empty((0,), dtype=torch.long, device=device)
        rel_i = torch.cat(rel_edges) if rel_edges else torch.empty((0,), dtype=torch.long, device=device)
        e_vec = (self.rel_embed(rel_i) if rel_i.numel() else base_all.new_zeros((0, self.width))).to(base_all.dtype)
        deg = base_all.new_ones(node_offset, 1)
        if src_i.numel():
            deg = deg.clone()
            deg.index_add_(0, dst_i, base_all.new_ones(len(dst_i), 1))
            deg.index_add_(0, src_i, base_all.new_ones(len(src_i), 1))

        wm_reg = torch.zeros((self.k_reg, node_offset, max_r), dtype=torch.float32, device=device)
        all_ref_groups: List[List[int]] = []
        for wm_g, shifted_grps, n0, n1 in graph_clusters:
            wm_reg[:, n0:n1, :wm_g.shape[2]] = wm_g
            all_ref_groups.extend(shifted_grps)
        batch_sync_meta = self._prep_group_sync(all_ref_groups, device)

        ev_idx = torch.nonzero(ev_all, as_tuple=False).squeeze(-1)
        g_id_ev = g_id_nodes[ev_idx]
        ev_cnt_raw = torch.zeros(n_graphs, dtype=torch.float32, device=device).index_add(
            0, g_id_ev, torch.ones(len(ev_idx), dtype=torch.float32, device=device)
        )
        has_ev_g = (ev_cnt_raw > 0).float().unsqueeze(-1)
        ev_cnt_g = ev_cnt_raw.clamp_min(1.0).unsqueeze(-1)

        state = base_all
        rem = torch.ones(n_graphs, dtype=torch.float32, device=device)
        w_steps: List[torch.Tensor] = []
        p_nodes_steps: List[torch.Tensor] = []
        p_abst_steps: List[torch.Tensor] = []
        states_per_step: List[torch.Tensor] = []

        for step in range(budget):
            msg = torch.zeros_like(state)
            wm_agg = torch.zeros_like(wm_reg)
            if src_i.numel():
                edge_in_dn = torch.cat([state[src_i], e_vec, q_exp_all[src_i]], dim=-1)
                edge_in_up = torch.cat([state[dst_i], e_vec, q_exp_all[dst_i]], dim=-1)
                msg.index_add_(0, dst_i, self.msg_down(edge_in_dn).to(msg.dtype))
                msg.index_add_(0, src_i, self.msg_up(edge_in_up).to(msg.dtype))
                w_dn = torch.sigmoid(self.route_dn(edge_in_dn).float()).view(len(src_i), self.k_reg, self.k_reg)
                w_up = torch.sigmoid(self.route_up(edge_in_up).float()).view(len(dst_i), self.k_reg, self.k_reg)
                wm_agg.index_add_(1, dst_i, torch.einsum("edk,ker->der", w_dn, wm_reg[:, src_i, :]).to(wm_agg.dtype))
                wm_agg.index_add_(1, src_i, torch.einsum("edk,ker->der", w_up, wm_reg[:, dst_i, :]).to(wm_agg.dtype))

            msg = (msg / deg).to(state.dtype)
            wm_max = wm_agg.max(dim=-1, keepdim=True).values.clamp_min(1.0)
            ret = torch.sigmoid(self.wm_retain(state).float()).T.unsqueeze(-1)
            wm_reg = self._sync_wm(torch.clamp(ret * wm_reg + wm_agg / wm_max, 0.0, 1.0), batch_sync_meta)

            bind_f = self._bind_features(wm_reg)
            bind_emb = self.bind_proj(bind_f.to(state.dtype))
            state = self._sync_state(
                self.node_norm(self.node_update(torch.cat([msg, state * msg, base_all, q_exp_all, bind_emb], dim=-1), state)).to(base_all.dtype),
                batch_sync_meta,
            )
            states_per_step.append(state)

            att_logits_all = self.ctx_attn(torch.cat([state, q_exp_all], dim=-1)).squeeze(-1).float()
            if len(ev_idx):
                att_ev = att_logits_all[ev_idx]
                att_max = torch.full((n_graphs,), -1e9, dtype=torch.float32, device=device).scatter_reduce(
                    0, g_id_ev, att_ev, reduce="amax", include_self=True
                )
                att_exp = torch.exp(att_ev - att_max[g_id_ev])
                att_sum = torch.zeros(n_graphs, dtype=torch.float32, device=device).index_add(0, g_id_ev, att_exp).clamp_min(1e-9)
                aw = (att_exp / att_sum[g_id_ev]).unsqueeze(-1)
                ev_s = state[ev_idx].float()
                ev_b = bind_f[ev_idx].float()
                ctx_g = torch.zeros((n_graphs, self.width), dtype=torch.float32, device=device).index_add(0, g_id_ev, aw * ev_s) * has_ev_g
                ctx_bind_g = torch.zeros((n_graphs, self.n_bind), dtype=torch.float32, device=device).index_add(0, g_id_ev, aw * ev_b) * has_ev_g
                pooled_g = (torch.zeros((n_graphs, self.width), dtype=torch.float32, device=device).index_add(0, g_id_ev, ev_s) / ev_cnt_g) * has_ev_g
                mean_bind_g = (torch.zeros((n_graphs, self.n_bind), dtype=torch.float32, device=device).index_add(0, g_id_ev, ev_b) / ev_cnt_g) * has_ev_g
            else:
                ctx_g = torch.zeros((n_graphs, self.width), dtype=torch.float32, device=device)
                pooled_g = torch.zeros((n_graphs, self.width), dtype=torch.float32, device=device)
                ctx_bind_g = torch.zeros((n_graphs, self.n_bind), dtype=torch.float32, device=device)
                mean_bind_g = torch.zeros((n_graphs, self.n_bind), dtype=torch.float32, device=device)

            ctx_exp_all = ctx_g.to(state.dtype)[g_id_nodes]
            feats_all = torch.cat([
                state, q_exp_all, ctx_exp_all,
                align_all[:, 0:1].to(state.dtype), align_all[:, 1:2].to(state.dtype), align_all[:, 2:3].to(state.dtype),
                bind_f.to(state.dtype),
            ], dim=-1)
            r_log_all = self.root_head(feats_all).squeeze(-1).float().masked_fill(~cand_all, -1e9)
            pooled_mat = torch.cat([pooled_g, ctx_g, q_mat.float(), ctx_bind_g, mean_bind_g], dim=-1).to(state.dtype)
            a_logs = self.abstain_head(pooled_mat).squeeze(-1).float()
            stop_ps = torch.sigmoid(self.halt_head(pooled_mat[:, :self.width * 3]).squeeze(-1).float())

            max_r_g = torch.full((n_graphs,), -1e9, dtype=torch.float32, device=device).scatter_reduce(
                0, g_id_nodes, r_log_all, reduce="amax", include_self=True
            )
            g_max = torch.maximum(max_r_g, a_logs)
            exp_r = torch.exp(r_log_all - g_max[g_id_nodes]) * cand_all.float()
            exp_a = torch.exp(a_logs - g_max)
            denom = exp_a.index_add(0, g_id_nodes, exp_r).clamp_min(1e-9)
            p_nodes_steps.append(exp_r / denom[g_id_nodes])
            p_abst_steps.append(exp_a / denom)

            w_t = rem if step == budget - 1 else rem * stop_ps
            w_steps.append(w_t)
            rem = rem * (1.0 - stop_ps)

        w_stack = torch.stack(w_steps, dim=0)  # [T, B]
        pn_stack = torch.stack(p_nodes_steps, dim=0)  # [T, N_tot]
        pa_stack = torch.stack(p_abst_steps, dim=0)  # [T, B]
        mix_p_nodes = (w_stack[:, g_id_nodes] * pn_stack).sum(dim=0)
        mix_p_abst = (w_stack * pa_stack).sum(dim=0)
        state_stack = torch.stack(states_per_step, dim=0)  # [T, N_tot, W]
        state_mix = (w_stack[:, g_id_nodes].unsqueeze(-1).to(state_stack.dtype) * state_stack).sum(dim=0)

        losses = []
        for gi, (b_idx, n0, n1, _qlen) in enumerate(g_meta):
            sources, _vec, _qv, tr, tc = items[b_idx]
            n_s = n1 - n0
            mix_probs = torch.cat([mix_p_nodes[n0:n1], mix_p_abst[gi:gi + 1]], dim=0)
            if budget > 1:
                per_step = torch.cat([pn_stack[:, n0:n1], pa_stack[:, gi:gi + 1]], dim=1)
            else:
                per_step = mix_probs.unsqueeze(0)
            losses.append(self._loss_from_outputs(sources, device, mix_probs, per_step, state_mix[n0:n1], q_mat[gi], tr, tc))
        return torch.stack(losses).mean()

    def materialize(
        self,
        sources: Sequence[Source],
        root_idx: int,
        child_indices: Sequence[int] = (),
        link_rel: Optional[str] = None,
    ) -> Workspace:
        """Commit the predicted grounded subtree into an auditable Workspace, preserving intra-tree nesting."""
        rels = list(self.relations)
        use_rel = link_rel if (link_rel in rels) else (rels[0] if rels else "MODIFICATION")
        if use_rel not in rels:
            rels.append(use_rel)
        rel_id = rels.index(use_rel)
        ws = Workspace(list(sources), rels, capacity=max(self.config.get("max_steps", 6) * 4, len(sources) + 4, 32))
        if not sources or root_idx >= len(sources) or not sources[root_idx].evidence:
            ws.apply(Edit("ABSTAIN"))
            return ws

        ws.apply(Edit("IMPORT", root_idx))
        src_to_slot: Dict[int, int] = {root_idx: 0}

        # Map intra-tree parent edges so multi-level clauses keep their syntax links
        src_parent: Dict[int, Tuple[int, str]] = {}
        root_prov = sources[root_idx].provenance
        for i, s in enumerate(sources):
            if s.provenance != root_prov:
                continue
            for j, rel in s.links:
                if 0 <= j < len(sources) and sources[j].provenance == root_prov and rel not in BRIDGE_RELS:
                    src_parent[j] = (i, rel)

        child_set = {ci for ci in child_indices if 0 <= ci < len(sources) and ci != root_idx and sources[ci].evidence}
        ordered_children: List[int] = []
        seen_c: Set[int] = {root_idx}
        # BFS from root_idx within selected child_set first so ancestors precede descendants
        queue = [root_idx]
        while queue:
            cur = queue.pop(0)
            for j, rel in sources[cur].links:
                if j in child_set and j not in seen_c and rel not in BRIDGE_RELS:
                    seen_c.add(j)
                    ordered_children.append(j)
                    queue.append(j)
        for ci in child_indices:
            if ci in child_set and ci not in seen_c:
                seen_c.add(ci)
                ordered_children.append(ci)

        for ci in ordered_children:
            ws.apply(Edit("IMPORT", ci))
            c_slot = len(ws.nodes) - 1
            src_to_slot[ci] = c_slot
            p_info = src_parent.get(ci)
            p_slot = src_to_slot.get(p_info[0], 0) if p_info is not None else 0
            src_rel = sources[ci].node.rel
            r_id = rels.index(src_rel) if src_rel in rels else rel_id
            try:
                ws.apply(Edit("LINK", p_slot, c_slot, r_id))
            except ValueError:
                if p_slot != 0:
                    ws.apply(Edit("LINK", 0, c_slot, r_id))

        ws.apply(Edit("SELECT_ANSWER", 0))
        try:
            ws.apply(Edit("HALT"))
        except ValueError:
            ws = Workspace(list(sources), rels, capacity=ws.capacity)
            ws.apply(Edit("ABSTAIN"))
        return ws

    @torch.no_grad()
    def predict(
        self,
        sources: Sequence[Source],
        vectors: torch.Tensor,
        q_vectors: torch.Tensor,
        *,
        goal_vec: Optional[torch.Tensor] = None,
        start_idx: Optional[int] = None,
        steps: Optional[int] = None,
        child_thr: float = 0.55,
        state_intervention=None,
    ):
        probs, weights, per_step, state_mix, q_vec = self._run_loop(
            sources,
            vectors,
            q_vectors,
            goal_vec=goal_vec,
            start_idx=start_idx,
            steps=steps,
            state_intervention=state_intervention,
        )
        choice = int(probs.argmax().item())
        children: List[int] = []
        if 0 <= choice < len(sources) and state_mix.numel() > 0:
            row = self._child_probs_for_root(state_mix, q_vec, choice).tolist()
            children = [j for j in _descendants(sources, choice) if sources[j].evidence and row[j] >= child_thr]
        ws = self.materialize(sources, choice, children)
        trace = {
            "halt_weights": weights.tolist(),
            "per_step_choice": per_step.argmax(-1).tolist(),
            "confidence": float(probs[choice].item()),
            "children": children,
        }
        return choice, children, ws, trace

    def save(self, path):
        torch.save({"config": self.config, "model_state": self.state_dict()}, path)

    @classmethod
    def load(cls, path):
        blob = torch.load(path, map_location="cpu")
        model = cls(**blob["config"])
        model.load_state_dict(blob["model_state"])
        return model


def _attach_cross_source_bridges(sources: Sequence[Source], vectors: "np.ndarray") -> None:
    """Connect shared entity referents and high-cosine USVS concepts across separate trees."""
    import numpy as np
    if len(sources) < 2:
        return
    # Group by provenance tree so bridges only connect distinct sources (preserving syntax edges inside one tree)
    prov = [s.provenance for s in sources]
    # Exact referent / KIND_NAME matches
    ref_groups: Dict[str, List[int]] = {}
    for i, s in enumerate(sources):
        if s.referent is not None:
            ref_groups.setdefault(str(s.referent), []).append(i)
    for idxs in ref_groups.values():
        if len(idxs) < 2:
            continue
        for a, b in zip(idxs[:-1], idxs[1:]):
            if prov[a] != prov[b]:
                if (b, REL_REF_BRIDGE) not in sources[a].links:
                    sources[a].links.append((b, REL_REF_BRIDGE))
                if (a, REL_REF_BRIDGE) not in sources[b].links:
                    sources[b].links.append((a, REL_REF_BRIDGE))

    # Language-neutral USVS content concept bridges for non-event nodes (avoid cross-wiring distinct VERB event arguments)
    nz_counts = (vectors != 0).sum(axis=1)
    content_idxs = [
        i for i in range(len(sources))
        if int(nz_counts[i]) > 4 and sources[i].node.pos != "VERB"
    ]
    if len(content_idxs) >= 2:
        c_vecs = vectors[content_idxs]
        sims = c_vecs @ c_vecs.T
        for ii, i in enumerate(content_idxs):
            for jj in range(ii + 1, len(content_idxs)):
                j = content_idxs[jj]
                if prov[i] != prov[j] and float(sims[ii, jj]) >= 0.85:
                    if (j, REL_CONCEPT_BRIDGE) not in sources[i].links:
                        sources[i].links.append((j, REL_CONCEPT_BRIDGE))
                    if (i, REL_CONCEPT_BRIDGE) not in sources[j].links:
                        sources[j].links.append((i, REL_CONCEPT_BRIDGE))


def encode_context(trees, question, usvs, *, reading_opts=None):
    """Adapt Reader/Memory Trees or USVSReadings to bridged immutable Sources; question nodes are non-evidence."""
    import numpy as np
    from .tree import walk
    sources, vectors = [], []
    q_tree = question.tree if hasattr(question, "tree") else question
    for prov_idx, (provenance, obj) in enumerate(trees):
        tree = obj.tree if hasattr(obj, "tree") else obj
        opts_map = reading_opts[prov_idx] if (reading_opts is not None and prov_idx < len(reading_opts)) else None
        for n, _, _ in walk(tree.root):
            n_opts = opts_map.get(n.token_index) if (opts_map is not None and n.token_index is not None) else None
            ref = n.lemma if n.kind == KIND_NAME else None
            sources.append(Source(n, str(provenance), ref, True))
            vectors.append(_node_usvs_vector(n, usvs, node_opt_idxs=n_opts))
    qnodes = [n for n, _, _ in walk(q_tree.root)]
    qvectors = [_node_usvs_vector(n, usvs) for n in qnodes]
    for n, v in zip(qnodes, qvectors):
        sources.append(Source(n, "question", n.lemma if n.kind == KIND_NAME else None, False))
        vectors.append(v)
    indices = {id(source.node): i for i, source in enumerate(sources)}
    for source in sources:
        source.links = [(indices[id(child)], child.rel) for child in source.node.children if id(child) in indices]
    v_mat = np.stack(vectors) if vectors else np.zeros((0, len(usvs.axes)), dtype=np.float32)
    q_mat = np.stack(qvectors) if qvectors else np.zeros((0, len(usvs.axes)), dtype=np.float32)
    _attach_cross_source_bridges(sources, v_mat)
    return sources, torch.tensor(v_mat), torch.tensor(q_mat)


def encode_readings(slots, question_reading, usvs, *, extra_trees=(), max_assignments: int = 4):
    """Build cross-sentence bridged Source graphs from active SentenceSlots (coherent reading combinations)."""
    import itertools
    if not slots:
        return []
    per_slot = []
    for s_idx, slot in enumerate(slots):
        idxs = list(slot.active) if slot.active else list(range(len(slot.readings)))
        per_slot.append([(s_idx, ri) for ri in idxs[:max_assignments]])
    combos = list(itertools.product(*per_slot))[:max_assignments]
    out = []
    for combo in combos:
        trees = []
        opts = []
        for s_idx, ri in combo:
            slot = slots[s_idx]
            trees.append((f"slot_{s_idx}_r{ri}", slot.readings[ri].tree))
            opt = slot.active_opts[ri] if ri < len(slot.active_opts) else {}
            opts.append(opt)
        for ex_i, (prov, tr) in enumerate(extra_trees):
            trees.append((f"{prov}_{ex_i}", tr))
            opts.append({})
        sources, vectors, q_vectors = encode_context(trees, question_reading, usvs, reading_opts=opts)
        out.append((combo, sources, vectors, q_vectors))
    return out


def answer_from_trees(model, trees, question, usvs, decoder, max_edits=24):
    from .types import Answer
    sources, vectors, q = encode_context(trees, question, usvs)
    device = next(model.parameters()).device
    ws = model.rollout(sources, vectors.to(device), q.to(device), max_edits)
    tree = ws.answer_tree()
    if tree is None:
        return Answer(None, False), ws
    decoded = decoder.decode_tree(tree)
    return Answer(decoded.text, True, support=tree), ws


def answer_from_memory(model, memory, question, decoder, fact_bank=None, fact_k=3, max_edits=24):
    """Use the existing FactBank retriever as bounded context, never as an answer rule.

    Retrieval is currently once per question, not a learned per-edit retrieval policy.
    Returned workspace audits retain separate episodic/factual provenance IDs.
    """
    episodes = list(memory.trees())
    facts = [] if fact_bank is None else fact_bank.retrieve(
        episodes, question, memory.usvs, memory._sqrt_idf(), k=fact_k)
    trees = [(f"{st.layer}:{st.nid}", st.tree) for st in episodes + facts]
    return answer_from_trees(model, trees, question, memory.usvs, decoder, max_edits)
