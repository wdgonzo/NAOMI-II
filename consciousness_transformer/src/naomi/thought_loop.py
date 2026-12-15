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
        return Tree('', root, source='thought_loop', diagnostics=[{'source_ids': used}])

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


def encode_context(trees, question, usvs):
    """Adapt Reader/Memory trees to immutable sources; question nodes are not evidence.

    `trees` is an iterable of (provenance ID, Tree); FactBank trees use the same API.
    """
    import numpy as np
    from .tree import walk
    sources, vectors = [], []
    width = len(usvs.axes)
    def vector(n):
        sid = n.sense or next(iter(n.senses), None)
        v = usvs.sense_dense(sid) if sid else None
        return np.zeros(width, dtype=np.float32) if v is None else v.astype(np.float32)
    for provenance, tree in trees:
        for n, _, _ in walk(tree.root):
            sources.append(Source(n, str(provenance), n.lemma if n.kind == KIND_NAME else None))
            vectors.append(vector(n))
    qnodes = [n for n, _, _ in walk(question.root)]
    qvectors = [vector(n) for n in qnodes]
    for n, v in zip(qnodes,qvectors):
        sources.append(Source(n, 'question', n.lemma if n.kind == KIND_NAME else None, False)); vectors.append(v)
    indices = {id(source.node): i for i, source in enumerate(sources)}
    for source in sources:
        source.links = [(indices[id(child)], child.rel) for child in source.node.children if id(child) in indices]
    return sources, torch.tensor(np.stack(vectors)), torch.tensor(np.stack(qvectors))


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
