"""Learned grammatical-tree to typed-query adapter. No lexical inference rules."""
import numpy as np
import torch
from torch import nn
from .tree import walk

class ProseBridge(nn.Module):
    def __init__(self,d_axes,width=32,n_kinds=3,n_relations=2,relations=None):
        super().__init__(); self.config=dict(d_axes=d_axes,width=width,n_kinds=n_kinds,n_relations=n_relations,relations=relations or [])
        self.relations=relations or []; self.edge_labels=nn.Embedding(len(self.relations)+1,width)
        self.project=nn.Linear(d_axes,width); self.up=nn.Linear(width,width); self.down=nn.Linear(width,width)
        self.update=nn.GRUCell(width,width); self.start=nn.Linear(width*2,1); self.target=nn.Linear(width*2,1)
        self.kind=nn.Linear(width,n_kinds); self.goal=nn.Linear(width,n_kinds); self.relation=nn.Linear(width,n_relations)
    def forward(self,v,parents):
        h=torch.tanh(self.project(v))
        for _ in range(2):
            msg=torch.zeros_like(h)
            for child,parent,relation in parents:
                rid=self.relations.index(relation) if relation in self.relations else len(self.relations)
                role=self.edge_labels.weight[rid]
                msg[parent]=msg[parent]+self.up(h[child])+role; msg[child]=msg[child]+self.down(h[parent])+role
            h=self.update(msg,h)
        pooled=h.mean(0); read=torch.cat([h,pooled.expand(len(h),-1)],dim=-1)
        return self.start(read).squeeze(-1),self.target(read).squeeze(-1),self.kind(h),self.goal(pooled),self.relation(pooled)
    def save(self,p): torch.save({'config':self.config,'state':self.state_dict()},p)
    @classmethod
    def load(cls,p):
        d=torch.load(p,map_location='cpu'); m=cls(**d['config']); m.load_state_dict(d['state']); return m


def tree_features(tree,usvs):
    nodes=[n for n,_,_ in walk(tree.root) if n.token_index is not None]; indices={id(n):i for i,n in enumerate(nodes)}
    vectors=[]; parents=[]
    for i,n in enumerate(nodes):
        candidates=[usvs.sense_dense(s) for s in ([n.sense] if n.sense else n.senses[:3])]
        candidates=[v for v in candidates if v is not None]
        v=np.mean(candidates,axis=0) if candidates else np.zeros(len(usvs.axes),dtype=np.float32)
        vectors.append(v/(np.linalg.norm(v)+1e-8))
        for child in n.children:
            if id(child) in indices: parents.append((indices[id(child)],i,child.rel))
    return nodes,torch.tensor(np.stack(vectors),dtype=torch.float32),parents

@torch.no_grad()
def interpret_tree(bridge,tree,usvs,kind_names,relation_names,question=False):
    nodes,v,parents=tree_features(tree,usvs); a,b,k,g,r=bridge(v,parents)
    i=int(a.argmax()); j=int(b.argmax())
    if question: return {'start':nodes[i].lemma,'target_kind':kind_names[int(g.argmax())],'relation':relation_names[int(r.argmax())]}
    return {'source':nodes[i].lemma,'target':nodes[j].lemma,'source_kind':kind_names[int(k[i].argmax())],'target_kind':kind_names[int(k[j].argmax())],'relation':relation_names[int(r.argmax())], 'source_node':nodes[i], 'target_node':nodes[j]}
