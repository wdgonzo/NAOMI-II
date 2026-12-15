"""Goal-conditioned recurrent evidence state; final-answer supervision only.

This single-referent prototype feeds the existing workspace materializer. It is
not a replacement for learned arbitrary tree edits or a symbolic path solver.
"""
from dataclasses import dataclass
import torch
from torch import nn
from .thought_loop import Workspace, Edit

@dataclass
class SemanticQuery:
    start: int
    target_kind: torch.Tensor
    relation: torch.Tensor

class SemanticGoalLoop(nn.Module):
    def __init__(self, d_axes, width=48, max_steps=6):
        super().__init__()
        self.config=dict(d_axes=d_axes,width=width,max_steps=max_steps)
        self.max_steps=max_steps
        self.concept=nn.Linear(d_axes,width,bias=False)
        self.query=nn.Linear(2*width,width)
        self.anchor=nn.Linear(1,width,bias=False)
        self.edge=nn.Linear(width*3,width)
        self.node_update=nn.GRUCell(width*3,width)
        self.readout=nn.Sequential(nn.Linear(width*2+1,width),nn.Tanh(),nn.Linear(width,1))
        self.abstain=nn.Sequential(nn.Linear(width*2,width),nn.Tanh(),nn.Linear(width,1))
        self.halt=nn.Linear(width*2,1)

    def forward(self, node_vectors, edge_index, edge_vectors, query, steps=None):
        count=len(node_vectors); budget=self.max_steps if steps is None else steps
        if budget<1: raise ValueError('steps must be positive')
        base=self.concept(node_vectors)
        q=self.query(torch.cat([self.concept(query.target_kind),self.concept(query.relation)]))
        anchor=base.new_zeros(count,1); anchor[query.start]=1
        state=base+self.anchor(anchor)
        edge_h=self.concept(edge_vectors)
        goal_cos=nn.functional.normalize(node_vectors,dim=-1) @ nn.functional.normalize(query.target_kind,dim=-1)
        distributions=[]; stops=[]; remaining=base.new_tensor(1.)
        for step in range(budget):
            messages=torch.zeros_like(state)
            if edge_index.numel():
                source,target=edge_index
                # Generic directed learned messages; no traversal/closure oracle.
                msg=self.edge(torch.cat([state[source],edge_h,q.expand(len(source),-1)],dim=-1))
                messages.index_add_(0,target,msg)
            state=self.node_update(torch.cat([messages,base,q.expand(count,-1)],dim=-1),state)
            pooled=state.mean(0)
            scores=self.readout(torch.cat([state,q.expand(count,-1),goal_cos[:,None]],dim=-1)).squeeze(-1)
            null=self.abstain(torch.cat([pooled,q])).reshape(1)
            distributions.append(torch.softmax(torch.cat([scores,null]),dim=0))
            stop=torch.sigmoid(self.halt(torch.cat([pooled,q]))).squeeze()
            weight=remaining if step==budget-1 else remaining*stop
            stops.append(weight); remaining=remaining*(1-stop)
        probs=torch.stack(distributions); weights=torch.stack(stops)
        return (weights[:,None]*probs).sum(0),weights,probs

    def loss(self,node_vectors,edge_index,edge_vectors,query,target):
        probs,weights,_=self(node_vectors,edge_index,edge_vectors,query)
        expected_steps=(weights*torch.arange(1,len(weights)+1,device=weights.device)).sum()
        return -torch.log(probs[target].clamp_min(1e-9))+.001*expected_steps

    @torch.no_grad()
    def predict(self,*args,steps=None):
        probs,weights,per_step=self(*args,steps=steps)
        choice=int(probs.argmax())
        return choice,{'halt_weights':weights.tolist(),'per_step_choice':per_step.argmax(-1).tolist(),'confidence':float(probs[choice])}

    def materialize(self,sources,choice):
        ws=Workspace(sources,[])
        if choice==len(sources): ws.apply(Edit('ABSTAIN'))
        else:
            for edit in (Edit('IMPORT',choice),Edit('SELECT_ANSWER',0),Edit('HALT')): ws.apply(edit)
        return ws

    def save(self,path): torch.save({'config':self.config,'model_state':self.state_dict()},path)
    @classmethod
    def load(cls,path):
        data=torch.load(path,map_location='cpu'); model=cls(**data['config']); model.load_state_dict(data['model_state']); return model

def answer_semantic_goal(model, sources, node_vectors, edge_index, edge_vectors, query, decoder=None):
    """Return a grounded single-referent Answer from an already encoded query.

    Reader-to-query extraction is deliberately not guessed here. No oracle is used.
    """
    from .types import Answer
    if not sources:
        workspace = Workspace([], [])
        workspace.apply(Edit('ABSTAIN'))
        return Answer(None, False), workspace, {'reason': 'empty_memory'}
    device = next(model.parameters()).device
    query = SemanticQuery(query.start, query.target_kind.to(device), query.relation.to(device))
    choice, trace = model.predict(node_vectors.to(device), edge_index.to(device), edge_vectors.to(device), query)
    workspace = model.materialize(sources, choice)
    tree = workspace.answer_tree()
    if tree is None:
        return Answer(None, False), workspace, trace
    text = decoder.decode_tree(tree).text if decoder is not None else tree.root.token
    return Answer(text, True, support=tree), workspace, trace
