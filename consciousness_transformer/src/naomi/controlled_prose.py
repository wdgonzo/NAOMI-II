"""Controlled prose session: learned adapter + explicit memory lifecycle + goal model."""
import copy
import torch
from .memory import Memory,LAYER_LONG
from .prose_bridge import interpret_tree
from .semantic_goal_loop import SemanticQuery
from .types import Node,Tree,REL_ROOT

class ControlledProseSession:
    def __init__(self,reader,bridge,model,usvs,axes,spec,grounding,decoder):
        self.reader=reader; self.bridge=bridge; self.model=model; self.usvs=usvs; self.spec=spec; self.grounding=grounding; self.decoder=decoder
        self.axes=[usvs.axes.index(x) for x in axes]; self.memory=Memory(usvs=usvs); self.active={}; self.events=[]
    def vector(self,sense):
        v=torch.tensor(self.usvs.sense_dense(sense)[self.axes],dtype=torch.float32)
        return torch.nn.functional.normalize(v,dim=0)
    def teach(self,text,replaces=None):
        if replaces is not None and replaces not in self.active: raise ValueError('replacement must reference an active fact')
        tree=self.reader.read(text).tree
        if tree is None: raise ValueError('reader returned no tree')
        fact=interpret_tree(self.bridge,tree,self.usvs,self.spec['kind_names'],self.spec['relation_names'])
        nid=self.memory.store(tree,layer=LAYER_LONG,provenance={'text':text,'replaces':replaces})
        if replaces is not None: del self.active[replaces]
        self.active[nid]=fact; self.events.append({'teach':nid,'replaces':replaces}); return nid
    def solve(self,facts,query):
        kinds={}; nodes={}
        for f in facts:
            for role in ('source','target'):
                key=f[role]; kinds[key]=f[role+'_kind']
                nodes[key]=f.get(role+'_node',Node(REL_ROOT,key,0,key,'NOUN'))
        names=list(kinds)
        if not names or query['start'] not in kinds: return {'answer':None,'decoded':None,'copied':None,'reason':'no_referent'}
        idx={x:i for i,x in enumerate(names)}
        vectors=torch.stack([self.vector(self.grounding['kind_senses'][kinds[x]]) for x in names])
        edges=torch.tensor([[idx[f['source']],idx[f['target']]] for f in facts],dtype=torch.long).reshape(-1,2).T
        ev=torch.stack([self.vector(self.grounding['relation_senses'][f['relation']]) for f in facts])
        q=SemanticQuery(idx[query['start']],self.vector(self.grounding['kind_senses'][query['target_kind']]),self.vector(self.grounding['relation_senses'][query['relation']]))
        choice,trace=self.model.predict(vectors,edges,ev,q)
        if choice==len(names): return {'answer':None,'decoded':None,'copied':None,'trace':trace}
        answer=names[choice]; node=copy.deepcopy(nodes[answer]); node.children=[]; node.rel=REL_ROOT; node.token_index=0
        tree=Tree('',node,source='semantic_goal')
        return {'answer':answer,'decoded':self.decoder.decode_tree(tree).text,'copied':self.decoder.decode_tree(tree,preserve_tokens=True).text,'trace':trace}
    def ask(self,text):
        tree=self.reader.read_question(text).tree
        if tree is None: return {'answer':None,'reason':'no_query_tree'}
        query=interpret_tree(self.bridge,tree,self.usvs,self.spec['kind_names'],self.spec['relation_names'],question=True)
        result=self.solve(list(self.active.values()),query); result['query']=query; result['active_records']=list(self.active); return result
