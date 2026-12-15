"""Controlled prose session: learned adapter + explicit memory lifecycle + goal model."""
import copy
import torch
from .memory import Memory,LAYER_LONG
from .prose_bridge import interpret_tree
from .semantic_goal_loop import SemanticQuery
from .type_evidence import TypeClaim, resolve_types
from .types import Node,Tree,REL_ROOT

class ControlledProseSession:
    def __init__(self,reader,bridge,model,usvs,axes,spec,grounding,decoder, *, typed_bank=None, rank_senses=False, sense_ranker=None):
        self.sense_ranker = sense_ranker
        self.rank_senses = rank_senses or sense_ranker is not None
        self.sense_options = {}
        self.typed_bank = typed_bank
        self.story_types = {}
        self.reader=reader; self.bridge=bridge; self.model=model; self.usvs=usvs; self.spec=spec; self.grounding=grounding; self.decoder=decoder
        self.axes=[usvs.axes.index(x) for x in axes]; self.memory=Memory(usvs=usvs); self.active={}; self.events=[]
    def vector(self,sense):
        v=torch.tensor(self.usvs.sense_dense(sense)[self.axes],dtype=torch.float32)
        return torch.nn.functional.normalize(v,dim=0)
    def teach(self,text,replaces=None, *, asserted_types=None):
        if replaces is not None and replaces not in self.active: raise ValueError('replacement must reference an active fact')
        tree=self.reader.read(text).tree
        if tree is None: raise ValueError('reader returned no tree')
        options = {}
        if self.rank_senses:
            from .sense_alternatives import passage_alternatives
            from .tree import walk
            tree = copy.deepcopy(tree)
            options = self.sense_ranker.rank_tree(tree) if self.sense_ranker is not None else passage_alternatives(tree)
            for node, _, _ in walk(tree.root):
                selected = options.get(node.token_index, {}).get('selected')
                if selected and node.sense is None and self.usvs.sense_dense(selected) is not None:
                    node.sense = selected
        fact=interpret_tree(self.bridge,tree,self.usvs,self.spec['kind_names'],self.spec['relation_names'])
        assertions = dict(asserted_types or {})
        for entity, kind in assertions.items():
            if entity not in (fact['source'], fact['target']) or kind not in self.grounding['kind_senses']:
                raise ValueError('type assertion must name a recognized participant and kind')
        nid=self.memory.store(tree,layer=LAYER_LONG,provenance={'text':text,'replaces':replaces})
        if replaces is not None: del self.active[replaces]
        if self.rank_senses:
            self.sense_options[nid] = options
        self.story_types[nid] = assertions
        self.active[nid]=fact; self.events.append({'teach':nid,'replaces':replaces}); return nid
    def solve(self,facts,query, *, type_claims=(), source_weights=None):
        kinds={}; nodes={}
        for f in facts:
            for role in ('source','target'):
                key=f[role]; kinds[key]=f[role+'_kind']
                nodes[key]=f.get(role+'_node',Node(REL_ROOT,key,0,key,'NOUN'))
        if source_weights is not None:
            kinds, audit = resolve_types(facts, type_claims, source_weights)
            if None in kinds.values():
                return dict(answer=None, decoded=None, copied=None, reason='unresolved_type', evidence=audit)
        names=list(kinds)
        if not names or query['start'] not in kinds: return {'answer':None,'decoded':None,'copied':None,'reason':'no_referent'}
        idx={x:i for i,x in enumerate(names)}
        vectors=torch.stack([self.vector(self.grounding['kind_senses'][kinds[x]]) for x in names])
        edges=torch.tensor([[idx[f['source']],idx[f['target']]] for f in facts],dtype=torch.long).reshape(-1,2).T
        ev=torch.stack([self.vector(self.grounding['relation_senses'][f['relation']]) for f in facts])
        q=SemanticQuery(idx[query['start']],self.vector(self.grounding['kind_senses'][query['target_kind']]),self.vector(self.grounding['relation_senses'][query['relation']]))
        choice,trace=self.model.predict(vectors,edges,ev,q)
        details = {'evidence':audit, 'resolved_types':kinds} if source_weights is not None else {}
        if choice==len(names): return {'answer':None,'decoded':None,'copied':None,'trace':trace, **details}
        answer=names[choice]; node=copy.deepcopy(nodes[answer]); node.children=[]; node.rel=REL_ROOT; node.token_index=0
        tree=Tree('',node,source='semantic_goal')
        return {'answer':answer,'decoded':self.decoder.decode_tree(tree).text,'copied':self.decoder.decode_tree(tree,preserve_tokens=True).text,'trace':trace, **details}
    def ask(self,text, *, type_claims=(), source_weights=None):
        tree=self.reader.read_question(text).tree
        if tree is None: return {'answer':None,'reason':'no_query_tree'}
        query=interpret_tree(self.bridge,tree,self.usvs,self.spec['kind_names'],self.spec['relation_names'],question=True)
        claims = list(type_claims)
        for nid in self.active:
            for entity, kind in self.story_types[nid].items():
                claims.append(TypeClaim(entity, kind, 'story', str(nid)))
        if self.typed_bank is not None:
            entities = {fact[role] for fact in self.active.values() for role in ('source','target')}
            if self.rank_senses:
                for nid, fact in self.active.items():
                    for role in ('source','target'):
                        node = fact[role+'_node']
                        sense = self.sense_options[nid].get(node.token_index, {}).get('selected')
                        claim = self.typed_bank.sense_claim(fact[role], sense)
                        if claim:
                            claims.append(claim)
            else:
                claims.extend(self.typed_bank.claims(entities))
        if claims and source_weights is None:
            source_weights = dict(reader=.5, bank=.75, story=1.)
        result=self.solve(list(self.active.values()),query,type_claims=claims,source_weights=source_weights); result['query']=query; result['active_records']=list(self.active); return result
