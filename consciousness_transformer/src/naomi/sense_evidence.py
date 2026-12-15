"""Log likelihood ratios for passage features observed with related training senses."""
from collections import Counter, defaultdict
from functools import lru_cache
from math import log, sqrt
import re

import numpy as np
from nltk.corpus import wordnet as wn


@lru_cache(maxsize=65536)
def sense_groups(s):
    syn=wn.synset(s)
    return ('pos:'+syn.pos().replace('s','a'), 'class:'+syn.lexname(),
            tuple('parent:'+p.name() for p in syn.hypernyms()),'sense:'+s)


@lru_cache(maxsize=65536)
def broader_groups(sense):
    direct=wn.synset(sense).hypernyms()
    return tuple(sorted({'broader:'+g.name() for p in direct for g in p.hypernyms()}))


@lru_cache(maxsize=65536)
def dictionary_features(sense):
    from .context_senses import feature_id
    syn=wn.synset(sense)
    def words(text):
        return frozenset(feature_id('word='+(wn.morphy(w) or w)) for w in
                         re.findall('[a-z]+',text.lower()))
    direct=words(' '.join((syn.definition(),*syn.examples())))
    related=syn.hypernyms()+syn.similar_tos()+syn.entailments()
    children=syn.hyponyms()
    if len(children)<=12:
        related.extend(children)
    expanded=words(' '.join(s.definition()+' '+' '.join(s.lemma_names()) for s in related))
    return direct,expanded-direct


class SenseEvidence:
    def __init__(self,hierarchy=False,gloss=False):
        self.gloss=gloss
        self.auxiliary=None
        self.unknown_weights=None
        self.hierarchy=hierarchy
        self.conditional=defaultdict(Counter)
        self.with_axes=False
        self.axes=None
        self.frequency=defaultdict(Counter)
        self.features=Counter()
        self.by_group=defaultdict(Counter)
        self.group_n=Counter()
        self.n=0

    def observe(self,row):
        fs=set(row['ctx'])
        pos,cat,parents,sense=sense_groups(row['gold'])
        self.n+=1
        self.features.update(fs)
        self.frequency[row['lemma']][row['gold']]+=1
        extra=()
        if self.hierarchy:
            top_pos=sense_groups(row['senses'][0])[0]
            self.conditional[(row['lemma'],top_pos)][row['gold']]+=1
            extra=broader_groups(row['gold'])
        for group in (pos,cat,*parents,sense,*extra):
            self.by_group[group].update(fs)
            self.group_n[group]+=1

    def freeze(self):
        # Sparse corrections to the smoothed likelihood of not observing a feature.
        self.base={}
        self.delta={}
        for group,counts in self.by_group.items():
            strength=80 if group.startswith(('sense:','parent:')) else 25
            self.base[group]=log(strength/(strength+self.group_n[group]))
            self.delta[group]={f:min(5.,log(1+n/(strength*(self.features[f]+1)/(self.n+2))))
                               for f,n in counts.items()}
        self.by_group.clear()

    def design(self,lemma,senses,ctx):
        fs={f for f in ctx if f in self.features}
        scale=sqrt(max(1,len(fs)))
        def likelihood(group):
            changes=self.delta.get(group)
            if changes is None:
                return 0.
            return (len(fs)*self.base[group]+sum(changes.get(f,0.) for f in fs))/scale
        frequency=self.frequency.get(lemma,{})
        rows=[]
        top_pos=sense_groups(senses[0])[0]
        pos_seen=Counter()
        conditional=self.conditional.get((lemma,top_pos),{})
        for i,s in enumerate(senses):
            pos,cat,parents,sense=sense_groups(s)
            rows.append([-log(1+i),log(1+frequency.get(s,0)),likelihood(pos),likelihood(cat),
                         max((likelihood(p) for p in parents),default=0.),likelihood(sense)])
            if self.hierarchy:
                rows[-1].extend([int(pos==top_pos), -log(1+pos_seen[pos]),log(1+conditional.get(s,0)),
                    max((likelihood(g) for g in broader_groups(s)),default=0.)])
                pos_seen[pos]+=1
            if self.gloss:
                for signature in dictionary_features(s):
                    matches=signature.intersection(fs)
                    # Downweight ubiquitous clues and very long definitions.
                    rows[-1].append(sum(log((self.n+1)/(self.features[f]+1)) for f in matches)
                                    / max(1,len(signature))**.35)
        matrix=np.asarray(rows,dtype=np.float32)
        if self.auxiliary is not None:
            auxiliary=self.auxiliary.design(lemma,senses,ctx)
            matrix=np.column_stack((matrix,auxiliary[:,[2,3,4,5,9]]))
        return matrix

    def state(self):
        return dict(n=self.n,features=dict(self.features),frequency={k:dict(v) for k,v in self.frequency.items()},
            base=self.base, hierarchy=self.hierarchy,gloss=self.gloss, conditional={k:dict(v) for k,v in self.conditional.items()},
            with_axes=self.with_axes, delta=self.delta)

    @classmethod
    def from_state(cls,state):
        self=cls(state.get('hierarchy',False),state.get('gloss',False))
        for attr in ('n','frequency','features','base','delta','with_axes','conditional'):
            if attr in state:
                setattr(self,attr,state[attr])
        return self

    def save(self,path,weights,margin):
        import torch
        state=self.state()
        state.update(format='sense-evidence-v1',weights=list(map(float,weights)),margin=float(margin),
            unknown_weights=self.unknown_weights,
            auxiliary=self.auxiliary.state() if self.auxiliary is not None else None)
        tmp=path.with_suffix('.tmp')
        torch.save(state,tmp)
        tmp.replace(path)

    @classmethod
    def load(cls,path):
        import torch
        state=torch.load(path,map_location='cpu',weights_only=True)
        self=cls.from_state(state)
        self.weights=state['weights']
        self.margin=state['margin']
        self.unknown_weights=state.get('unknown_weights')
        if state.get('auxiliary'):
            self.auxiliary=cls.from_state(state['auxiliary'])
        return self

    def weights_for(self,lemma,default):
        if self.unknown_weights is not None and lemma not in self.frequency:
            return self.unknown_weights
        return default

    def rank_tree(self,tree):
        from .context_senses import candidates,context_features,tree_inputs
        if self.with_axes and self.axes is None:
            from .reader import _sense_space
            from .passage_axes import PassageAxes
            self.axes=PassageAxes(_sense_space())
        nodes,parents=tree_inputs(tree)
        results={}
        for i,node in enumerate(nodes):
            if not node.senses or all(s.startswith('fn.') for s in node.senses):
                continue
            senses=candidates(node)
            context=context_features(nodes,i,parents)
            if self.axes:
                context.extend(self.axes.features(nodes,i,parents))
            scores=self.design(node.lemma,senses,context) @ self.weights_for(node.lemma,self.weights)
            ranked=sorted([dict(sense=s,score=float(v),encoder_candidate=s in node.senses)
                           for s,v in zip(senses,scores)],key=lambda r:-r['score'])
            gap=ranked[0]['score']-ranked[1]['score'] if len(ranked)>1 else float('inf')
            results[node.token_index]=dict(lemma=node.lemma,ranked=ranked,
                selected=ranked[0]['sense'] if gap>=self.margin else None)
        return results
