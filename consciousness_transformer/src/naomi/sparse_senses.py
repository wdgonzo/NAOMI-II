"""Sparse candidate-by-context interactions shared across WordNet hierarchy levels."""
import hashlib
import math
from collections import Counter
from functools import lru_cache

import torch
from nltk.corpus import wordnet as wn
from torch import nn

from .context_senses import ContextSenseRanker


@lru_cache(maxsize=131072)
def group_id(label):
    return 1+int.from_bytes(hashlib.blake2s(label.encode(),digest_size=4).digest(),'little')


@lru_cache(maxsize=65536)
def sense_keys(sense):
    syn=wn.synset(sense)
    parents=syn.hypernyms()
    labels=['sense='+sense,'pos='+syn.pos().replace('s','a'),'class='+syn.lexname()]
    labels.extend('parent='+p.name() for p in parents)
    labels.extend('family='+g.name() for p in parents for g in p.hypernyms())
    return [group_id(k) for k in dict.fromkeys(labels)]


class SparseContextRanker(ContextSenseRanker):
    def __init__(self,counts=None,bits=20):
        nn.Module.__init__(self)
        self.counts=counts or {}
        self.bits=bits
        self.width=1
        self.attention=False
        self.axes=None
        self.table=nn.EmbeddingBag(1+(1<<bits),1,mode='sum',sparse=True,padding_idx=0)
        nn.init.zeros_(self.table.weight)

    def lexical_prior(self,lemma,senses,omit=None):
        counts=self.counts.get(lemma,{})
        maximum=Counter()
        for s in senses:
            pos=s.split('.')[-2].replace('s','a')
            maximum[pos]=max(maximum[pos],counts.get(s,0)-int(omit==s))
        seen=Counter()
        top=senses[0].split('.')[-2].replace('s','a')
        scores=[]
        for s in senses:
            pos=s.split('.')[-2].replace('s','a')
            count=max(0,counts.get(s,0)-int(omit==s))
            scores.append(1.6*int(pos==top)-math.log1p(seen[pos])
                +.5*(math.log1p(count)-math.log1p(maximum[pos])))
            seen[pos]+=1
        return scores

    def candidate_features(self,sense):
        return sense_keys(sense)

    def forward(self,contexts,meanings,owners,log_prior):
        if self.training:
            contexts=contexts.masked_fill(torch.rand(contexts.shape,device=contexts.device)<.12,0)
        context=contexts[owners]
        token=context.unsqueeze(1)
        group=meanings.unsqueeze(-1)
        keys=((token*1000003) ^ (group*9176)) & ((1<<self.bits)-1)
        indices=(1+keys).masked_fill(token.eq(0)|group.eq(0),0)
        evidence=self.table(indices.flatten(1)).flatten()/context.ne(0).sum(1).clamp_min(1).sqrt()
        return log_prior+evidence
