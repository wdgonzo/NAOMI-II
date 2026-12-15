"""Learned scorer for WordNet candidates using the passage tree alone."""
import hashlib
import re
import math
from functools import lru_cache
from pathlib import Path

import torch
from nltk.corpus import wordnet as wn
from torch import nn

from .tree import walk

BUCKETS = 32768


@lru_cache(maxsize=100000)
def feature_id(text):
    digest = hashlib.blake2s(text.encode(), digest_size=4).digest()
    return 1 + int.from_bytes(digest, 'little') % (BUCKETS - 1)


@lru_cache(maxsize=65536)
def candidate_features(sense):
    syn = wn.synset(sense)
    words = re.findall('[a-z]+', syn.definition().lower())
    labels = ['word='+w for w in words] + ['class='+syn.lexname(), 'pos='+syn.pos()]
    labels.extend('parent='+p.name() for p in syn.hypernyms())
    labels.append('sense='+sense)
    return [feature_id(x) for x in labels]


def context_features(nodes, target, parents):
    node = nodes[target]
    labels = ['pos='+node.pos, 'role='+node.rel]
    for offset in (-2,-1,1,2):
        i = target+offset
        if 0 <= i < len(nodes):
            other = nodes[i]
            labels += [f'{offset}={other.token.lower()}', f'{offset}pos={other.pos}']
    for other in nodes:
        if other is node:
            continue
        labels.append('word='+other.lemma)
        if other is parents.get(id(node)):
            labels += ['parent='+other.lemma, 'parentpos='+other.pos]
        if node is parents.get(id(other)):
            labels += ['child='+other.lemma, 'edge='+other.rel]
    return [feature_id(x) for x in labels]


def tree_inputs(tree):
    entries = [(n,p) for n,_,p in walk(tree.root) if n.token_index is not None]
    nodes = sorted((n for n,_ in entries), key=lambda n:n.token_index)
    return nodes, {id(n):p for n,p in entries}


@lru_cache(maxsize=65536)
def wordnet_candidates(lemma):
    return tuple(s.name() for s in wn.synsets(lemma))


def candidates(node):
    return list(dict.fromkeys(s for s in (*node.senses,*wordnet_candidates(node.lemma))
                              if not s.startswith('fn.')))


def pad(rows, device):
    return nn.utils.rnn.pad_sequence([torch.as_tensor(r,dtype=torch.long) for r in rows],
                                     batch_first=True).to(device)


class ContextSenseRanker(nn.Module):
    def __init__(self, width=48, counts=None, attention=False):
        super().__init__()
        self.width = width
        self.attention = attention
        if attention:
            self.query = nn.Linear(width,width,bias=False)
            self.key = nn.Linear(width,width,bias=False)
            self.value = nn.Linear(width,width,bias=False)
            self.score = nn.Sequential(nn.Linear(3*width,width), nn.GELU(),nn.Linear(width,1))
            nn.init.zeros_(self.score[-1].weight)
            nn.init.zeros_(self.score[-1].bias)
        self.counts = counts or {}
        self.axes = None
        self.context = nn.Embedding(BUCKETS,width,padding_idx=0)
        self.meaning = nn.Embedding(BUCKETS,width,padding_idx=0)
        self.class_bias = nn.Embedding(BUCKETS,1,padding_idx=0)
        nn.init.zeros_(self.class_bias.weight)
        nn.init.normal_(self.context.weight, std=.12)
        nn.init.normal_(self.meaning.weight, std=.12)
        self.prior_strength = nn.Parameter(torch.tensor(1.0))

    def candidate_features(self,sense):
        return candidate_features(sense)

    def lexical_prior(self, lemma, senses, omit=None):
        counts = self.counts.get(lemma, {})
        return [math.log(max(0,counts.get(s,0)-int(omit==s)) + 4/(i+1)) for i,s in enumerate(senses)]

    def forward(self, contexts, meanings, owners, log_prior):
        def pool(table, ids):
            return table(ids).sum(1) / ids.ne(0).sum(1,keepdim=True).clamp_min(1).sqrt()
        a = pool(self.context, contexts)
        b = pool(self.meaning, meanings)
        evidence = (a[owners]*b).sum(-1)/self.width**0.5
        if self.attention:
            # Each sense has its own distribution over lexical and grammatical clues.
            tokens = self.context(contexts)
            keys = self.key(tokens)[owners]
            affinity=(keys*self.query(b).unsqueeze(1)).sum(-1)/self.width**0.5
            affinity=affinity.masked_fill(contexts[owners].eq(0),-1e4)
            aligned=(affinity.softmax(1).unsqueeze(-1)*self.value(tokens)[owners]).sum(1)
            evidence=evidence+self.score(torch.cat([aligned,b,aligned*b],dim=1)).flatten()
        return evidence + pool(self.class_bias,meanings).flatten() + self.prior_strength*log_prior

    @classmethod
    def load(cls,path):
        record=torch.load(Path(path),map_location='cpu',weights_only=True)
        if record.get('sparse'):
            from .sparse_senses import SparseContextRanker
            model=SparseContextRanker(record.get('counts'),record['bits'])
        else:
            model=cls(record['width'],record.get('counts'),record.get('attention',False))
        model.load_state_dict(record['state'])
        model.margin=record['margin']
        model.with_axes=record.get('with_axes',False)
        return model.eval()

    def _load_axes(self):
        if getattr(self,'with_axes',False) and self.axes is None:
            from .passage_axes import PassageAxes
            from .reader import _sense_space
            self.axes=PassageAxes(_sense_space())

    @torch.no_grad()
    def rank_tree(self,tree):
        self._load_axes()
        nodes, parents = tree_inputs(tree)
        results = {}
        for i,node in enumerate(nodes):
            if not node.senses or all(s.startswith('fn.') for s in node.senses):
                continue
            senses = candidates(node)
            if not senses:
                continue
            device=next(self.parameters()).device
            context=context_features(nodes,i,parents)
            if self.axes is not None:
                context.extend(self.axes.features(nodes,i,parents))
            scores=self(pad([context],device),
                        pad([self.candidate_features(s) for s in senses],device),
                        torch.zeros(len(senses),dtype=torch.long,device=device),
                        torch.tensor(self.lexical_prior(node.lemma,senses),device=device)).tolist()
            ranked=sorted([dict(sense=s,score=v,encoder_candidate=s in node.senses)
                           for s,v in zip(senses,scores)],key=lambda r:-r['score'])
            gap=ranked[0]['score']-ranked[1]['score'] if len(ranked)>1 else float('inf')
            results[node.token_index]=dict(lemma=node.lemma,ranked=ranked,
                selected=ranked[0]['sense'] if gap>=self.margin else None)
        return results
