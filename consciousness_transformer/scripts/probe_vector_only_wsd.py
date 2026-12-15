"""Vector-only WSD pilot. IDs index frozen vectors at the input boundary only."""
import argparse
import hashlib
import json
import random
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F
from prepare_semcor_senses import ROOT, Reader, extract, fold
from naomi.context_senses import candidates
from naomi.reader import _sense_space
from naomi.wsd_evaluation import bucket, trainable


def neighbors(nodes,i,parents):
    target=nodes[i]
    groups=[[],[]]
    for n in nodes:
        if not n.senses:
            continue
        if n is parents.get(id(target)):
            groups[0].append(tuple(n.senses if n.senses[0].startswith('fn.') else candidates(n)))
        elif target is parents.get(id(n)):
            groups[1].append(tuple(n.senses if n.senses[0].startswith('fn.') else candidates(n)))
    return groups


class Scorer(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.candidate=nn.Sequential(nn.Linear(d,48),nn.Tanh())
        self.prior=nn.Linear(48,1)
        self.context=nn.Linear(2*d,48,bias=False)

    def forward(self,v,c,indices):
        h=self.candidate(v)[indices]
        return self.prior(h).squeeze(-1)+(h*self.context(c).unsqueeze(1)).sum(-1)


class PairScorer(nn.Module):
    """One max-sum message per neighboring node and target sense."""
    def __init__(self,d):
        super().__init__()
        self.project=nn.Linear(d,48)
        self.relations=nn.Parameter(torch.empty(2,48,48))
        for matrix in self.relations:
            nn.init.orthogonal_(matrix)
        self.prior=nn.Linear(48,1)

    def forward(self,values,indices,context):
        target=self.project(values).tanh()[indices]
        scores=self.prior(target).squeeze(-1)
        if context is None:
            return scores
        neighbors,inverse,owners,roles,edges=context
        other=self.project(neighbors).tanh()[inverse]
        queries=torch.bmm(target[owners],self.relations[roles])
        pairs=(queries[edges]*other[:,None,:]).sum(-1)
        messages=pairs.new_full((len(owners),target.shape[1]),-torch.inf)
        messages=messages.scatter_reduce(0,edges[:,None].expand_as(pairs),pairs,reduce='amax')
        return scores.index_add(0,owners,messages)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--docs',type=int,default=60)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--output',type=Path,default=ROOT/'runs/wsd/vector_only.json')
    p.add_argument('--pairwise',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(2)
    rng=random.Random(61)
    space=_sense_space()
    vectors=[sparse.csr_matrix((1,len(space.axes)),dtype=np.float32)]
    fingerprints=[None]
    @lru_cache(None)
    def index(s):
        v=space.sense_dense(s)
        if v is None or not np.linalg.norm(v):
            return 0
        row=sparse.csr_matrix(np.asarray(v/np.linalg.norm(v),dtype=np.float32))
        vectors.append(row)
        fingerprints.append((row.indices.tobytes(),row.data.tobytes()))
        return len(vectors)-1
    @lru_cache(None)
    def pooled(senses):
        ids=[index(s) for s in sorted(set(senses))]
        valid=[vectors[j] for j in ids if j]
        return sum(valid,vectors[0])/len(valid) if valid else vectors[0]
    reader=Reader(use_parser=False,cache_path=None)
    splits=defaultdict(list)
    eligible=defaultdict(int)
    collisions=defaultdict(int)
    with zipfile.ZipFile(ROOT/'runs/nltk_data/corpora/semcor.zip') as z:
        files=sorted((n for n in z.namelist() if n.endswith('.xml') and fold(Path(n).stem)!='holdout'),
                     key=lambda n:hashlib.sha256(n.encode()).digest())
        for name in files[:args.docs]:
            split=fold(Path(name).stem)
            rows,_=extract(z.read(name),reader,context_builder=neighbors)
            for r in rows:
                if split=='train' and not trainable(r):
                    continue
                gold=r['gold']
                eligible[split]+=1
                senses=list(r['senses'])
                rng.shuffle(senses)
                ids=[index(s) for s in senses]
                if gold not in senses or not index(gold):
                    continue
                gold_index=senses.index(gold)
                collisions[split]+=any(j!=gold_index and fingerprints[k]==fingerprints[ids[gold_index]]
                                      for j,k in enumerate(ids))
                if args.pairwise:
                    c=[(role,[j for sense in node if (j:=index(sense))]) for role,group in enumerate(r['ctx']) for node in group]
                else:
                    c=sparse.hstack([sum((pooled(x) for x in group),vectors[0])/len(group) if group else vectors[0]
                                      for group in r['ctx']])
                splits[split].append((ids,gold_index,c,r['lemma'],gold==r['base']))
    table=sparse.vstack(vectors,format="csr")
    def tensor(m):
        m=m.astype(np.float32,copy=False).tocoo()
        return torch.sparse_coo_tensor(np.stack([m.row,m.col]),m.data,m.shape).coalesce()
    train,dev=splits['train'],splits['dev']
    def pack(contexts):
        if not args.pairwise:
            return tensor(sparse.vstack(contexts))
        owners,roles,edges,ids=[],[],[],[]
        for owner,context in enumerate(contexts):
            for role,senses in context:
                if senses:
                    edges.extend([len(owners)]*len(senses))
                    owners.append(owner)
                    roles.append(role)
                    ids.extend(senses)
        if not ids:
            return None
        unique,inverse=torch.tensor(ids).unique(return_inverse=True)
        return tensor(table[unique.numpy()]),inverse,torch.tensor(owners),torch.tensor(roles),torch.tensor(edges)

    def batch(rows):
        ids=nn.utils.rnn.pad_sequence([torch.tensor(r[0]) for r in rows],batch_first=True)
        unique,indices=ids.unique(return_inverse=True)
        return tensor(table[unique.numpy()]),indices,ids.ne(0),pack([r[2] for r in rows]),torch.tensor([r[1] for r in rows])
    report=dict(eligible=eligible,scorable={k:len(v) for k,v in splits.items()},gold_collisions=collisions,
                distinct_senses=len(vectors)-1,unique_vectors=len(set(fingerprints[1:])))
    # Shuffle contexts within the same target lemma so word identity cannot explain a difference.
    groups=defaultdict(list)
    for i,row in enumerate(dev):
        groups[row[3]].append(i)
    perm=list(range(len(dev)))
    for indices in groups.values():
        rng.shuffle(indices)
        for a,b in zip(indices,indices[1:]+indices[:1]):
            perm[a]=b
    for contextual in (False,True):
        torch.manual_seed(61)
        model=PairScorer(table.shape[1]) if args.pairwise else Scorer(table.shape[1])
        def score(v,indices,c):
            if args.pairwise:
                return model(v,indices,c if contextual else None)
            return model(v,c if contextual else c*0,indices)
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        order=list(range(len(train)))
        sampling=random.Random(61)
        for _ in range(args.epochs):
            sampling.shuffle(order)
            for i in range(0,len(order),48):
                v,indices,mask,c,y=batch([train[j] for j in order[i:i+48]])
                logits=score(v,indices,c).masked_fill(~mask,-1e9)
                opt.zero_grad()
                F.cross_entropy(logits,y).backward()
                opt.step()
        with torch.no_grad():
            for shuffled in ([False,True] if contextual else [False]):
                hits=[]
                picks=[]
                for i in range(0,len(dev),48):
                    v,indices,mask,c,y=batch(dev[i:i+48])
                    if shuffled:
                        c=pack([dev[j][2] for j in perm[i:i+48]])
                    scores=score(v,indices,c).masked_fill(~mask,-1e9)
                    picks.extend(scores.argmax(1).tolist())
                    hits.extend(scores.argmax(1).eq(y).tolist())
                if contextual and not shuffled:
                    intact=picks
                if shuffled:
                    report['shuffle_changed']=sum(x!=y for x,y in zip(intact,picks))
                    report['moved_contexts']=sum(i!=j for i,j in enumerate(perm))
                reserved=[i for i,r in enumerate(dev) if bucket('reserved:'+r[3])<2]
                report['shuffled' if shuffled else 'tree' if contextual else 'candidate_only']=dict(
                    correct=sum(hits),n=len(hits),reserved_correct=sum(hits[i] for i in reserved),reserved_n=len(reserved))
    report['encoder_first_correct']=sum(r[4] for r in dev)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()

