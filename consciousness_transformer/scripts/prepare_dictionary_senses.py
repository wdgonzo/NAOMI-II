"""Prepare WordNet usage-example supervision with exact SemCor sentence exclusions."""
import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import torch
from nltk.corpus import wordnet as wn
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from naomi.context_senses import candidates,context_features,tree_inputs
from naomi.reader import Reader, normalize
from naomi.wsd_evaluation import bucket


def normalized(text):
    return ' '.join(w for w in normalize(text).split() if any(c.isalnum() for c in w))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,default=ROOT/'runs/nltk_data/corpora/semcor.zip')
    p.add_argument('--out',type=Path,default=ROOT/'runs/wsd/dictionary')
    p.add_argument('--with-axes',action='store_true')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    forbidden=set()
    with zipfile.ZipFile(args.archive) as archive:
        for path in archive.namelist():
            if path.endswith('.xml'):
                for sent in ET.fromstring(archive.read(path)).iter('s'):
                    forbidden.add(normalized(' '.join((n.text or '').replace('_',' ') for n in sent)))
    chunks=[defaultdict(dict) for _ in range(64)]
    for syn in wn.all_synsets():
        lemmas={l.name().lower() for l in syn.lemmas() if l.name().isalpha() and bucket('reserved:'+l.name().lower())>=2}
        if not lemmas:
            continue
        for text in syn.examples():
            norm=normalized(text)
            if norm in forbidden or not norm or len(norm.split())>60:
                continue
            key=hashlib.sha256(norm.encode()).digest()[0]%len(chunks)
            chunks[key][text][syn.name()]=lemmas
    torch.set_num_threads(2)
    reader=Reader(use_parser=False,use_encoder=True,cache_path=None)
    axes=None
    if args.with_axes:
        from naomi.passage_axes import PassageAxes
        from naomi.reader import _sense_space
        axes=PassageAxes(_sense_space())
    for i,corpus in enumerate(chunks):
        path=args.out/f'wn-{i:02}.json'
        if path.exists():
            continue
        rows=[]
        stats=Counter()
        for text,mapping in corpus.items():
            tree=reader.read(text).tree
            if tree is None:
                continue
            nodes,parents=tree_inputs(tree)
            for j,node in enumerate(nodes):
                if not node.senses or all(s.startswith('fn.') for s in node.senses):
                    continue
                gold=[s for s,lemmas in mapping.items() if node.lemma in lemmas]
                if len(gold)!=1 or sum(n.lemma==node.lemma for n in nodes)!=1:
                    continue
                senses=candidates(node)
                if len(senses)<2 or gold[0] not in senses:
                    continue
                ctx=context_features(nodes,j,parents)
                if axes:
                    ctx.extend(axes.features(nodes,j,parents))
                rows.append(dict(lemma=node.lemma,gold_lemma=node.lemma,gold=gold[0],senses=senses,
                                 ctx=ctx,base=node.senses[0]))
            reader._cache.clear()
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(doc=path.stem,split='aux',with_axes=args.with_axes,
            source='WordNet '+wn.get_version(),rows=rows)))
        tmp.replace(path)
        print(i+1,len(corpus),len(rows),flush=True)


if __name__=='__main__':
    main()
