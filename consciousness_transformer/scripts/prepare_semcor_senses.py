"""Prepare one restartable SemCor shard per document using the actual NAOMI reader."""
import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import torch
from nltk.corpus import wordnet as wn
from nltk.corpus.reader.wordnet import WordNetError
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from naomi.context_senses import candidates, context_features, tree_inputs
from naomi.reader import Reader, normalize


from naomi.wsd_evaluation import fold


def extract(raw, reader, axes=None, context_builder=context_features):
    counts=Counter()
    rows=[]
    for sentence in ET.fromstring(raw).iter('s'):
        fields=list(sentence)
        tokens=[(f.text or '').replace('_',' ') for f in fields]
        text=' '.join(tokens)
        expected=normalize(text).split()
        if len(expected)>75 or not expected:
            counts['length_skip']+=1
            continue
        parts=[normalize(t).split() for t in tokens]
        if [t for part in parts for t in part]!=expected:
            counts['alignment_skip']+=1
            continue
        tree=reader.read(text).tree
        if tree is None:
            counts['no_tree']+=1
            continue
        nodes,parents=tree_inputs(tree)
        lookup={n.token_index:i for i,n in enumerate(nodes)}
        offset=0
        for field,part in zip(fields,parts):
            index=offset
            offset+=len(part)
            key=field.get('lexsn')
            lemma=field.get('lemma','')
            if not key or len(part)!=1 or not lemma or ';' in key or index not in lookup:
                continue
            i=lookup[index]
            node=nodes[i]
            if node.token.lower()!=part[0] or not node.senses or all(s.startswith('fn.') for s in node.senses):
                continue
            senses=candidates(node)
            if len(senses)<2:
                continue
            try:
                gold=wn.lemma_from_key(lemma+'%'+key).synset().name()
            except (ValueError,KeyError,WordNetError):
                counts['unknown_key']+=1
                continue
            context=context_builder(nodes,i,parents)
            if axes is not None:
                context.extend(axes.features(nodes,i,parents))
            rows.append(dict(lemma=node.lemma, gold_lemma=lemma, gold=gold, senses=senses,
                             ctx=context,base=node.senses[0]))
            counts['eligible']+=1
            counts['available']+=gold in senses
        reader._cache.clear()
    return rows,counts


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,default=ROOT/'runs/nltk_data/corpora/semcor.zip')
    p.add_argument('--out',type=Path,default=ROOT/'runs/wsd/semcor')
    p.add_argument('--docs',type=int)
    p.add_argument('--with-axes',action='store_true')
    args=p.parse_args()
    axes=None
    if args.with_axes:
        from naomi.passage_axes import PassageAxes
        from naomi.reader import _sense_space
        axes=PassageAxes(_sense_space())
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    reader=Reader(use_parser=False,use_encoder=True,cache_path=None)
    with zipfile.ZipFile(args.archive) as archive:
        documents=sorted((f for f in archive.namelist() if f.endswith('.xml')),
                         key=lambda f:hashlib.sha256(f.encode()).digest())
        for number,name in enumerate(documents[:args.docs],1):
            doc=Path(name).stem
            target=args.out/(doc+'.json')
            if target.exists():
                continue
            rows,counts=extract(archive.read(name),reader,axes)
            temp=target.with_suffix('.tmp')
            temp.write_text(json.dumps(dict(doc=doc,with_axes=args.with_axes,split=fold(doc),counts=counts,rows=rows)))
            temp.replace(target)
            print(number,doc,fold(doc),dict(counts),flush=True)


if __name__=='__main__':
    main()
