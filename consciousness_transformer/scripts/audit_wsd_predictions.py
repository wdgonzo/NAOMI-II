"""Evaluate conditional WSD with paired document bootstrap and same-lemma contrasts."""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from naomi.wsd_evaluation import bucket


def paired(rows,baseline):
    groups=defaultdict(list)
    for r in rows:
        groups[r['doc']].append(int(r['selected']==r['gold'])-int(r[baseline]==r['gold']))
    bins=np.asarray([(sum(v),len(v)) for v in groups.values()])
    rng=np.random.default_rng(61)
    totals=bins[rng.integers(len(bins),size=(2000,len(bins)))].sum(1)
    return dict(delta=sum(bins[:,0])/sum(bins[:,1]),
                ci95=np.quantile(totals[:,0]/totals[:,1],[.025,.975]).tolist())


def contrasts(rows,dataset):
    grouped=defaultdict(lambda:defaultdict(list))
    annotated={(doc,i):r for doc in sorted({r['doc'] for r in rows})
               for i,r in enumerate(json.loads((dataset/(doc+'.json')).read_text())['rows'])}
    offsets=Counter()
    for r in rows:
        row=annotated[(r['doc'],offsets[r['doc']])]
        offsets[r['doc']]+=1
        if row['gold']!=r['gold'] or row['lemma']!=r['lemma']:
            raise ValueError('prediction/shard alignment mismatch')
        if r['available'] and row['gold'] in row['senses']:
            key=(row['lemma'],tuple(row['senses']),row['gold'].split('.')[-2])
            grouped[key][r['gold']].append(r)
    pairs=[]
    rng=random.Random(61)
    for sense_groups in grouped.values():
        for group in sense_groups.values():
            rng.shuffle(group)
        while True:
            groups=sorted((v for v in sense_groups.values() if v),key=len,reverse=True)
            if len(groups)<2:
                break
            pairs.append([groups[0].pop(),groups[1].pop()])
    def summary(sample):
        return dict(pairs=len(sample),both_correct=sum(all(r['selected']==r['gold'] for r in pair)
                    for pair in sample),top_changed=sum(a['selected']!=b['selected'] for a,b in sample),
                    token_correct=sum(r['selected']==r['gold'] for pair in sample for r in pair),
                    encoder_token_correct=sum(r['encoder_first']==r['gold'] for pair in sample for r in pair))
    return dict(all=summary(pairs),reserved=summary([p for p in pairs if bucket('reserved:'+p[0]['lemma'])<2]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('predictions',type=Path)
    parser.add_argument('--data',type=Path,default=ROOT/'runs/wsd/semcor')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    rows=json.loads(args.predictions.read_text())
    for r in rows:
        if 'available' not in r:
            raise ValueError('missing per-token candidate coverage')
    baseline='prior_first' if 'prior_first' in rows[0] else 'lexical_only'
    report=dict(n=len(rows), paired={k:paired(rows,k) for k in ('encoder_first',baseline,'wordnet_mfs')},
                same_lemma_and_pos=contrasts(rows,args.data))
    data=json.dumps(report,indent=2)
    if args.out:
        args.out.write_text(data)
    print(data)


if __name__=='__main__':
    main()

