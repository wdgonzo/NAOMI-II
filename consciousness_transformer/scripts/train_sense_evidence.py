"""Fit shared evidence weights on separate training documents before scoring development."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from naomi.sense_evidence import SenseEvidence
from naomi.wsd_evaluation import bucket,trainable,wordnet_count


def design(model,rows):
    arrays=[model.design(r['lemma'],r['senses'],r['ctx']) for r in rows]
    lengths=np.array([len(a) for a in arrays])
    starts=np.r_[0,np.cumsum(lengths)[:-1]]
    pool=np.concatenate(arrays)
    return pool,starts,lengths


def train_weights(model,rows):
    x,starts,lengths=design(model,rows)
    return fit_design(x,starts,lengths,rows)


def fit_design(x,starts,lengths,rows):
    gold=starts+[r['senses'].index(r['gold']) for r in rows]
    total=len(rows)
    def objective(w):
        z=x@w
        maximum=np.maximum.reduceat(z,starts)
        ex=np.exp(z-np.repeat(maximum,lengths))
        den=np.add.reduceat(ex,starts)
        loss=np.mean(maximum+np.log(den)-z[gold])+0.002*np.dot(w,w)
        prob=ex/np.repeat(den,lengths)
        prob[gold]-=1
        return loss,x.T@prob/total+.004*w
    result=minimize(objective,np.ones(x.shape[1]),jac=True,method='L-BFGS-B',
                    bounds=[(0,5)]*x.shape[1])
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def predict(model,rows,w):
    x,starts,lengths=design(model,rows)
    logits=x@w
    pred=[]
    lex_cols=[0,1,6,7,8] if model.hierarchy else [0,1]
    for r,i,k in zip(rows,starts,lengths):
        weights=model.weights_for(r['lemma'],w)
        scores=(x[i:i+k]@weights) if model.unknown_weights is not None else logits[i:i+k]
        order=np.argsort(-scores,kind='stable')
        senses=r['senses']
        pred.append(dict(doc=r['doc'],lemma=r['lemma'],gold=r['gold'],available=r['gold'] in senses,
            encoder_first=senses[0],wordnet_mfs=max(senses,key=lambda s:wordnet_count(r['lemma'],s)),
            selected=senses[order[0]],gap=float(scores[order[0]]-scores[order[1]]),
            lexical_only=senses[np.argmax(x[i:i+k][:,lex_cols]@np.asarray(weights)[lex_cols])]))
    return pred


def summarize(rows,margin):
    return dict(n=len(rows),coverage=sum(r['available'] for r in rows),
        **{k:sum(r[k]==r['gold'] for r in rows) for k in ('encoder_first','wordnet_mfs','lexical_only','selected')},
        accepted=sum(r['gap']>=margin for r in rows),
        accepted_correct=sum(r['gap']>=margin and r['selected']==r['gold'] for r in rows))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'runs/wsd/semcor')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--aux',type=Path)
    p.add_argument('--unseen-calibration',action='store_true')
    p.add_argument('--gloss',action='store_true')
    p.add_argument('--hierarchy',action='store_true')
    p.add_argument('--holdout',action='store_true')
    args=p.parse_args()
    sets={k:[] for k in ('fit','calibration','dev','holdout')}
    docs={k:[] for k in sets}
    modes=set()
    for path in sorted(args.data.glob('*.json')):
        data=json.loads(path.read_text())
        split=data['split']
        if split=='holdout' and not args.holdout:
            continue
        if split=='train':
            split='calibration' if bucket('weights:'+data['doc'])<2 else 'fit'
        modes.add(data.get('with_axes',False))
        docs[split].append(data['doc'])
        for r in data['rows']:
            if split in ('fit','calibration') and not trainable(r):
                continue
            sets[split].append(dict(doc=data['doc'],**r))
    args.out.mkdir(parents=True,exist_ok=True)
    if len(modes)!=1:
        raise ValueError('inconsistent feature modes')
    model=SenseEvidence(args.hierarchy,args.gloss)
    model.with_axes=modes.pop()
    for row in sets['fit']:
        model.observe(row)
    model.freeze()
    if args.aux:
        aux=SenseEvidence(hierarchy=True)
        aux_files=sorted(args.aux.glob('*.json'))
        if len(aux_files)!=64:
            raise ValueError('incomplete usage-example shards')
        for path in aux_files:
            shard=json.loads(path.read_text())
            if shard['split']!='aux' or shard['with_axes']!=model.with_axes:
                raise ValueError('incompatible dictionary features')
            for row in shard['rows']:
                if trainable(row):
                    aux.observe(row)
        aux.freeze()
        model.auxiliary=aux
    w=train_weights(model,sets['calibration'])
    if args.unseen_calibration:
        # Each calibration lemma gets scores from a table that never saw that target.
        designs=[]
        examples=[]
        group=lambda r:bucket('calibrate-unknown:'+r['lemma'])%3
        for fold in range(3):
            interim=SenseEvidence(args.hierarchy,args.gloss)
            for r in sets['fit']:
                if group(r)!=fold:
                    interim.observe(r)
            interim.freeze()
            if args.aux:
                subaux=SenseEvidence(hierarchy=True)
                for path in aux_files:
                    for row in json.loads(path.read_text())['rows']:
                        if trainable(row) and group(row)!=fold:
                            subaux.observe(row)
                subaux.freeze()
                interim.auxiliary=subaux
            for r in sets['calibration']:
                if group(r)==fold:
                    designs.append(interim.design(r['lemma'],r['senses'],r['ctx']))
                    examples.append(r)
            del interim
        lengths=np.array([len(x) for x in designs])
        starts=np.r_[0,np.cumsum(lengths)[:-1]]
        model.unknown_weights=fit_design(np.concatenate(designs),starts,lengths,examples).tolist()
    print('weights',w,flush=True)
    dev=predict(model,sets['dev'],w)
    margin=next((m for m in (0,.25,.5,1,1.5,2,3,4,6,8) if
                 (s:=summarize(dev,m))['accepted']>=20 and s['accepted_correct']>=.8*s['accepted']),1e9)
    model.save(args.out/'evidence.pt',w,margin)
    results=dict(weights=w.tolist(),unknown_weights=model.unknown_weights,margin=margin,docs=docs)
    for split in (['dev','holdout'] if args.holdout else ['dev']):
        rows=dev if split=='dev' else predict(model,sets[split],w)
        results[split]=dict(all=summarize(rows,margin),
            reserved_lemmas=summarize([r for r in rows if bucket('reserved:'+r['lemma'])<2],margin))
        (args.out/(split+'_predictions.json')).write_text(json.dumps(rows))
    (args.out/'results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results['dev'],indent=2))


if __name__=='__main__':
    main()
