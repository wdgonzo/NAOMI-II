"""Train a passage-only WSD ranker and evaluate it on document-disjoint SemCor splits."""
import argparse
from collections import Counter, defaultdict
import json
import hashlib
import random
import sys
from pathlib import Path


import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from naomi.context_senses import ContextSenseRanker,candidate_features,pad,wordnet_candidates
from naomi.wsd_evaluation import bucket,trainable,wordnet_count


def batch_scores(model,rows,device):
    contexts=pad([r['ctx'] for r in rows],device)
    lengths=[len(r['senses']) for r in rows]
    meanings=pad([model.candidate_features(s) for r in rows for s in r['senses']],device)
    owners=torch.repeat_interleave(torch.arange(len(rows),device=device),torch.tensor(lengths,device=device))
    prior=torch.tensor([v for r in rows for v in model.lexical_prior(r['lemma'],r['senses'],r['gold'] if model.training else None)],device=device)
    if model.training and model.attention:
        keep=torch.rand(len(rows),device=device).ge(.25)
        prior=prior*keep[owners]
    flat=model(contexts,meanings,owners,prior)
    return torch.nn.utils.rnn.pad_sequence(flat.split(lengths),batch_first=True,padding_value=-1e9)


@torch.no_grad()
def predictions(model,rows,device,batch_size):
    model.eval()
    result=[]
    for offset in range(0,len(rows),batch_size):
        batch=rows[offset:offset+batch_size]
        scores,indices=batch_scores(model,batch,device).topk(2)
        for r,(first,second),idx in zip(batch,scores.tolist(),indices.tolist()):
            wn_list=wordnet_candidates(r['lemma'])
            prior=model.lexical_prior(r['lemma'],r['senses'])
            prior_first=r['senses'][max(range(len(prior)),key=prior.__getitem__)]
            mfs=max(r['senses'],key=lambda s:wordnet_count(r['lemma'],s))
            result.append(dict(wordnet_mfs=mfs,prior_first=prior_first,lemma=r['lemma'], doc=r['doc'], gold=r['gold'],
                selected=r['senses'][idx[0]],gap=first-second,available=r['gold'] in r['senses'],
                encoder_first=r['base'], wordnet_first=wn_list[0] if wn_list else None))
    return result


def metrics(rows,margin):
    selected=[r for r in rows if r['gap']>=margin]
    return dict(n=len(rows),available=sum(r['available'] for r in rows),
        encoder_first=sum(r['encoder_first']==r['gold'] for r in rows),
        wordnet_first=sum(r['wordnet_first']==r['gold'] for r in rows),
        wordnet_mfs=sum(r['wordnet_mfs']==r['gold'] for r in rows),
        prior_first=sum(r['prior_first']==r['gold'] for r in rows),
        correct=sum(r['selected']==r['gold'] for r in rows),
        accepted=len(selected),accepted_correct=sum(r['selected']==r['gold'] for r in selected))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--aux',type=Path,help='Optional training-only WordNet example shards')
    p.add_argument('--patience',type=int,default=4)
    p.add_argument('--data',type=Path,default=ROOT/'runs/wsd/semcor')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--seed',type=int,default=61)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--sparse',action='store_true')
    p.add_argument('--bits',type=int,default=20)
    p.add_argument('--attention',action='store_true')
    p.add_argument('--no-counts',action='store_true')
    p.add_argument('--width',type=int,default=48)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--resume', action='store_true', help='Resume the last completed epoch')
    p.add_argument('--holdout',action='store_true',help='Score held-out documents after selecting on development data')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng=random.Random(args.seed)
    splits={'train':[],'aux':[],'dev':[],'holdout':[]}
    docs={key:[] for key in splits}
    feature_modes=set()
    hashes={}
    files=sorted(args.data.glob('*.json'))
    if args.aux:
        files+=sorted(args.aux.glob('*.json'))
    for f in files:
        raw=f.read_bytes()
        data=json.loads(raw)
        split=data['split']
        if split=='holdout' and not args.holdout:
            continue
        hashes[data['doc']]=hashlib.sha256(raw).hexdigest()
        feature_modes.add(data.get('with_axes',False))
        docs[split].append(data['doc'])
        for row in data['rows']:
            if split in ('train','aux') and not trainable(row):
                continue
            row['doc']=data['doc']
            splits[split].append(row)
    if len(feature_modes)!=1:
        raise ValueError('inconsistent or empty feature schema')
    with_axes=feature_modes.pop()
    train,dev=splits['train'],splits['dev']
    if not train or not dev:
        raise ValueError('need both training and development documents')
    manifest=dict(docs=docs, seed=args.seed, width=args.width,batch=args.batch,lr=args.lr,
        no_counts=args.no_counts,attention=args.attention,sparse=args.sparse,bits=args.bits,patience=args.patience,with_axes=with_axes,
        data_sha256=hashes,sizes={k:len(v) for k,v in splits.items()})
    manifest_path=args.out/'manifest.json'
    if args.resume:
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('resume configuration or input documents changed')
    elif (args.out/'last.pt').exists():
        raise ValueError('output contains a resumable run; choose --resume or another directory')
    manifest_path.write_text(json.dumps(manifest,indent=2))
    device=torch.device(args.device)
    counts=defaultdict(Counter)
    if not args.no_counts:
        for r in train:
            counts[r['lemma']][r['gold']]+=1
    counts={lemma:dict(c) for lemma,c in counts.items()}
    if args.sparse:
        if args.attention:
            raise ValueError('select one scorer per run')
        from naomi.sparse_senses import SparseContextRanker
        model=SparseContextRanker(counts,args.bits).to(device)
        opt=torch.optim.Adagrad(model.parameters(),lr=args.lr)
    else:
        model=ContextSenseRanker(args.width,counts,args.attention).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    history=[]
    best=-1
    best_record=None
    last_path=args.out/'last.pt'
    if args.resume:
        saved=torch.load(last_path,map_location=device,weights_only=True)
        model.load_state_dict(saved['state'])
        opt.load_state_dict(saved['optimizer'])
        history=saved['history']
        best_epoch=saved['best_epoch']
        best=history[best_epoch-1]['correct']
        best_record=saved['best_record']
        torch.set_rng_state(saved['rng'].cpu())
        if device.type=='cuda' and 'cuda_rng' in saved:
            torch.cuda.set_rng_state(saved['cuda_rng'].cpu(),device)
    canonical=tuple(train+splits['aux'])
    for epoch in range(len(history),args.epochs):
        if history and len(history)-best_epoch>=args.patience:
            break
        model.train()
        train=list(canonical)
        random.Random(args.seed+epoch).shuffle(train)
        for offset in range(0,len(train),args.batch):
            batch=train[offset:offset+args.batch]
            logits=batch_scores(model,batch,device)
            target=torch.tensor([r['senses'].index(r['gold']) for r in batch],device=device)
            opt.zero_grad()
            F.cross_entropy(logits,target).backward()
            if not args.sparse:
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        pred=predictions(model,dev,device,args.batch)
        result=metrics(pred,0)
        print(epoch+1,result,flush=True)
        history.append(result)
        if result['correct']>best:
            best=result['correct']
            best_epoch=epoch+1
            thresholds=(0,.25,.5,1,1.5,2,3,4,6,8)
            margin=next((x for x in thresholds if
                (m:=metrics(pred,x))['accepted']>=20 and m['accepted_correct']>=.8*m['accepted']),1e9)
            best_record=dict(width=args.width,state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                             margin=margin,counts=counts,with_axes=with_axes,attention=args.attention,sparse=args.sparse,bits=args.bits)
        last=dict(state=model.state_dict(),optimizer=opt.state_dict(),history=history,
                  best_epoch=best_epoch,best_record=best_record,rng=torch.get_rng_state())
        if device.type=='cuda':
            last['cuda_rng']=torch.cuda.get_rng_state(device)
        tmp=args.out/'last.tmp'
        torch.save(last,tmp)
        tmp.replace(last_path)
        torch.save(best_record,args.out/'model.tmp')
        (args.out/'model.tmp').replace(args.out/'model.pt')
        if epoch+1-best_epoch>=args.patience:
            break
    if best_record is None:
        raise ValueError('at least one completed training epoch is required')
    torch.save(best_record,args.out/'model.tmp')
    (args.out/'model.tmp').replace(args.out/'model.pt')
    model=ContextSenseRanker.load(args.out/'model.pt').to(device)
    report=dict(history=history,margin=model.margin,best_epoch=best_epoch)
    for split in (['dev','holdout'] if args.holdout else ['dev']):
        pred=predictions(model,splits[split],device,args.batch)
        reserved=[r for r in pred if bucket('reserved:'+r['lemma'])<2]
        report[split]=dict(all=metrics(pred,model.margin),reserved_lemmas=metrics(reserved,model.margin))
        (args.out/(split+'_predictions.json')).write_text(json.dumps(pred))
    (args.out/'results.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2))


if __name__=='__main__':
    main()
