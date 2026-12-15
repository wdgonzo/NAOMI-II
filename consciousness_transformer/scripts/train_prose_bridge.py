import argparse
import json,sys,random,time,pickle
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from naomi.reader import Reader
from naomi.prose_bridge import ProseBridge,tree_features
from nsm_ct.ground.usvs import load_usvs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--expanded', action='store_true')
    parser.add_argument('--updates', type=int)
    args = parser.parse_args()
    if args.expanded and args.updates is None:
        args.updates = 1200
    torch.set_num_threads(2); torch.manual_seed(61); spec=json.loads((ROOT/'data/thought_loop/prose_curriculum.json').read_text()); u=load_usvs(str(ROOT/'data/usvs')); reader=Reader(use_parser=False,use_encoder=True,cache_path=None)
    if args.expanded:
        additions=json.loads((ROOT/'data/thought_loop/prose_curriculum_expansion.json').read_text())
        spec['entities'].update(additions['entities'])
        spec['fact_templates'].extend(additions['fact_templates'])
    rows=[]; pairs=[(a,b) for a in spec['entities'] for b in spec['entities'] if a!=b]; random.Random(61).shuffle(pairs)
    for a,b in pairs[:160 if args.expanded else 40]:
        for template in spec['fact_templates']:
            rows.append({'text':template.format(source=a,target=b),'a':a,'b':b,'relation':'contained_in','question':False})
        rows.append({'text':spec['touch_templates'][0].format(source=a,target=b),'a':a,'b':b,'relation':'touches','question':False})
    for a in spec['entities']:
        for kind in spec['kind_names']:
            for template in spec['query_templates']:
                rows.append({'text':template.format(source=a,kind=kind),'a':a,'kind':kind,'relation':'contained_in','question':True})
    cache_name = 'prose_bridge_expanded' if args.expanded else 'prose_bridge'
    cache = ROOT/'runs/thought_loop'/cache_name
    cache.mkdir(parents=True,exist_ok=True); trees=pickle.loads((cache/'reader_trees.pkl').read_bytes()) if (cache/'reader_trees.pkl').exists() else {}; examples=[]; skipped=[]
    for row in rows:
        from types import SimpleNamespace
        rr=SimpleNamespace(tree=trees[row['text']]) if row['text'] in trees else reader.read(row['text']); trees[row['text']]=rr.tree
        if rr.tree is None: skipped.append(row['text']); continue
        nodes,v,parents=tree_features(rr.tree,u)
        matches=lambda word:next((i for i,n in enumerate(nodes) if n.lemma==word),None)
        a=matches(row['a']); b=None if row['question'] else matches(row['b'])
        if a is None or (not row['question'] and b is None): skipped.append(row['text']); continue
        examples.append((row,nodes,v,parents,a,b))
    with (cache/'reader_trees.pkl').open('wb') as f: pickle.dump(trees,f)
    print('prepared',len(examples),'skipped',len(skipped),flush=True)
    model=ProseBridge(len(u.axes),relations=sorted({r for _,_,_,parents,_,_ in examples for _,_,r in parents})); opt=torch.optim.Adam(model.parameters(),lr=.002); rng=random.Random(61); start=time.time(); updates=0
    ce=lambda logits,y:torch.nn.functional.cross_entropy(logits.reshape(1,-1),torch.tensor([y]))
    while (updates < args.updates if args.updates is not None else time.time()-start < 110):
        opt.zero_grad(); losses=[]
        for row,nodes,v,parents,a,b in rng.sample(examples,4):
            sa,sb,k,g,r=model(v,parents); loss=ce(sa,a)+ce(r,spec['relation_names'].index(row['relation']))
            if row['question']: loss=loss+ce(g,spec['kind_names'].index(row['kind']))
            else:
                loss=loss+ce(sb,b)+ce(k[a],spec['kind_names'].index(spec['entities'][row['a']]))+ce(k[b],spec['kind_names'].index(spec['entities'][row['b']]))
            losses.append(loss)
        loss=torch.stack(losses).mean(); loss.backward(); opt.step(); updates+=1
        if updates%200==0: print('update',updates,'loss',round(loss.item(),4),flush=True)
    model.save(cache/'model.pt'); (cache/'training.json').write_text(json.dumps({'n_examples':len(examples),'skipped':skipped,'updates':updates,'scope':'supervised controlled-language adapter; labels only used during training'},indent=2))
if __name__=='__main__':main()
