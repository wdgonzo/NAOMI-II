"""CPU mechanics gate for ThoughtLoop; synthetic vectors, NOT a USVS/QA benchmark."""
import sys, random, json, time, argparse
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from naomi.thought_loop import ThoughtLoop, Source, Edit, Workspace
from naomi.types import Node

def example(seed):
    g=torch.Generator().manual_seed(seed)
    # Two independently drawn requested concepts, among six shuffled sources.
    v=torch.randn(6,16,generator=g); v=torch.nn.functional.normalize(v,dim=-1)
    order=torch.randperm(6,generator=g); wanted=order[:2].tolist()
    q=v[wanted].clone()
    # Order-sensitive query coordinates are represented by two disjoint blocks.
    q=torch.cat([q[0],q[1]]).reshape(1,32)
    vectors=torch.cat([v,v],dim=-1)
    sources=[Source(Node('ROOT',str(i),i,str(i),'NOUN'),f'e{i}') for i in range(6)]
    edits=[Edit('IMPORT',wanted[0]),Edit('IMPORT',wanted[1]),Edit('LINK',0,1),Edit('SELECT_ANSWER',0),Edit('HALT')]
    return sources,vectors,q,edits,wanted

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seconds',type=int,default=110); ap.add_argument('--out',default=str(ROOT/'runs/thought_loop')); a=ap.parse_args()
    torch.set_num_threads(2); torch.manual_seed(7)
    model=ThoughtLoop(32,['LINK'],width=48,capacity=8); opt=torch.optim.Adam(model.parameters(),lr=.002)
    start=time.time(); steps=0
    while time.time()-start<a.seconds:
        opt.zero_grad(); batch=[example((steps*4+i)%128) for i in range(4)]
        loss=torch.stack([model.loss(*x[:4]) for x in batch]).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); steps+=1
        if steps%50==0: print('update',steps,'loss',round(loss.item(),4),flush=True)
    def evaluate(seeds):
        exact=0; ended=0
        for seed in seeds:
            src,v,q,edits,wanted=example(seed); ws=model.rollout(src,v,q,max_edits=8); tree=ws.answer_tree()
            exact+=bool(tree and tree.root.token==str(wanted[0]) and len(tree.root.children)==1 and tree.root.children[0].token==str(wanted[1])); ended+=not ws.abstained
        return {'exact':exact/len(seeds),'answered':ended/len(seeds),'n':len(seeds)}
    result={'task':'synthetic two-concept ordered composition; not USVS or FairytaleQA','updates':steps,'train':evaluate(list(range(32))),'fresh_vectors':evaluate(list(range(1000,1032))),'chance_ordered_pair':1/30,'seconds':time.time()-start}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); model.save(out/'mechanics.pt'); (out/'mechanics.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
