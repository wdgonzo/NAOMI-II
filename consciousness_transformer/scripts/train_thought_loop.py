"""Train Phase-1 ThoughtLoop on verified USVS edit traces (JSONL).
Each record: question (tree_to_dict), evidence [{id,tree}], edits [{op,a,b,rel}].
Trace labels must be independently verified; do not generate from test answers.
"""
import argparse,json,random,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from naomi.thought_loop import ThoughtLoop,Edit,encode_context
from naomi.tree import tree_from_dict
from nsm_ct.ground.usvs import load_usvs

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--train',required=True); ap.add_argument('--valid',required=True); ap.add_argument('--relations',required=True,help='JSON list of grammar relation labels'); ap.add_argument('--epochs',type=int,default=10); ap.add_argument('--width',type=int,default=64); ap.add_argument('--seed',type=int,default=7); ap.add_argument('--device',default='cpu'); ap.add_argument('--out',default=str(ROOT/'runs/thought_loop/grounded.pt')); ap.add_argument('--anchor-alignment',action='store_true'); a=ap.parse_args()
    if Path(a.train).resolve()==Path(a.valid).resolve(): ap.error('train and validation must differ')
    torch.manual_seed(a.seed); torch.set_num_threads(4); rng=random.Random(a.seed)
    usvs=load_usvs(str(ROOT/'data/usvs')); relations=json.loads(Path(a.relations).read_text())
    def read(path):
        examples=[]
        for line in Path(path).read_text().splitlines():
            r=json.loads(line); src,v,q=encode_context([(e['id'],tree_from_dict(e['tree'])) for e in r['evidence']],tree_from_dict(r['question']),usvs)
            examples.append((src,v.to(a.device),q.to(a.device),[Edit(**e) for e in r['edits']]))
        if not examples: raise ValueError('empty dataset')
        return examples
    train=read(a.train); valid=read(a.valid); model=ThoughtLoop(len(usvs.axes),relations,a.width,anchor_alignment=a.anchor_alignment).to(a.device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3); best=float('inf'); out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(a.epochs):
        model.train(); rng.shuffle(train); losses=[]
        for x in train:
            opt.zero_grad(); loss=model.loss(*x); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); losses.append(loss.item())
        model.eval()
        with torch.no_grad(): val=sum(model.loss(*x).item() for x in valid)/len(valid)
        print(json.dumps({'epoch':epoch+1,'train_loss':sum(losses)/len(losses),'valid_trace_loss':val}),flush=True)
        if val<best: best=val; model.save(out)
    Path(str(out)+'.manifest.json').write_text(json.dumps(vars(a),indent=2))
if __name__=='__main__': main()
