"""Controlled USVS relation-chain gate for the learned ThoughtLoop.
Toy graph navigation only: the query lacks a semantic endpoint. Path length is not
required reasoning depth. See dev/reports/THOUGHT_LOOP_TASK_AUDIT.md.
"""
import argparse,json,random,sys,time,hashlib,copy
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from naomi.thought_loop import ThoughtLoop,Source,Edit
from naomi.types import Node
from nsm_ct.ground.usvs import load_usvs

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seconds',type=int,default=110); ap.add_argument('--seed',type=int,default=17); ap.add_argument('--out',default=str(ROOT/'runs/thought_loop/chains')); ap.add_argument('--resume'); ap.add_argument('--mixed-training',action='store_true'); ap.add_argument('--eval-start',type=int,default=5000); ap.add_argument('--train-start',type=int,default=10000); ap.add_argument('--anchor-alignment',action='store_true'); ap.add_argument('--extra-chains',type=int,default=0); ap.add_argument('--chain-depth',type=int,default=2); args=ap.parse_args()
    if args.extra_chains < 0 or args.chain_depth < 2 or 2*(args.chain_depth+1)+3*args.extra_chains > 32: ap.error('context must fit the 32-concept heldout pool')
    torch.set_num_threads(2); torch.manual_seed(args.seed)
    u=load_usvs(str(ROOT/'data/usvs'))
    rng=random.Random(313); ids=rng.sample([s for s in u.sense_ids if not s.startswith('fn.')],96)
    matrix=np.stack([u.sense_dense(s) for s in ids]); axes=np.flatnonzero(np.any(matrix!=0,axis=0)); bank=torch.tensor(matrix[:,axes],dtype=torch.float32); bank=torch.nn.functional.normalize(bank,dim=-1)
    def example(seed,mode='normal',heldout=False):
        r=random.Random(seed); pool=list(range(64,96)) if heldout else list(range(64)); chosen=r.sample(pool,2*(args.chain_depth+1)+3*args.extra_chains); v=bank[chosen]
        # Randomized source positions and distractor chain; query gives only starting concept.
        a,b,c,d,e,f=r.sample(range(len(chosen)),6)
        src=[Source(Node('ROOT',ids[k],i,ids[k],'NOUN',sense=ids[k]),f'node:{i}') for i,k in enumerate(chosen)]
        src[a].links=[(b,'STORY')]; src[d].links=[(e,'STORY')]; src[e].links=[(a if mode=='unrelated' else f,'FACT')]
        if mode!='missing': src[b].links=[(f if mode=='swap' else c,'FACT')]
        else: src[d].links.append((c,'FACT'))  # same edge count, wrong argument binding
        path=[a,b,c]; used={a,b,c,d,e,f}
        if args.chain_depth != 2:
            for node in src: node.links=[]
            order=r.sample(range(len(chosen)),2*(args.chain_depth+1)); path=order[:args.chain_depth+1]; other=order[args.chain_depth+1:]; used=set(order)
            for chain in (path,other):
                for j in range(len(chain)-1): src[chain[j]].links=[(chain[j+1], 'STORY' if j==0 else 'FACT')]
            a=path[0]; c=path[-1]; f=other[-1]
            if mode=='missing':
                src[path[-2]].links=[]; src[other[0]].links.append((c,'FACT'))
            elif mode=='swap': src[path[-2]].links=[(f,'FACT')]
            elif mode=='unrelated': src[other[-2]].links=[(a,'FACT')]
        remaining=[i for i in range(len(chosen)) if i not in used]; r.shuffle(remaining)
        for j in range(0,len(remaining),3):
            x,y,z=remaining[j:j+3]; src[x].links=[(y,'STORY')]; src[y].links=[(z,'FACT')]
        target=f if mode=='swap' else c
        path=path[:-1]+[target]
        edits=[Edit('ABSTAIN')] if mode=='missing' else [Edit('IMPORT',i) for i in path[1:]]+[Edit('SELECT_ANSWER',len(path)-2),Edit('HALT')]
        return src,v,v[a:a+1],edits,None if mode=='missing' else ids[chosen[target]]
    model=ThoughtLoop.load(args.resume) if args.resume else ThoughtLoop(len(axes),['STORY','FACT'],width=48,capacity=8,anchor_alignment=args.anchor_alignment); opt=torch.optim.AdamW(model.parameters(),lr=.001)
    start=time.time(); updates=0
    while time.time()-start<args.seconds:
        opt.zero_grad(); examples=[example(args.train_start+updates*4+i,(['missing','swap','unrelated','normal'][i] if args.mixed_training else ('missing' if i==0 else 'normal'))) for i in range(4)]
        loss=torch.stack([model.loss(*x[:4]) for x in examples]).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); updates+=1
        if updates%100==0: print('update',updates,'loss',round(loss.item(),4),flush=True)
    def evaluate(mode='normal',heldout=False,**kwargs):
        correct=0; abstain=0; counts=[]; predictions=[]
        for seed in range(args.eval_start,args.eval_start+64):
            src,v,q,edits,target=example(seed,mode,heldout); ws=model.rollout(src,v,q,max_edits=8,**kwargs); tree=ws.answer_tree(); pred=tree.root.sense if tree else None
            correct+=pred==target; abstain+=pred is None; counts.append(len(ws.audit)); predictions.append(pred)
        return {'correct':correct,'n':64,'accuracy':correct/64,'abstain':abstain,'answered_accuracy':correct/(64-abstain) if mode!='missing' and abstain<64 else None,'mean_audit_events':sum(counts)/64},predictions
    def corrupt_first_import(ws, edit_number):
        if edit_number == 1 and ws.source_ids:
            replacement = (ws.source_ids[0] + 1) % len(ws.sources)
            ws.source_ids[0] = replacement
            ws.nodes[0] = copy.deepcopy(ws.sources[replacement].node)
            ws.nodes[0].children = []
            ws.audit.append({'external_intervention': 'replace_first_import', 'replacement': replacement})
    results={}; preds={}
    for name,mode,held,kw in [('facts_on','normal',False,{}),('facts_missing','missing',False,{}),('fact_target_swapped','swap',False,{}),('unrelated_fact_changed','unrelated',False,{}),('source_graph_off','normal',False,{'source_graph':False}),('workspace_feedback_off','normal',False,{'workspace_feedback':False}),('heldout_concepts','normal',True,{}),('heldout_missing','missing',True,{}),('heldout_swapped','swap',True,{}),('first_import_corrupted','normal',False,{'workspace_intervention':corrupt_first_import})]:
        results[name],preds[name]=evaluate(mode,held,**kw)
    results['unrelated_answer_unchanged_rate']=sum(a==b for a,b in zip(preds['facts_on'],preds['unrelated_fact_changed']))/64
    results['paired_swap_changed_rate']=sum(a!=b for a,b in zip(preds['facts_on'],preds['fact_target_swapped']))/64
    results['chance_answer_selection']=1/(2*(args.chain_depth+1)+3*args.extra_chains)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); model.save(out/'model.pt')
    report={'task':f'{args.chain_depth}-edge USVS relation chains, supplied fact links; not prose or automatic FactBank retrieval','chain_depth':args.chain_depth,'extra_chains':args.extra_chains,'anchor_alignment':model.anchor_alignment,'seed':args.seed,'resume':args.resume,'mixed_training':args.mixed_training,'eval_start':args.eval_start,'train_start':args.train_start,'updates':updates,'train_plus_evaluation_seconds':time.time()-start,'missing_fact_edge_count_matched':True,'axes':[u.axes[i] for i in axes],'sense_ids':ids,'results':results}
    (out/'results.json').write_text(json.dumps(report,indent=2)); print(json.dumps({k:v for k,v in report.items() if k not in ('axes','sense_ids')},indent=2))
if __name__=='__main__':main()
