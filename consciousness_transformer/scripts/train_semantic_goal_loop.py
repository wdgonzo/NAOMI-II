"""Final-answer-only training for explicit semantic-goal fixtures.
The offline gold oracle is used for labels only; model inference does not call it.
"""
import argparse,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT/'scripts'))
from naomi.semantic_goal_loop import SemanticGoalLoop,SemanticQuery
from nsm_ct.ground.usvs import load_usvs
from validate_thought_loop_fixtures import supported_rooms

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seconds',type=int,default=110); ap.add_argument('--seed',type=int,default=41); ap.add_argument('--out',default=str(ROOT/'runs/thought_loop/semantic_goal')); ap.add_argument('--resume'); ap.add_argument('--varied-context',action='store_true'); ap.add_argument('--train-start',type=int,default=1000000); ap.add_argument('--eval-start',type=int,default=2000000); ap.add_argument('--max-steps',type=int,default=6); ap.add_argument('--updates',type=int,default=None); ap.add_argument('--matched-distractors',action='store_true'); ap.add_argument('--device',default='cpu'); ap.add_argument('--shared-endpoints',action='store_true'); args=ap.parse_args()
    torch.set_num_threads(2); torch.manual_seed(args.seed)
    fixtures=json.loads((ROOT/'data/thought_loop/semantic_goal_fixtures.json').read_text()); spec=json.loads((ROOT/'data/thought_loop/semantic_goal_grounding.json').read_text()); rule=fixtures['rule']; u=load_usvs(str(ROOT/'data/usvs'))
    all_ids=list(spec['kind_senses'].values())+list(spec['relation_senses'].values()); raw={sid:u.sense_dense(sid) for sid in all_ids}; axes=np.flatnonzero(np.any(np.stack(list(raw.values()))!=0,axis=0)); vectors={sid:torch.nn.functional.normalize(torch.tensor(v[axes],dtype=torch.float32),dim=0) for sid,v in raw.items()}
    def generated(seed,mode=None,depth=None,goal=None):
        r=random.Random(seed); depth=depth or r.randint(1,3); mode=mode or r.choice(spec['training_modes']); goal=goal or r.choice(spec['training_target_kinds'])
        kinds={'q':'object','r':'room','other':'object','elsewhere':'room'}; chain=['q']+[f'c{i}' for i in range(depth-1)]+['r']
        for x in chain[1:-1]: kinds[x]='container'
        # Keep source node count fixed across the training depths.
        for i in range(max(0,8-len(kinds))): kinds[f'd{i}']='container'
        facts=[[chain[i],'contained_in',chain[i+1]] for i in range(len(chain)-1)]+[['other','contained_in','elsewhere']]
        if mode=='missing':
            removed=facts.pop(r.randrange(len(chain)-1)); facts.append(['other',removed[1],removed[2]])
        elif mode=='wrong_relation': facts[r.randrange(len(chain)-1)][1]='touches'
        elif mode=='shortcut': facts.append(['q','contained_in','r'])
        elif mode=='conflict': facts.append(['q','contained_in','elsewhere'])
        if args.varied_context:
            # Vary irrelevant context independently of support depth and target label.
            kinds={'q':'object','r':'room',**{x:'container' for x in chain[1:-1]}}
            facts=[[chain[i],'contained_in',chain[i+1]] for i in range(len(chain)-1)]
            for j in range(r.randint(1,2) if args.matched_distractors else r.randint(0,2)):
                kinds[f'other{j}']='object'; kinds[f'room{j}']='room'
                distractor_depth=r.choice([1,depth]) if args.shared_endpoints else depth
                extra_path=[f'other{j}']+[f'dc{j}_{k}' for k in range(distractor_depth-1)]+[f'room{j}'] if args.matched_distractors else [f'other{j}',f'room{j}']
                for x in extra_path[1:-1]: kinds[x]='container'
                if args.shared_endpoints and r.random()<.5:
                    del kinds[f'room{j}']; extra_path[-1]='r'
                facts.extend([[extra_path[k],'contained_in',extra_path[k+1]] for k in range(len(extra_path)-1)])
            for j in range(r.randint(0,4)): kinds[f'extra{j}']=r.choice(list(spec['kind_senses']))
            if mode=='missing': facts.pop(r.randrange(len(chain)-1))
            elif mode=='wrong_relation': facts[r.randrange(len(chain)-1)][1]='touches'
            elif mode=='shortcut': facts.append(['q','contained_in','r'])
            elif mode=='conflict': kinds['conflict_room']='room'; facts.append(['q','contained_in','conflict_room'])
        names=list(kinds); r.shuffle(names); shuffled={x:kinds[x] for x in names}; r.shuffle(facts)
        return {'id':str(seed),'query':{'start':'q','target_kind':goal,'relation':'contained_in'},'kinds':shuffled,'facts':facts}
    def encode(case):
        names=list(case['kinds']); index={x:i for i,x in enumerate(names)}; q=case['query']
        nodes=torch.stack([vectors[spec['kind_senses'][case['kinds'][x]]] for x in names])
        edges=torch.tensor([[index[a],index[b]] for a,rel,b in case['facts']],dtype=torch.long).reshape(-1,2).T
        if not case['facts']: edges=torch.empty((2,0),dtype=torch.long)
        ev=torch.stack([vectors[spec['relation_senses'][rel]] for _,rel,_ in case['facts']]) if case['facts'] else nodes[:0]
        query=SemanticQuery(index[q['start']],vectors[spec['kind_senses'][q['target_kind']]],vectors[spec['relation_senses'][q['relation']]])
        answers=supported_rooms(case,rule); gold=next(iter(answers)) if len(answers)==1 else None
        query=SemanticQuery(query.start,query.target_kind.to(args.device),query.relation.to(args.device))
        return (nodes.to(args.device),edges.to(args.device),ev.to(args.device),query),index[gold] if gold else len(names),names,gold
    model=SemanticGoalLoop.load(args.resume) if args.resume else SemanticGoalLoop(len(axes),width=32,max_steps=args.max_steps); model=model.to(args.device); opt=torch.optim.Adam(model.parameters(),lr=.002)
    start=time.time(); updates=0
    while (updates<args.updates if args.updates is not None else time.time()-start<args.seconds):
        opt.zero_grad(); losses=[]
        for i in range(4):
            inp,target,_,_=encode(generated(args.train_start+updates*4+i)); losses.append(model.loss(*inp,target))
        loss=torch.stack(losses).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); updates+=1
        if updates%100==0:print('update',updates,'loss',round(loss.item(),4),flush=True)
    model.eval()
    def evaluate(cases,steps=None):
        rows=[]
        for case in cases:
            inp,target,names,gold=encode(case); choice,trace=model.predict(*inp,steps=steps); pred=names[choice] if choice<len(names) else None
            rows.append({'id':case['id'],'gold':gold,'prediction':pred,'correct':pred==gold,'expected_halt_step':sum((i+1)*v for i,v in enumerate(trace['halt_weights']))})
        positives=[r for r in rows if r['gold'] is not None]; negatives=[r for r in rows if r['gold'] is None]
        return {'n':len(rows),'correct':sum(r['correct'] for r in rows),'positive_correct':sum(r['correct'] for r in positives),'positive_n':len(positives),'negative_abstain':sum(r['prediction'] is None for r in negatives),'negative_n':len(negatives),'mean_expected_halt_step':sum(r['expected_halt_step'] for r in rows)/len(rows),'rows':rows}
    panels={'mixed':[generated(s) for s in range(args.eval_start,args.eval_start+64)],'depth4':[generated(s,'normal',4,'room') for s in range(args.eval_start+1000000,args.eval_start+1000064)],'depth4_missing':[generated(s,'missing',4,'room') for s in range(args.eval_start+1000000,args.eval_start+1000064)],'fixtures':fixtures['cases']}
    import copy
    switched=[]
    for case in panels['mixed']:
        changed=copy.deepcopy(case); changed['query']['target_kind']='container' if case['query']['target_kind']=='room' else 'room'; switched.append(changed)
    panels['query_target_changed']=switched
    results={name:evaluate(cases) for name,cases in panels.items()}; results['mixed_one_step']=evaluate(panels['mixed'],1)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); model.save(out/'model.pt'); report={'scope':'typed semantic query, final-answer-only labels; not text parsing or free-form tree construction','args':vars(args),'updates':updates,'axes':[u.axes[i] for i in axes],'results':results}; (out/'results.json').write_text(json.dumps(report,indent=2)); print(json.dumps({k:{a:b for a,b in v.items() if a!='rows'} for k,v in results.items()},indent=2))
if __name__=='__main__':main()
