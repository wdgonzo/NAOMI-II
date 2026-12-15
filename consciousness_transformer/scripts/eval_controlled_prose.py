import json,sys,pickle,copy,argparse
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from naomi.reader import Reader
from naomi.prose_bridge import ProseBridge,interpret_tree
from naomi.semantic_goal_loop import SemanticGoalLoop
from naomi.controlled_prose import ControlledProseSession
from naomi.decoder import NaomiDecoder
from nsm_ct.ground.usvs import load_usvs

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--goal-dir',default=str(ROOT/'runs/thought_loop/semantic_goal_matched_train')); ap.add_argument('--reverse-facts',action='store_true'); args=ap.parse_args()
    torch.set_num_threads(2); u=load_usvs(str(ROOT/'data/usvs')); spec=json.loads((ROOT/'data/thought_loop/prose_curriculum.json').read_text()); grounding=json.loads((ROOT/'data/thought_loop/semantic_goal_grounding.json').read_text()); fixtures=json.loads((ROOT/'data/thought_loop/semantic_goal_fixtures.json').read_text())['cases']
    modeldir=Path(args.goal_dir); model=SemanticGoalLoop.load(modeldir/'model.pt').eval(); axes=json.loads((modeldir/'results.json').read_text())['axes']; bridge=ProseBridge.load(ROOT/'runs/thought_loop/prose_bridge/model.pt').eval(); reader=Reader(use_parser=False,use_encoder=True,cache_path=None); decoder=NaomiDecoder.load(usvs=u)
    def session(): return ControlledProseSession(reader,bridge,model,u,axes,spec,grounding,decoder)
    training_texts=set(pickle.loads((ROOT/"runs/thought_loop/prose_bridge/reader_trees.pkl").read_bytes()))
    rows=[]
    for template_name,template in [('trained_form',spec['fact_templates'][0]),('trained_inverse',spec['fact_templates'][1]),('heldout_form',spec['heldout_fact_template'])]:
        for case in fixtures:
            s=session(); gold=[]; texts=[]; fact_ok=[]
            facts=list(reversed(case['facts'])) if args.reverse_facts else case['facts']
            for a,r,b in facts:
                text=template.format(source=a,target=b); texts.append(text); nid=s.teach(text); inferred=s.active[nid]
                gold.append({'source':a,'target':b,'relation':r,'source_kind':case['kinds'][a],'target_kind':case['kinds'][b]})
                fact_ok.append(all(inferred[k]==gold[-1][k] for k in gold[-1]))
            # Gold semantic-input arm never supplies gold answer to the predictor.
            oracle=s.solve(gold,case['query']); reader_facts=s.solve(list(s.active.values()),case['query']); live=s.ask(case['question']); alternate=s.ask(spec['query_templates'][1].format(source=case['query']['start'],kind=case['query']['target_kind']))
            rows.append({'id':case['id'],'form':template_name,'texts':texts,'last_fact_target_baseline':facts[-1][2] if facts else None,'training_fact_overlap':[text in training_texts for text in texts],'query_seen_in_adapter_training':case['question'] in training_texts,'gold':case['answer'],'gold_input':oracle,'reader_facts_gold_query':reader_facts,'live':live,'alternate_query':alternate,'fact_exact':fact_ok,'query_exact':live.get('query')==case['query']})
    # Explicit lifecycle operations, no language-based correction heuristic.
    s=session(); stages=[]
    def record(name):
        stages.append({'stage':name,'facts':[{k:v for k,v in f.items() if not k.endswith('_node')} for f in s.active.values()],**s.ask('Which room contains the key?')})
    record('empty'); first=s.teach('The key is in the box.'); record('missing_support'); link=s.teach('The box is in the study.'); record('restored_support'); s.teach('The coin is in the kitchen.'); record('irrelevant_fact'); s.teach('The box is in the kitchen.',replaces=link); record('explicit_correction')
    lifecycle_gold=[None,None,'study','study','kitchen']
    correction_gold=[{'source':a,'target':b,'relation':'contained_in','source_kind':spec['entities'][a],'target_kind':spec['entities'][b]} for a,b in [('key','box'),('coin','kitchen'),('box','kitchen')]]
    correction_oracle=s.solve(correction_gold,{'start':'key','target_kind':'room','relation':'contained_in'})
    summary={}
    for form in ['trained_form','trained_inverse','heldout_form']:
        subset=[r for r in rows if r['form']==form]
        summary[form]={'n':len(subset),'last_fact_target_baseline_correct':sum(r['last_fact_target_baseline']==r['gold'] for r in subset),'gold_input_correct':sum(r['gold_input']['answer']==r['gold'] for r in subset),'reader_facts_gold_query_correct':sum(r['reader_facts_gold_query']['answer']==r['gold'] for r in subset),'end_to_end_referent_correct':sum(r['live']['answer']==r['gold'] for r in subset),'decoded_answer_correct':sum(r['live'].get('decoded')==r['gold'] for r in subset),'copied_answer_correct':sum(r['live'].get('copied')==r['gold'] for r in subset),'alternate_query_correct':sum(r['alternate_query']['answer']==r['gold'] for r in subset),'queries_exact':sum(r['query_exact'] for r in subset),'facts_exact':sum(sum(r['fact_exact']) for r in subset),'fact_occurrences_seen_in_training':sum(sum(r['training_fact_overlap']) for r in subset),'facts_n':sum(len(r['fact_exact']) for r in subset)}
    summary['lifecycle']={'correct':sum(r.get('answer')==g for r,g in zip(stages,lifecycle_gold)),'n':5,'stored_records':len(s.memory.trees()),'active_records':len(s.active),'superseded_record_retained':s.memory.get(link) is not None}
    report={'reverse_facts':args.reverse_facts,'goal_dir':str(modeldir),'scope':'closed-vocabulary controlled prose; learned adapter; explicit correction IDs','summary':summary,'rows':rows,'lifecycle':stages,'lifecycle_gold':lifecycle_gold,'correction_oracle':correction_oracle}
    out=ROOT/('dev/reports/CONTROLLED_PROSE_REVERSED.json' if args.reverse_facts else 'dev/reports/CONTROLLED_PROSE_RESULTS.json'); out.write_text(json.dumps(report,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
