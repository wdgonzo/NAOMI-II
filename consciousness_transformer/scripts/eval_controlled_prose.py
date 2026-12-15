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
    ap = argparse.ArgumentParser()
    ap.add_argument('--goal-dir', type=Path, default=ROOT/'runs/thought_loop/semantic_goal_matched_train')
    ap.add_argument('--reverse-facts', action='store_true')
    ap.add_argument('--scale-panel', action='store_true')
    ap.add_argument('--familiar-statement', action='store_true')
    ap.add_argument('--bridge-dir', type=Path, default=ROOT/'runs/thought_loop/prose_bridge')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--panel-file', type=Path, default=ROOT/'data/thought_loop/prose_scale_panel.json')
    ap.add_argument('--typed-bank', type=Path)
    ap.add_argument('--rank-senses', action='store_true')
    ap.add_argument('--evidence-checkpoint',type=Path)
    ap.add_argument('--sense-checkpoint',type=Path)
    args = ap.parse_args()
    if args.sense_checkpoint or args.evidence_checkpoint:
        args.rank_senses = True
    if args.output is None and (args.rank_senses or args.typed_bank or args.bridge_dir.resolve() != ROOT/'runs/thought_loop/prose_bridge'
                                or args.panel_file.resolve() != ROOT/'data/thought_loop/prose_scale_panel.json'):
        ap.error('choose --output for an alternate checkpoint or panel')
    torch.set_num_threads(2); u=load_usvs(str(ROOT/'data/usvs')); spec=json.loads((ROOT/'data/thought_loop/prose_curriculum.json').read_text()); grounding=json.loads((ROOT/'data/thought_loop/semantic_goal_grounding.json').read_text()); fixtures=json.loads((ROOT/'data/thought_loop/semantic_goal_fixtures.json').read_text())['cases']
    modeldir=Path(args.goal_dir); model=SemanticGoalLoop.load(modeldir/'model.pt').eval(); axes=json.loads((modeldir/'results.json').read_text())['axes']; bridge=ProseBridge.load(args.bridge_dir/'model.pt').eval(); reader=Reader(use_parser=False,use_encoder=True,cache_path=None); decoder=NaomiDecoder.load(usvs=u)
    from naomi.typed_fact_bank import TypedFactBank
    bank = TypedFactBank.load(args.typed_bank) if args.typed_bank else None
    from naomi.context_senses import ContextSenseRanker
    ranker=ContextSenseRanker.load(args.sense_checkpoint) if args.sense_checkpoint else None
    if args.evidence_checkpoint:
        from naomi.sense_evidence import SenseEvidence
        ranker=SenseEvidence.load(args.evidence_checkpoint)
    def session(): return ControlledProseSession(reader,bridge,model,u,axes,spec,grounding,decoder,typed_bank=bank,rank_senses=args.rank_senses,sense_ranker=ranker)
    training_texts=set(pickle.loads((args.bridge_dir/"reader_trees.pkl").read_bytes()))
    rows=[]
    if args.scale_panel:
        panel=json.loads(args.panel_file.read_text())
        fixtures=[]
        for item,holder,room in panel['entities']:
            for scenario in ('supported','irrelevant','missing','wrong_relation','conflict'):
                facts=[[item,'contained_in',holder]]
                if scenario=='supported':
                    facts.append([holder,'contained_in',room])
                elif scenario=='irrelevant':
                    facts.extend([[holder,'contained_in',room],panel['distractor']])
                elif scenario=='wrong_relation':
                    facts.append([holder,'touches',room])
                elif scenario=='conflict':
                    facts.extend([[holder,'contained_in',room],[item,'contained_in',panel['other_room']]])
                kinds={item:'object',holder:'container',room:'room',panel['distractor'][0]:'object',panel['other_room']:'room'}
                fixtures.append(dict(id=f'{item}:{scenario}',scenario=scenario,kinds=kinds,facts=facts,
                    question=panel['question'].format(source=item),query=dict(start=item,target_kind='room',relation='contained_in'),
                    answer=room if scenario in ('supported','irrelevant') else None))
    forms=[('trained_form',spec['fact_templates'][0]),('trained_inverse',spec['fact_templates'][1]),('heldout_form',spec['heldout_fact_template'])]
    if args.scale_panel: forms=[('scale',spec['fact_templates'][0] if args.familiar_statement else panel['statement'])]
    for template_name,template in forms:
        for case in fixtures:
            s=session(); gold=[]; texts=[]; fact_ok=[]; fact_fields=[]
            facts=list(reversed(case['facts'])) if args.reverse_facts else case['facts']
            for a,r,b in facts:
                text=(spec['touch_templates'][0] if r=='touches' else template).format(source=a,target=b); texts.append(text); nid=s.teach(text); inferred=s.active[nid]
                gold.append({'source':a,'target':b,'relation':r,'source_kind':case['kinds'][a],'target_kind':case['kinds'][b]})
                fact_fields.append({k:inferred[k] for k in gold[-1]})
                fact_ok.append(all(inferred[k]==gold[-1][k] for k in gold[-1]))
            # Gold semantic-input arm never supplies gold answer to the predictor.
            oracle=s.solve(gold,case['query']); reader_facts=s.solve(list(s.active.values()),case['query']); live=s.ask(case['question']); alternate=s.ask(spec['query_templates'][1].format(source=case['query']['start'],kind=case['query']['target_kind']))
            rows.append({'id':case['id'],'scenario':case.get('scenario'),'form':template_name,'texts':texts,'last_fact_target_baseline':facts[-1][2] if facts else None,'training_fact_overlap':[text in training_texts for text in texts],'query_seen_in_adapter_training':case['question'] in training_texts,'gold':case['answer'],'gold_input':oracle,'reader_facts_gold_query':reader_facts,'live':live,'alternate_query':alternate,'predicted_facts':fact_fields,'gold_facts':gold,'fact_exact':fact_ok,'query_exact':live.get('query')==case['query']})
    # Explicit lifecycle operations, no language-based correction heuristic.
    s=session(); stages=[]
    def record(name):
        stages.append({'stage':name,'facts':[{k:v for k,v in f.items() if not k.endswith('_node')} for f in s.active.values()],**s.ask('Which room contains the key?')})
    record('empty'); first=s.teach('The key is in the box.'); record('missing_support'); link=s.teach('The box is in the study.'); record('restored_support'); s.teach('The coin is in the kitchen.'); record('irrelevant_fact'); s.teach('The box is in the kitchen.',replaces=link); record('explicit_correction')
    lifecycle_gold=[None,None,'study','study','kitchen']
    correction_gold=[{'source':a,'target':b,'relation':'contained_in','source_kind':spec['entities'][a],'target_kind':spec['entities'][b]} for a,b in [('key','box'),('coin','kitchen'),('box','kitchen')]]
    correction_oracle=s.solve(correction_gold,{'start':'key','target_kind':'room','relation':'contained_in'})
    summary={}
    for form,_ in forms:
        subset=[r for r in rows if r['form']==form]
        summary[form]={'n':len(subset),'last_fact_target_baseline_correct':sum(r['last_fact_target_baseline']==r['gold'] for r in subset),'gold_input_correct':sum(r['gold_input']['answer']==r['gold'] for r in subset),'reader_facts_gold_query_correct':sum(r['reader_facts_gold_query']['answer']==r['gold'] for r in subset),'end_to_end_referent_correct':sum(r['live']['answer']==r['gold'] for r in subset),'decoded_answer_correct':sum(r['live'].get('decoded')==r['gold'] for r in subset),'copied_answer_correct':sum(r['live'].get('copied')==r['gold'] for r in subset),'alternate_query_correct':sum(r['alternate_query']['answer']==r['gold'] for r in subset),'queries_exact':sum(r['query_exact'] for r in subset),'facts_exact':sum(sum(r['fact_exact']) for r in subset),'fact_occurrences_seen_in_training':sum(sum(r['training_fact_overlap']) for r in subset),'facts_n':sum(len(r['fact_exact']) for r in subset)}
        summary[form]['field_correct'] = {
            field: sum(pred[field] == gold[field] for row in subset
                       for pred,gold in zip(row['predicted_facts'],row['gold_facts']))
            for field in ('source','target','source_kind','target_kind','relation')
        }
    if args.scale_panel:
        for scenario in ('supported','irrelevant','missing','wrong_relation','conflict'):
            subset=[r for r in rows if r['scenario']==scenario]
            summary[scenario]={key:sum(r[key]['answer']==r['gold'] for r in subset)
                               for key in ('gold_input','reader_facts_gold_query','live')}
            summary[scenario]['n']=len(subset)
    summary['lifecycle']={'correct':sum(r.get('answer')==g for r,g in zip(stages,lifecycle_gold)),'n':5,'stored_records':len(s.memory.trees()),'active_records':len(s.active),'superseded_record_retained':s.memory.get(link) is not None}
    if bank is not None:
        scoped = session()
        question = 'Which room contains the key?'
        initial = scoped.teach('The key is in the box.')
        before = copy.deepcopy(scoped.sense_options)
        default = scoped.ask(question)
        if args.rank_senses:
            scoped.ask('Which container contains the key?')
            if scoped.sense_options != before:
                raise AssertionError('changing the question changed the passage ranking')
        revised = scoped.teach('The key is in the box.', replaces=initial, asserted_types={'box':'room'})
        override = scoped.ask(question)
        scoped.teach('The key touches the box.', replaces=revised, asserted_types={'box':'room'})
        missing_edge = scoped.ask(question)
        fresh = session()
        fresh.teach('The key is in the box.')
        summary['scoped_type_probe'] = {
            'default':default['answer'], 'override':override['answer'],
            'wrong_relation':missing_edge['answer'], 'fresh_session':fresh.ask(question)['answer'],
            'override_evidence':override.get('evidence',{}).get('box',[]),
        }
    report={'evidence_checkpoint':str(args.evidence_checkpoint) if args.evidence_checkpoint else None,'sense_checkpoint':str(args.sense_checkpoint) if args.sense_checkpoint else None,'rank_senses':args.rank_senses,'typed_bank':str(args.typed_bank) if args.typed_bank else None,'familiar_statement':args.familiar_statement,'reverse_facts':args.reverse_facts,'panel_file':str(args.panel_file) if args.scale_panel else None,'bridge_dir':str(args.bridge_dir),'goal_dir':str(modeldir),'scope':'closed-vocabulary controlled prose; learned adapter; explicit correction IDs','summary':summary,'rows':rows,'lifecycle':stages,'lifecycle_gold':lifecycle_gold,'correction_oracle':correction_oracle}
    out=ROOT/('dev/reports/CONTROLLED_PROSE_SCALE_FAMILIAR.json' if args.familiar_statement else 'dev/reports/CONTROLLED_PROSE_SCALE.json') if args.scale_panel else ROOT/('dev/reports/CONTROLLED_PROSE_REVERSED.json' if args.reverse_facts else 'dev/reports/CONTROLLED_PROSE_RESULTS.json'); out=args.output or out; out.write_text(json.dumps(report,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
