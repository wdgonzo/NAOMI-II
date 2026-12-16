"""Audit syntactic supervision and test actor binding on matched perception clauses."""
import gzip
import json
from pathlib import Path

from eval_joint_proposals import ROOT, Reader, walk, torch
from naomi.tree import tree_from_dict


def arcs(tree):
    return {node.token_index: (parent.token_index if parent else None, node.rel)
            for node, _, parent in walk(tree.root) if node.token_index is not None}


def main():
    passages = [('They saw him duck.', 2, 3), ('They saw the children duck.', 3, 4),
                ('They saw her duck.', 2, 3)]
    examples = []
    exact = []
    with gzip.open(ROOT/'runs/gold_v7.jsonl.gz','rt',encoding='utf8') as corpus:
        for line in corpus:
            record = json.loads(line)
            words = [word.lower() for word, _ in record['tokens']]
            if ' '.join(words).replace(' .','.') in {p.lower() for p,_,_ in passages}:
                exact.append(record['id'])
            for i in range(len(words)-2):
                if words[i] in {'saw','watched','heard'} and words[i+1] in {'him','her','them','me','us'} and record['tokens'][i+2][1]=='VERB':
                    edges = arcs(tree_from_dict(record['tree']))
                    examples.append(dict(id=record['id'],fragment=words[i:i+3],
                        actor_arc=edges.get(i+1),event_index=i+2,
                        direct_subject=edges.get(i+1)==(i+2,'SUBJECT')))
    torch.set_num_threads(2)
    encoder=Reader(use_parser=False)._get_encoder()
    rows=[]
    for passage,actor,event in passages:
        proposals=encoder.propose(passage,k=8)
        rows.append(dict(passage=passage,actor=actor,event=event,
            proposals=[dict(actor_arc=arcs(p.tree)[actor], event_arc=arcs(p.tree)[event],
                       direct_subject=arcs(p.tree)[actor]==(event,'SUBJECT')) for p in proposals]))
    report=dict(exact_gold=exact,nearby_gold=examples,predictions=rows)
    (ROOT/'dev/reports/ACTOR_SUPERVISION.json').write_text(json.dumps(report,indent=2))
    print('exact',exact,'nearby',len(examples),'direct',sum(e['direct_subject'] for e in examples))
    print([(r['passage'],len(r['proposals']),sum(p['direct_subject'] for p in r['proposals'])) for r in rows])


if __name__=='__main__':
    main()
