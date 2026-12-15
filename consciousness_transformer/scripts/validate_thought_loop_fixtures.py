"""Offline gold-fixture validator. Never called by the learned answerer."""
import json
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def supported_rooms(case, rule):
    q=case['query']; queue=deque([(q['start'],0)]); seen=set(); answers={}
    while queue:
        node,distance=queue.popleft()
        if node in seen: continue
        seen.add(node)
        if node!=q['start'] and case['kinds'].get(node)==q['target_kind']:
            answers[node]=distance
        if distance and not rule['transitive']: continue
        for source,relation,target in case['facts']:
            if source==node and relation==q['relation']==rule['relation']:
                queue.append((target,distance+1))
    return answers

def main():
    blob=json.loads((ROOT/'data/thought_loop/semantic_goal_fixtures.json').read_text())
    results=[]
    for case in blob['cases']:
        candidates=supported_rooms(case,blob['rule']); gold=next(iter(candidates)) if len(candidates)==1 else None
        assert gold==case['answer'],case['id']
        results.append({'id':case['id'],'answer':gold,'shortest_support_edges':candidates.get(gold),'gold_valid':True})
    by_id={c['id']:c for c in blob['cases']}
    assert set(map(tuple,by_id['restored']['facts']))-set(map(tuple,by_id['missing']['facts']))=={('cabinet','contained_in','study')}
    assert set(map(tuple,by_id['missing']['facts'])) <= set(map(tuple,by_id['restored']['facts']))
    out={'scope':'offline fixture consistency, not model accuracy','passed':len(results),'cases':results}
    (ROOT/'dev/reports/thought_loop_chains/semantic_fixture_validation.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__':main()
