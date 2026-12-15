"""Executable audit of the chain diagnostic's target/trace assumptions. No training."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from naomi.thought_loop import Source,Workspace,Edit
from naomi.types import Node

def main():
    sources=[Source(Node('ROOT',str(i),i,str(i),'NOUN'),f'source:{i}') for i in range(6)]
    sources[0].links=[(1,'STORY')]; sources[1].links=[(2,'FACT')]
    sources[3].links=[(4,'STORY')]; sources[4].links=[(5,'FACT')]
    # A valid output can be assembled without importing any intermediate.
    short=Workspace(sources,['STORY','FACT'])
    for e in [Edit('IMPORT',2),Edit('SELECT_ANSWER',0),Edit('HALT')]: short.apply(e)
    teacher=Workspace(sources,['STORY','FACT'])
    for e in [Edit('IMPORT',1),Edit('IMPORT',2),Edit('SELECT_ANSWER',1),Edit('HALT')]: teacher.apply(e)
    assert short.answer_tree().root.token==teacher.answer_tree().root.token=='2'
    # The observation contains a start node but no requested endpoint/goal/relation expression.
    observation={'start':0,'edges':[(i,j,r) for i,s in enumerate(sources) for j,r in s.links]}
    terminal_target=2
    # An externally intended extra FACT edge is not part of this observation.
    unstated_three_edge_target=None
    assert terminal_target != unstated_three_edge_target
    result={'direct_output_edit_count':len(short.audit),'teacher_edit_count':len(teacher.audit),'same_answer':True,'observation':observation,'interpretations':{'follow_visible_path_to_terminal':terminal_target,'externally_require_one_more_FACT':unstated_three_edge_target},'conclusion':'The observation does not specify which interpretation is the task. This is a specification ambiguity demonstration, not an exact cross-split collision found in generated data.'}
    path=ROOT/'dev/reports/thought_loop_chains/task_audit.json'; path.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__':main()
