import sys,unittest,tempfile
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from naomi.semantic_goal_loop import SemanticGoalLoop,SemanticQuery

class GoalTests(unittest.TestCase):
    def test_distribution_and_final_loss(self):
        torch.manual_seed(2); m=SemanticGoalLoop(4,8,3); v=torch.randn(3,4); e=torch.tensor([[0,1],[1,2]]); ev=torch.randn(2,4); q=SemanticQuery(0,v[2],ev[0]); p,w,_=m(v,e,ev,q)
        self.assertAlmostEqual(p.sum().item(),1,places=5); self.assertAlmostEqual(w.sum().item(),1,places=5)
        loss=m.loss(v,e,ev,q,2); loss.backward(); self.assertTrue(torch.isfinite(loss)); self.assertGreater(m.node_update.weight_ih.grad.abs().sum().item(),0)
    def test_query_goal_and_direction_affect_state(self):
        torch.manual_seed(2); m=SemanticGoalLoop(4,8,3); v=torch.randn(3,4); e=torch.tensor([[0,1],[1,2]]); ev=torch.randn(2,4); q=SemanticQuery(0,v[2],ev[0]); p=m(v,e,ev,q)[0]
        self.assertFalse(torch.allclose(p,m(v,e.flip(0),ev,q)[0]))
        self.assertFalse(torch.allclose(p,m(v,e,ev,SemanticQuery(0,v[1],ev[0]))[0]))
    def test_no_edges_and_reload(self):
        m=SemanticGoalLoop(4,8,3); v=torch.randn(2,4); e=torch.empty((2,0),dtype=torch.long); ev=torch.empty((0,4)); q=SemanticQuery(0,v[1],v[0]); p=m(v,e,ev,q)[0]; self.assertTrue(torch.isfinite(p).all())
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'m.pt'; m.save(path); n=SemanticGoalLoop.load(path); self.assertTrue(torch.allclose(p,n(v,e,ev,q)[0]))
    def test_empty_memory_abstains_without_oracle(self):
        from naomi.semantic_goal_loop import answer_semantic_goal
        m=SemanticGoalLoop(4,8,3); q=SemanticQuery(0,torch.zeros(4),torch.zeros(4))
        ans,ws,trace=answer_semantic_goal(m,[],torch.empty(0,4),torch.empty(2,0,dtype=torch.long),torch.empty(0,4),q)
        self.assertFalse(ans.stated); self.assertTrue(ws.abstained)

if __name__=='__main__':unittest.main()
