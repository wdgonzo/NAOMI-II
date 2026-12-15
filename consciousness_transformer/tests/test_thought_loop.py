import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from naomi.thought_loop import Workspace,Source,Edit,ThoughtLoop
from naomi.types import Node
import torch

def sources():
    return [Source(Node('ROOT',str(i),i,str(i),'NOUN'),f'e{i}',str(i)) for i in range(3)]

class WorkspaceTests(unittest.TestCase):
    def test_cross_source_tree_and_cycle(self):
        w=Workspace(sources(),['R']); w.apply(Edit('IMPORT',0)); w.apply(Edit('IMPORT',1)); w.apply(Edit('LINK',0,1)); w.apply(Edit('SELECT_ANSWER',0))
        self.assertEqual(w.answer_tree().root.children[0].token,'1')
        with self.assertRaises(ValueError): w.apply(Edit('LINK',1,0))
        self.assertEqual(w.sources[0].node.children,[])
    def test_retraction_invalidates_binding(self):
        w=Workspace(sources(),['R']); w.apply(Edit('IMPORT',0)); w.apply(Edit('IMPORT',1)); w.apply(Edit('BIND',0,1)); w.apply(Edit('SELECT_ANSWER',0)); self.assertEqual(w.answer_tree().root.token,'1')
        w.apply(Edit('RETRACT',1)); self.assertIsNone(w.answer_tree())
    def test_question_only_cannot_answer(self):
        src=sources(); src[0].evidence=False
        w=Workspace(src,['R']); w.apply(Edit('IMPORT',0)); w.apply(Edit('SELECT_ANSWER',0)); self.assertIsNone(w.answer_tree())
        with self.assertRaises(ValueError): w.apply(Edit('HALT'))
    def test_gradient_and_roundtrip(self):
        torch.manual_seed(2); m=ThoughtLoop(4,['R'],8); v=torch.randn(3,4); loss=m.loss(sources(),v,v[:1],[Edit('IMPORT',0),Edit('SELECT_ANSWER',0),Edit('HALT')]); loss.backward(); self.assertTrue(torch.isfinite(loss)); self.assertGreater(m.project.weight.grad.abs().sum().item(),0)

    def test_source_graph_changes_encoding_and_has_gradients(self):
        torch.manual_seed(4); m=ThoughtLoop(4,['R'],8); src=sources(); src[0].links=[(1,'R')]; v=torch.randn(3,4)
        on=m.initial(v,v[:1],src)[0]; off=m.initial(v,v[:1],src,False)[0]
        self.assertFalse(torch.allclose(on,off))
        loss=m.loss(src,v,v[:1],[Edit('IMPORT',1),Edit('SELECT_ANSWER',0),Edit('HALT')]); loss.backward()
        self.assertGreater(m.source_up.weight.grad.abs().sum().item(),0)
    def test_binding_cycle_rejected(self):
        w=Workspace(sources(),['R']); w.apply(Edit('IMPORT',0)); w.apply(Edit('IMPORT',1)); w.apply(Edit('BIND',0,1))
        with self.assertRaises(ValueError): w.apply(Edit('BIND',1,0))
    def test_source_encoding_is_permutation_equivariant(self):
        torch.manual_seed(5); m=ThoughtLoop(4,['R'],8); src=sources(); src[0].links=[(1,'R')]; v=torch.randn(3,4)
        on=m.initial(v,v[:1],src)[0]
        perm=[2,0,1]; moved=[sources()[i] for i in perm]; moved[1].links=[(2,'R')]
        other=m.initial(v[perm],v[:1],moved)[0]
        self.assertTrue(torch.allclose(on[perm],other,atol=1e-6))

    def test_anchor_alignment_gradient_and_reload(self):
        import tempfile
        torch.manual_seed(9); m=ThoughtLoop(4,['R'],8,anchor_alignment=True); v=torch.randn(3,4)
        loss=m.loss(sources(),v,v[:1],[Edit('IMPORT',0),Edit('SELECT_ANSWER',0),Edit('HALT')]); loss.backward()
        self.assertGreater(m.alignment.weight.grad.abs().sum().item(),0)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt'; m.save(p); loaded=ThoughtLoop.load(p)
            self.assertTrue(loaded.anchor_alignment)
            self.assertTrue(torch.allclose(m.initial(v,v[:1],sources())[0],loaded.initial(v,v[:1],sources())[0]))

if __name__=='__main__': unittest.main()
