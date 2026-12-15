import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from naomi.prose_bridge import ProseBridge
from naomi.controlled_prose import ControlledProseSession

class Store:
    def __init__(self,**kw): self.records={}
    def store(self,tree,**kw):
        i=len(self.records)+1; self.records[i]=(tree,kw); return i
    def get(self,i):return self.records.get(i)

class ProseTests(unittest.TestCase):
    def test_role_labels_affect_pointer_and_receive_gradients(self):
        torch.manual_seed(3); m=ProseBridge(4,width=8,relations=['A','B']); v=torch.randn(3,4)
        first=m(v,[(1,0,'A'),(2,0,'B')])[0]; swapped=m(v,[(1,0,'B'),(2,0,'A')])[0]
        self.assertFalse(torch.allclose(first,swapped)); first[1].backward(); self.assertGreater(m.edge_labels.weight.grad.abs().sum().item(),0)
    def test_explicit_replacement_retains_history(self):
        with patch('naomi.controlled_prose.Memory',Store),patch('naomi.controlled_prose.interpret_tree',return_value={'source':'x','target':'y'}):
            s=ControlledProseSession(SimpleNamespace(read=lambda _:SimpleNamespace(tree=object())),None,None,SimpleNamespace(axes=[]),[],{'kind_names':[],'relation_names':[]},{},None)
            old=s.teach('first'); new=s.teach('replacement',replaces=old)
            self.assertEqual(list(s.active),[new]); self.assertIsNotNone(s.memory.get(old))
            with self.assertRaises(ValueError): s.teach('invalid',replaces=old)
            self.assertEqual(len(s.memory.records),2)
if __name__=='__main__':unittest.main()
