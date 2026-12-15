"""Representation contract. Continuation clues are manually annotated partial evidence."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from naomi.reader import _sense_space


def compatible(branches, *, vector=None, edge=None):
    return [i for i,(meaning,link) in enumerate(branches)
            if (vector is None or np.array_equal(meaning,vector))
            and (edge is None or edge == link)]


class JointReadingTests(unittest.TestCase):
    def test_packed_alternatives(self):
        space = _sense_space()
        fixtures = json.loads((ROOT/'data/thought_loop/joint_readings.json').read_text())
        for case in fixtures:
            with self.subTest(passage=case['passage']):
                branches = [(space.sense_dense(r['sense']),tuple(r['edge'])) for r in case['readings']]
                self.assertTrue(all(v is not None and np.any(v) for v,_ in branches))
                self.assertEqual(compatible(branches),[0,1])
                for i,(vector,edge) in enumerate(branches):
                    self.assertEqual(compatible(branches,edge=edge),[i])
                    shared = {tuple(e) for e in case['shared_edges']}
                    edges = shared | {edge}
                    self.assertEqual(len(edges),len(case['nodes'])-1)
                    self.assertIn((1,'agent',0),shared)
                    other_vector,other_edge = branches[1-i]
                    if not np.array_equal(vector,other_vector):
                        self.assertEqual(compatible(branches,vector=vector,edge=other_edge),[])
                    self.assertFalse(any({edge,other_edge} <= shared | {link} for _,link in branches))


if __name__ == '__main__':
    unittest.main()
