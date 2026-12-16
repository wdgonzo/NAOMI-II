import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from naomi.reader import Reader


class PerceptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = Reader(use_parser=False)._get_encoder()

    def test_joint_bindings_from_passage(self):
        for sentence,action,thing in [
            ('They saw her duck.','duck.v.01','duck.n.01'),
            ('I watched her trip.','stumble.v.02','trip.n.01'),
            ('They saw him duck.','duck.v.01',None),
            ('They saw the children duck.','duck.v.01',None),
        ]:
            with self.subTest(sentence=sentence):
                trees=self.encoder.perception_readings(sentence)
                self.assertIsInstance(trees,frozenset)
                space=self.encoder.builder.usvs
                def roles(sense):
                    vector=tuple(sorted((space._axis_index[a],v) for a,v in space.sense_signature(sense).items() if v))
                    return {t.edges[-1][1] for t in trees if t.nodes[3].vector==vector}
                self.assertEqual(roles(action),{'agent'})
                if thing:
                    self.assertEqual(roles(thing),{'possessor'})
                else:
                    self.assertFalse(any(t.edges[-1][1]=='possessor' for t in trees))

    def test_attachment_and_unsupported_input(self):
        trees=self.encoder.perception_readings('I saw the man with the telescope.')
        self.assertEqual({t.edges[-1] for t in trees},{(1,'instrument',3),(2,'possesses',3)})
        self.assertFalse(self.encoder.perception_readings('The key is in the box.'))


if __name__=='__main__':
    unittest.main()
