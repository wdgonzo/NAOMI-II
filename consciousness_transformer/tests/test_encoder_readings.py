"""Unit tests for multi-reading GrammarValidator, strict-POS senses, and pure-USVS emission."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.encoder import ReadingBundle, USVSReading  # noqa: E402
from naomi.grammar import build_grammar_validator  # noqa: E402
from naomi.reader import _wn_senses  # noqa: E402
from naomi.types import Node, Tree  # noqa: E402


class _MiniUSVS:
    axes = ["UNKNOWN", "DUCK_N", "DUCK_V", "SEE", "SHE"]

    def sense_dense(self, sid):
        if sid.startswith("duck.n."):
            return np.array([0, 1, 0, 0, 0], dtype=np.float32)
        if sid.startswith("duck.v."):
            return np.array([0, 0, 1, 0, 0], dtype=np.float32)
        if sid.startswith("see.v."):
            return np.array([0, 0, 0, 1, 0], dtype=np.float32)
        return np.array([1, 0, 0, 0, 0], dtype=np.float32)


class EncoderReadingsTests(unittest.TestCase):
    def test_grammar_validator_subtype_and_hybrid_guards(self):
        gv = build_grammar_validator()
        # DET without PROMOTABLE_BARE cannot be COMPLEMENT, OBJECT, or INDIRECT_OBJECT of VERB
        self.assertFalse(gv.allows("VERB", (), "DET", (), "after", "COMPLEMENT"))
        self.assertFalse(gv.allows("VERB", (), "DET", (), "after", "OBJECT"))
        self.assertFalse(gv.allows("VERB", (), "DET", (), "after", "INDIRECT_OBJECT"))
        # DET is valid as DESCRIPTION before NOUN, PRON is valid as OBJECT/INDIRECT_OBJECT of VERB
        self.assertTrue(gv.allows("NOUN", (), "DET", (), "before", "DESCRIPTION"))
        self.assertFalse(gv.allows("NOUN", (), "PRON", (), "before", "DESCRIPTION"))
        self.assertTrue(gv.allows("VERB", (), "PRON", (), "after", "OBJECT"))
        self.assertTrue(gv.allows("VERB", (), "PRON", (), "after", "INDIRECT_OBJECT"))
        # Clitic 's (NOUN_CLITIC_LEFT) attaches before NOUN/CCONJ, while ordinary PART does not
        self.assertTrue(gv.allows("NOUN", (), "PART", ("NOUN_CLITIC_LEFT",), "before", "MODIFICATION"))
        self.assertTrue(gv.allows("CCONJ", (), "PART", ("NOUN_CLITIC_LEFT",), "before", "MODIFICATION"))
        self.assertFalse(gv.allows("NOUN", (), "PART", (), "before", "MODIFICATION"))
        # Coordinated nouns/PPs via CCONJ (e.g. "of gold and silver")
        self.assertTrue(gv.allows("ADP", (), "CCONJ", (), "after", "PREPOSITION"))
        self.assertTrue(gv.allows("VERB", (), "CCONJ", (), "before", "SUBJECT"))
        # Subordinate/adverbial clause modification & FRONT_LINKER ADV subordination
        self.assertTrue(gv.allows("VERB", (), "VERB", (), "after", "MODIFICATION"))
        self.assertTrue(gv.allows("VERB", (), "ADV", ("FRONT_LINKER",), "after", "SUBORDINATION"))
        self.assertFalse(gv.allows("VERB", (), "ADV", (), "after", "SUBORDINATION"))

    def test_strict_pos_prevents_cross_pos_sense_leaks(self):
        noun_senses = _wn_senses("duck", "n", strict_pos=True)
        verb_senses = _wn_senses("duck", "v", strict_pos=True)
        self.assertTrue(noun_senses)
        self.assertTrue(verb_senses)
        self.assertTrue(all(".n." in s for s in noun_senses))
        self.assertTrue(all(".v." in s for s in verb_senses))

    def test_usvs_graph_strips_tokens_lemmas_and_scores(self):
        usvs = _MiniUSVS()
        n_det = Node("DESCRIPTION", "her", 2, "her", "DET", senses=["fn.her"], sense="fn.her")
        n_duck = Node("OBJECT", "duck", 3, "duck", "NOUN", senses=["duck.n.01"], sense="duck.n.01", children=[n_det])
        n_saw = Node("ROOT", "saw", 1, "see", "VERB", senses=["see.v.01"], sense="see.v.01", children=[n_duck])
        reading = USVSReading(tree=Tree("They saw her duck.", n_saw, source="encoder"), canonical_key=((1,),))
        bundle = ReadingBundle("They saw her duck.", [reading])
        graph = reading.to_usvs_graph(usvs)

        self.assertFalse(hasattr(graph, "score"))
        self.assertFalse(hasattr(graph, "prob"))
        self.assertEqual(len(graph.nodes), 3)
        for gn in graph.nodes:
            self.assertFalse(hasattr(gn, "token"))
            self.assertFalse(hasattr(gn, "lemma"))
            self.assertFalse(hasattr(gn, "score"))
            self.assertIsNotNone(gn.coords)
        self.assertEqual(len(bundle.readings), 1)


if __name__ == "__main__":
    unittest.main()
